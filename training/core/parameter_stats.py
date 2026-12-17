"""
How each part of the model changes during training.

For each group of parameters (the embeddings, each block's attention and feed-forward network, and
the output head), it reports:

- Gradient norm: how strongly the loss pushes on this part, before clipping
- Weight norm: how large the weights are, which weight decay holds back
- Update ratio: how much one optimizer step changed the weights, relative to their size

LayerNorm parameters are left out. They are small and change little.
"""

import re
from typing import Dict, List, Optional

import torch

_BLOCK_PART = re.compile(r'trf_blocks\.(\d+)\.(multi_head_attention|feed_forward)\.')


def group_name(param_name: str) -> Optional[str]:
    """The group a parameter is reported under, or None if it is left out."""
    name = param_name.removeprefix('_orig_mod.')  # torch.compile adds this prefix
    match = _BLOCK_PART.match(name)
    if match:
        part = 'attention' if match.group(2) == 'multi_head_attention' else 'ffn'
        return f'block{match.group(1)}_{part}'
    if name.startswith('token_emb.'):
        return 'token_embedding'
    if name.startswith('pos_emb.'):
        return 'position_embedding'
    if name.startswith('out_proj.'):
        return 'output_head'
    return None


class ParameterStats:
    """
    Gradient norm, weight norm and update ratio per parameter group, plus how often gradients were clipped.

    Everything stays on the GPU between logging steps, and metrics() reads it all in one transfer.
    """

    def __init__(self, model: torch.nn.Module, grad_clip: float, log_every_steps: int, device: torch.device):
        self.grad_clip = grad_clip
        self.log_every_steps = log_every_steps
        self.groups: Dict[str, List[torch.nn.Parameter]] = {}
        for name, param in model.named_parameters():
            group = group_name(name)
            if group is not None:
                self.groups.setdefault(group, []).append(param)
        self.clipped_steps = torch.zeros((), device=device)
        self.steps = 0
        self.weights_before_step: Optional[Dict[str, List[torch.Tensor]]] = None

    def before_step(self, global_step: int) -> None:
        """Keep a copy of the weights on logging steps, to measure the update afterwards."""
        if global_step % self.log_every_steps == 0:
            self.weights_before_step = {
                group: [p.detach().clone() for p in params] for group, params in self.groups.items()
            }

    def after_step(self, grad_norm: torch.Tensor) -> None:
        """Count whether this step's gradients were clipped."""
        self.clipped_steps += (grad_norm > self.grad_clip).float()
        self.steps += 1

    def metrics(self, grad_norm: float) -> Dict[str, float]:
        """
        This step's values per group, as wandb metrics. Call after the optimizer step of a logging step.

        Args:
            grad_norm: Total gradient norm before clipping, as returned by clip_grad_norm_
        """
        # The gradients left on the parameters were scaled down by clipping. Undo it to report
        # the norms before clipping, matching train/grad_norm
        clip_scale = min(1.0, self.grad_clip / (grad_norm + 1e-6))

        names, values = [], []
        for group, params in self.groups.items():
            weight_norm = torch.linalg.vector_norm(torch.stack([p.detach().norm() for p in params]))
            grads = [p.grad.norm() for p in params if p.grad is not None]
            grad_norm_group = torch.linalg.vector_norm(torch.stack(grads)) / clip_scale if grads else weight_norm * 0
            names += [f'grads/{group}', f'weights/{group}']
            values += [grad_norm_group, weight_norm]
            if self.weights_before_step is not None:
                before = self.weights_before_step[group]
                update_norm = torch.linalg.vector_norm(
                    torch.stack([(p.detach() - b).norm() for p, b in zip(params, before)])
                )
                names.append(f'update_ratio/{group}')
                values.append(update_norm / (weight_norm + 1e-12))

        names.append('train/clipped_fraction')
        values.append(self.clipped_steps / max(self.steps, 1))

        result = dict(zip(names, torch.stack(values).tolist()))  # one GPU-to-CPU transfer
        self.clipped_steps.zero_()
        self.steps = 0
        self.weights_before_step = None
        return result
