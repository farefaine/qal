"""
Optimizer setup.
"""

from typing import Callable

import torch


def get_param_groups(model: torch.nn.Module, weight_decay: float) -> list:
    """
    Split parameters into AdamW groups with and without weight decay.

    Parameters with 2 or more dimensions (weight matrices and embedding tables) are decayed.
    1-D parameters (biases and LayerNorm scale/shift) are not, since pulling them toward
    zero only works against what they do.

    Args:
        model: Model whose trainable parameters to group
        weight_decay: Weight decay for the decayed group

    Returns:
        List of two param-group dicts for torch.optim.AdamW
    """
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    return [
        {'params': decay, 'weight_decay': weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ]


def build_optimizer(
    model: torch.nn.Module,
    train_cfg: dict,
    fused: bool,
    log: Callable = print,
) -> torch.optim.AdamW:
    """
    Create AdamW from the training config.

    Args:
        model: Model to optimize
        train_cfg: Training configuration dict
        fused: Use the fused implementation (CUDA only)
        log: Print function

    Returns:
        The optimizer
    """
    opt_cfg = train_cfg.get('optimizer', {})
    weight_decay = train_cfg['training']['weight_decay']
    # Decay 2-D weights (matrices, embeddings); no decay on biases and LayerNorm
    param_groups = get_param_groups(model, weight_decay)
    n_decay = sum(p.numel() for p in param_groups[0]['params'])
    n_no_decay = sum(p.numel() for p in param_groups[1]['params'])
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=float(train_cfg['training']['initial_lr']),  # Overwritten every step by the LR schedule
        betas=tuple(opt_cfg.get('betas', (0.9, 0.999))),
        eps=float(opt_cfg.get('eps', 1e-8)),
        fused=fused,
    )
    log(f"│  Optimizer: AdamW (wd={weight_decay} on {n_decay:,} params, none on {n_no_decay:,})")
    return optimizer
