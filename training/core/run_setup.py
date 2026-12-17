"""
Setting up a run: seeds, run name and device.
"""

import contextlib
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import numpy as np
import torch

from config import load_config

from .checkpoint import get_latest_checkpoint, read_saved_configs


def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility across all frameworks.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    print(f"Random seed set to: {seed}")


@dataclass
class RunConfig:
    """The three YAML configs that describe a run, each as loaded from its file."""
    train: dict
    model: dict
    tokenizer: dict
    epochs_given: bool = False  # --epochs was passed, so a resume may change the run length

    @property
    def checkpoint_configs(self) -> dict:
        """The configs in the form save_checkpoint stores them."""
        return {"model": self.model, "training": self.train, "tokenizer": self.tokenizer}


def _keep_saved_run_length(args, cfg: RunConfig, log: Callable = print) -> None:
    """
    On --resume, take the run length and decay start from the run's latest checkpoint.

    The LR schedule depends on both, so a resume that fell back to the config file's values would
    continue a different run. --epochs still overrides the length. A different --decay-start-epoch
    is refused later (check_resume_settings), since that takes a new run (--from-checkpoint).

    Args:
        args: Parsed command line arguments
        cfg: RunConfig, updated in place
        log: Print function
    """
    checkpoint_path = get_latest_checkpoint(args.resume) if args.resume else None
    saved = read_saved_configs(checkpoint_path) if checkpoint_path else None
    if not saved:
        return

    # None means hold_ratio places the decay
    decay_start_epoch = saved['training'].get('scheduler', {}).get('decay_start_epoch')
    cfg.train.setdefault('scheduler', {})['decay_start_epoch'] = decay_start_epoch
    if args.epochs is None:
        cfg.train['training']['num_epochs'] = saved['training']['training']['num_epochs']
        log(f"│  Run length from checkpoint: epochs={cfg.train['training']['num_epochs']}")


def load_run_config(args, log: Callable = print) -> RunConfig:
    """
    Load the configs named on the command line, check them, and apply command line overrides.

    With --resume, the run length comes from the checkpoint unless it is overridden.

    Args:
        args: Parsed command line arguments
        log: Print function

    Returns:
        RunConfig
    """
    cfg = RunConfig(
        train=load_config(f'config/training/{args.training}.yaml'),
        model=load_config(f'config/model/{args.model}.yaml'),
        tokenizer=load_config(f'config/tokenizer/{args.tokenizer}.yaml'),
        epochs_given=args.epochs is not None,
    )
    log(f"│  Loaded: model/{args.model}, training/{args.training}, tokenizer/{args.tokenizer}")

    # The position embedding only has context_length rows, so longer windows would crash
    if cfg.train['data']['max_length'] > cfg.model['model']['context_length']:
        raise ValueError(
            f"data.max_length ({cfg.train['data']['max_length']}) exceeds the model's "
            f"context_length ({cfg.model['model']['context_length']})"
        )

    _keep_saved_run_length(args, cfg, log)

    overrides = []
    if args.epochs is not None:
        cfg.train['training']['num_epochs'] = args.epochs
        overrides.append(f"epochs={args.epochs}")
    if args.batch_size is not None:
        cfg.train['data']['batch_size'] = args.batch_size
        overrides.append(f"batch={args.batch_size}")
    if args.lr is not None:
        cfg.train['training']['peak_lr'] = args.lr
        overrides.append(f"lr={args.lr}")
    if args.warmup_tokens is not None:
        cfg.train['training']['warmup_tokens'] = args.warmup_tokens
        overrides.append(f"warmup_tokens={args.warmup_tokens:,}")
    if args.beta2 is not None:
        beta1 = cfg.train['optimizer'].get('betas', [0.9, 0.999])[0]
        cfg.train['optimizer']['betas'] = [beta1, args.beta2]
        overrides.append(f"beta2={args.beta2}")
    if args.weight_decay is not None:
        cfg.train['training']['weight_decay'] = args.weight_decay
        overrides.append(f"weight_decay={args.weight_decay}")
    if args.decay_start_epoch is not None:
        cfg.train.setdefault('scheduler', {})['decay_start_epoch'] = args.decay_start_epoch
        overrides.append(f"decay_start_epoch={args.decay_start_epoch:g}")
        if args.epochs is None and not args.resume:
            # The run length follows from the decay start and hold_ratio (TrainingPlan)
            cfg.train['training']['num_epochs'] = 'auto'
            overrides.append("epochs=auto")
    if args.from_checkpoint:
        # Saved with the run's configs, so the run records where it started
        cfg.train['training']['continued_from'] = args.from_checkpoint
    if args.seed is not None:
        cfg.train['training']['seed'] = args.seed
        overrides.append(f"seed={args.seed}")
    if args.no_wandb or args.debug:
        cfg.train['logging']['use_wandb'] = False
        overrides.append("wandb=off")
    if overrides:
        log(f"│  Overrides: {', '.join(overrides)}")

    return cfg


def create_run_name(cfg: RunConfig, world_size: int = 1) -> str:
    """
    Create an informative run name from the loaded configs.

    Format: L{layers}H{heads}C{context}D{emb_dim}_B{batch}[x{gpus}]_T{vocab}k_CL{max_length}[_ST{stride}]_LR{lr}_{MMDD_HHMMSS}

    The timestamp goes down to the second, so two runs only share a name if they start in the same second.

    Examples:
        Single GPU: L4H4C256D256_B32_T8k_CL128_LR3e-4_1209_033015
        Multi GPU:  L4H4C256D256_B48x4_T8k_CL128_ST64_LR3e-4_1209_033015

    Args:
        cfg: Loaded run configs
        world_size: Number of GPUs (1 for single GPU)

    Returns:
        Formatted run name string
    """
    m = cfg.model['model']
    data = cfg.train['data']
    batch_size, max_length, stride = data['batch_size'], data['max_length'], data['stride']
    vocab_k = cfg.tokenizer['tokenizer']['vocab_size'] // 1000
    timestamp = datetime.now().strftime('%m%d_%H%M%S')

    # Include GPU count in batch if multi-GPU
    batch_str = f"B{batch_size}x{world_size}" if world_size > 1 else f"B{batch_size}"

    # Stride is left out when it equals the window length (no overlap)
    stride_str = f"_ST{stride}" if stride != max_length else ""

    # Compact scientific notation (e.g., 3e-4 instead of 0.0003)
    learning_rate = float(cfg.train['training']['peak_lr'])
    lr_str = f"{learning_rate:.1e}".replace(".0e", "e").replace("e-0", "e-").replace("e+0", "e")  # 1.5e-3, 3e-4

    return (
        f"L{m['n_layers']}H{m['n_heads']}C{m['context_length']}D{m['emb_dim']}_"
        f"{batch_str}_T{vocab_k}k_CL{max_length}{stride_str}_LR{lr_str}_{timestamp}"
    )


def select_device(name: str = 'auto') -> torch.device:
    """
    Pick the training device.

    Args:
        name: 'cuda', 'mps' or 'cpu', or 'auto' to check in that order

    Returns:
        torch.device
    """
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def clear_device_cache(device: torch.device) -> None:
    """Release cached GPU memory before training starts."""
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()


@contextlib.contextmanager
def stage(title: str, log: Callable = print):
    """Print a box around one setup stage's output."""
    log("\n" + f"┌─ {title} ".ljust(59, "─") + "┐")
    yield
    log("└" + "─" * 58 + "┘")
