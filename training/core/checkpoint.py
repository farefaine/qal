"""
Checkpoints: what they hold, the files themselves, and starting or resuming a run from them.

The file has three sections:
1. What a checkpoint holds: TrainingMetrics, TrainingState and each process's random state.
2. Checkpoint files: saving, loading, finding the latest one and deleting old ones.
3. Starting or resuming a run: a new run, or a resume from a checkpoint.
"""

import math
import os
import random
import re
import numpy as np
import torch
import yaml
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Callable, List, Dict, Any, Optional, Tuple

from .loggers.wandb_logger import download_run_checkpoint


# ---------------------------------------------------------------------------
# 1. What a checkpoint holds
# ---------------------------------------------------------------------------

@dataclass
class TrainingMetrics:
    """
    The history of a run's metrics, saved in every checkpoint so a resumed run keeps it all.

    Losses, perplexities and tokens_seen get one entry per evaluation, train_step_losses and
    learning_rates one per step, and grad_norms one per log step.
    """
    train_step_losses: List[float] = field(default_factory=list)  # each step's batch loss
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    train_perplexities: List[float] = field(default_factory=list)
    val_perplexities: List[float] = field(default_factory=list)
    tokens_seen: List[int] = field(default_factory=list)
    learning_rates: List[float] = field(default_factory=list)
    grad_norms: List[float] = field(default_factory=list)


@dataclass 
class TrainingState:
    """
    Where a run is and what it has done so far: everything a checkpoint saves besides the model
    and optimizer, so a resumed run continues exactly where it stopped.

    tokens_seen here is the running total. metrics.tokens_seen records it at each evaluation.
    """
    epoch: int
    global_step: int
    metrics: TrainingMetrics
    best_val_loss: float = float('inf')
    tokens_seen: int = 0
    # Early stopping progress, saved so a resumed run keeps counting from where it stopped
    early_stop_best_loss: float = float('inf')
    early_stop_counter: int = 0
    stopped_early: bool = False
    wandb_run_id: Optional[str] = None  # lets a resumed run continue the same wandb run
    # This process's training loss since the last eval. Saved per rank in rank_states, if multi-gpu.
    running_loss_sum: float = 0.0
    running_loss_tokens: int = 0


def capture_rank_state(running_loss_sum: float = 0.0, running_loss_tokens: int = 0) -> Dict[str, Any]:
    """
    Collect what differs between training processes: random generators and partial metrics.

    A checkpoint holds one of these per rank, because each DDP process has its own random
    sequence. The model and optimizer are the same on every rank, so one copy of those is enough.

    Args:
        running_loss_sum: This process's token-weighted training loss since the last eval
        running_loss_tokens: Tokens behind that sum

    Returns:
        The state of this process
    """
    rng_state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_state['cuda'] = torch.cuda.get_rng_state()  # this process's GPU only
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        rng_state['mps'] = torch.mps.get_rng_state()
    return {
        'rng': rng_state,
        'running_loss_sum': running_loss_sum,
        'running_loss_tokens': running_loss_tokens,
    }


def _restore_rng_state(rng_state: Dict[str, Any]) -> None:
    """
    Put every random generator back to a saved state.

    torch.load moves tensors to the training device, but RNG states must be CPU byte tensors.
    """
    random.setstate(rng_state['python'])
    np.random.set_state(rng_state['numpy'])
    torch.set_rng_state(rng_state['torch'].cpu())
    if 'cuda' in rng_state and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng_state['cuda'].cpu())
    if 'mps' in rng_state and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.set_rng_state(rng_state['mps'].cpu())


# ---------------------------------------------------------------------------
# 2. Checkpoint files
# ---------------------------------------------------------------------------

def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """
    Return the underlying model, without DDP or torch.compile wrappers.

    State dicts taken from the unwrapped model have plain parameter names
    (no 'module.' or '_orig_mod.' prefix), so saved weights load into a plain GPT.
    """
    model = getattr(model, 'module', model)      # DDP
    return getattr(model, '_orig_mod', model)    # torch.compile


def _save_atomic(checkpoint: Dict[str, Any], path: str) -> None:
    """Write to a temporary file first, so a crash mid-save never leaves a broken checkpoint."""
    tmp_path = f"{path}.tmp"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def save_checkpoint(
    checkpoint_dir: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    state: TrainingState,
    configs: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
    rank_states: Optional[List[Dict[str, Any]]] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    steps_per_epoch: Optional[int] = None,
) -> str:
    """
    Save model checkpoint with training state.
    
    Args:
        checkpoint_dir: Directory to save checkpoints
        model: The model to save
        optimizer: The optimizer to save
        state: TrainingState dataclass with metrics and progress
        configs: The run's configs as {'model', 'training', 'tokenizer'} (RunConfig.checkpoint_configs)
        is_best: Whether this is the best model so far
        rank_states: capture_rank_state() of every rank, in rank order (default: this process only)
        scaler: FP16 gradient scaler, if there is one
        steps_per_epoch: Training batches per epoch, checked when resuming
    
    Returns:
        Path to saved checkpoint
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    rank_states = rank_states if rank_states is not None else [capture_rank_state()]
    checkpoint = {
        'epoch': state.epoch,
        'global_step': state.global_step,
        'model_state_dict': unwrap_model(model).state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'metrics': asdict(state.metrics),
        'best_val_loss': state.best_val_loss,
        'tokens_seen': state.tokens_seen,
        'early_stop_best_loss': state.early_stop_best_loss,
        'early_stop_counter': state.early_stop_counter,
        'stopped_early': state.stopped_early,
        'wandb_run_id': state.wandb_run_id,
        'rank_states': rank_states,
        'world_size': len(rank_states),
        'steps_per_epoch': steps_per_epoch,
        'timestamp': datetime.now().isoformat(),
        'configs': configs,
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_step_{state.global_step}.pt")
    _save_atomic(checkpoint, checkpoint_path)
    print(f"Saved: {checkpoint_path}")
    
    # Save best model
    if is_best:
        best_path = os.path.join(checkpoint_dir, "best_model.pt")
        _save_atomic(checkpoint, best_path)
        metric = configs['training']['checkpointing']['metric'] if configs else 'best metric'
        print(f"New best model! {metric}={state.best_val_loss:.4f}")
    
    # Save configs as YAML (once)
    _save_configs_yaml(checkpoint_dir, configs)
    
    return checkpoint_path


def _save_configs_yaml(checkpoint_dir: str, configs: Optional[Dict[str, Any]]) -> None:
    """Save configs as YAML for easy inspection (only on first call)."""
    if not configs:
        return
        
    config_dir = os.path.join(checkpoint_dir, "configs")
    if os.path.exists(config_dir):
        return  # Already saved
    
    os.makedirs(config_dir, exist_ok=True)
    for name, cfg in configs.items():
        if cfg:
            path = os.path.join(config_dir, f"{name}.yaml")
            with open(path, 'w') as f:
                yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = 'cuda',
    scaler: Optional[torch.amp.GradScaler] = None,
    restore_rank_state: bool = False,
    rank: int = 0,
    world_size: int = 1,
    validate: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> TrainingState:
    """
    Load a checkpoint file into the model, optimizer and scaler, and return its saved TrainingState.

    The weights load into the unwrapped model, so it works with or without DDP and torch.compile.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to restore state
        device: Device to load tensors to
        scaler: FP16 gradient scaler to restore, if there is one
        restore_rank_state: Continue this rank's random sequence and running loss
        rank: Rank of this process
        world_size: Number of training processes
        validate: Called with the raw checkpoint before anything is loaded; raises to refuse it
    
    Returns:
        TrainingState with restored metrics and progress
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if validate is not None:
        validate(checkpoint)
    
    unwrap_model(model).load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scaler is not None and checkpoint['scaler_state_dict']:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    state = TrainingState(
        epoch=checkpoint['epoch'],
        global_step=checkpoint['global_step'],
        metrics=TrainingMetrics(**checkpoint['metrics']),
        best_val_loss=checkpoint['best_val_loss'],
        tokens_seen=checkpoint['tokens_seen'],
        early_stop_best_loss=checkpoint['early_stop_best_loss'],
        early_stop_counter=checkpoint['early_stop_counter'],
        stopped_early=checkpoint['stopped_early'],
        wandb_run_id=checkpoint['wandb_run_id'],
    )

    if restore_rank_state:
        rank_states = checkpoint['rank_states']
        # A checkpoint from a different number of processes has no state for this rank
        if len(rank_states) == world_size:
            _restore_rng_state(rank_states[rank]['rng'])
            state.running_loss_sum = rank_states[rank]['running_loss_sum']
            state.running_loss_tokens = rank_states[rank]['running_loss_tokens']

    return state


def read_saved_configs(checkpoint_path: str) -> Optional[Dict[str, Any]]:
    """Read only the configs a checkpoint was saved with. The file is memory-mapped, so its weights are not read."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', mmap=True, weights_only=False)
    return checkpoint.get('configs')


def _checkpoint_step(filename: str) -> int:
    """Read the step from a checkpoint_step_<N>.pt filename, so checkpoints can be ordered by step."""
    match = re.fullmatch(r'checkpoint_step_(\d+)\.pt', filename)
    return int(match.group(1)) if match else -1


def cleanup_old_checkpoints(checkpoint_dir: str, keep_last_n: int = 3, keep_every_steps: Optional[int] = None) -> None:
    """
    Delete all but the keep_last_n latest step checkpoints (checkpoint_step_<N>.pt), by step.

    best_model.pt is never deleted, and neither is any checkpoint whose step is a multiple of
    keep_every_steps (kept to start a learning rate decay from later).
    """
    if not os.path.exists(checkpoint_dir):
        return

    checkpoint_files = [
        f for f in os.listdir(checkpoint_dir)
        if f.startswith('checkpoint_') and f.endswith('.pt')
        and not (keep_every_steps and _checkpoint_step(f) % keep_every_steps == 0)
    ]
    
    if len(checkpoint_files) <= keep_last_n:
        return
    
    checkpoint_files.sort(key=_checkpoint_step)
    
    for filename in checkpoint_files[:-keep_last_n]:
        path = os.path.join(checkpoint_dir, filename)
        os.remove(path)
        print(f"Removed: {filename}")


def get_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Find the latest checkpoint for resumption.

    Returns the checkpoint_step_<N>.pt with the highest step. best_model.pt is only a fallback,
    because resuming from it would redo steps that were already trained (if best is not the latest checkpoint).
    """
    if not os.path.exists(checkpoint_dir):
        return None
    
    files = os.listdir(checkpoint_dir)
    periodic = [f for f in files if _checkpoint_step(f) >= 0]
    if periodic:
        return os.path.join(checkpoint_dir, max(periodic, key=_checkpoint_step))

    best_path = os.path.join(checkpoint_dir, "best_model.pt")
    return best_path if os.path.exists(best_path) else None


# ---------------------------------------------------------------------------
# 3. Starting or resuming a run
# ---------------------------------------------------------------------------

@dataclass
class ResumePoint:
    """Where the training loop picks up: step 0 for a new run, or the saved step for a resume."""
    state: TrainingState
    start_epoch: int = 0
    skip_batches: int = 0  # batches of resumed epoch that were already trained


def resume_point_at_step_zero() -> ResumePoint:
    """The ResumePoint of a new run: epoch 0, nothing to skip, and an empty TrainingState."""
    return ResumePoint(state=TrainingState(epoch=0, global_step=0, metrics=TrainingMetrics()))


def find_local_checkpoint(resume_dir: Optional[str], log: Callable = print) -> Optional[str]:
    """
    Find the checkpoint to resume from in a directory given with --resume.

    Asking to resume and having nothing to resume from is an error, not a new run.

    Args:
        resume_dir: The --resume directory, or None
        log: Print function

    Returns:
        Path to the checkpoint, or None if no directory was given
    """
    if not resume_dir:
        return None
    if not os.path.exists(resume_dir):
        raise FileNotFoundError(f"--resume directory not found: {resume_dir}")
    latest_ckpt = get_latest_checkpoint(resume_dir)
    if latest_ckpt is None:
        raise FileNotFoundError(f"--resume directory has no checkpoint: {resume_dir}")
    log(f"│  Found: {os.path.basename(latest_ckpt)}")
    return latest_ckpt


def check_checkpoint_file(path: str) -> None:
    """Check that the --from-checkpoint file exists."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"--from-checkpoint file not found: {path}")


def _settings_to_match(configs: Dict[str, Any]) -> Dict[str, Any]:
    """The settings a resumed run must share with its checkpoint, by name."""
    training = configs['training']
    settings = {f"model.{k}": v for k, v in configs['model']['model'].items()}
    settings['tokenizer.tokenizer_path'] = configs['tokenizer']['tokenizer'].get('tokenizer_path')
    settings['tokenizer.vocab_size'] = configs['tokenizer']['tokenizer'].get('vocab_size')
    sections = {
        'data': ('train_file', 'val_file', 'test_file', 'batch_size', 'max_length', 'stride', 'shuffle', 'drop_last'),
        'training': ('seed', 'initial_lr', 'peak_lr', 'warmup_steps', 'warmup_tokens', 'weight_decay', 'grad_clip',
                     'mixed_precision', 'mixed_precision_dtype'),
        'optimizer': ('betas', 'eps'),
        'scheduler': ('hold_ratio', 'min_lr_ratio', 'decay_start_epoch'),
        'checkpointing': ('metric',),  # the saved best value is in this metric
    }
    for section, keys in sections.items():
        for key in keys:
            settings[f"{section}.{key}"] = training.get(section, {}).get(key)
    return settings


def check_resume_settings(
    checkpoint: Dict[str, Any],
    cfg,
    plan,
    world_size: int,
    continue_as_new_run: bool = False,
    log: Callable = print,
) -> None:
    """
    Refuse to resume under settings that would change what the run means.

    A resume continues the same training. A different batch size, for example, would make the saved
    step point at the wrong place in the data. Settings that only affect reporting and saving
    (evaluation, logging, and checkpointing except its metric) may change.

    The run length may change only when asked for: with --epochs on a resume, or in a new run
    continued from a checkpoint (--from-checkpoint), which may also choose its own decay start.
    Either way the schedule must give the checkpoint's last step the LR it trained with, so the
    LR does not jump.

    Args:
        checkpoint: The raw checkpoint
        cfg: RunConfig of this invocation
        plan: TrainingPlan of this invocation
        world_size: Number of training processes now
        continue_as_new_run: The checkpoint starts a new run instead of resuming its own
        log: Print function

    Raises:
        ValueError: If the settings differ
    """
    changes = []
    saved_configs = checkpoint.get('configs')
    if saved_configs:
        saved = _settings_to_match(saved_configs)
        current = _settings_to_match(cfg.checkpoint_configs)
        free = {'scheduler.decay_start_epoch'} if continue_as_new_run else set()
        changes += [f"{k}: {saved[k]} -> {current[k]}" for k in saved if saved[k] != current[k] and k not in free]

        saved_epochs = saved_configs['training']['training']['num_epochs']
        new_epochs = cfg.train['training']['num_epochs']
        if saved_epochs != new_epochs:
            new = f"auto ({plan.num_epochs})" if new_epochs == 'auto' else new_epochs
            if continue_as_new_run or cfg.epochs_given:
                log(f"│  ⚠ Epochs changed: {saved_epochs} -> {new}. The LR schedule is recomputed for the new length.")
            else:
                changes.append(f"training.num_epochs: {saved_epochs} -> {new} (pass --epochs to set the run length)")

    if checkpoint.get('world_size') not in (None, world_size):
        changes.append(f"world_size: {checkpoint['world_size']} -> {world_size}")
    if checkpoint.get('steps_per_epoch') not in (None, plan.steps_per_epoch):
        changes.append(f"steps_per_epoch: {checkpoint['steps_per_epoch']} -> {plan.steps_per_epoch}")

    # The LR the checkpoint's last step trained with, against the LR this schedule gives that step
    saved_lrs = checkpoint['metrics']['learning_rates']
    if saved_lrs:
        step = checkpoint['global_step']
        saved_lr, new_lr = saved_lrs[-1], plan.lr_at(step)
        if not math.isclose(saved_lr, new_lr, rel_tol=1e-6):
            changes.append(f"LR at step {step}: {saved_lr:.4g} -> {new_lr:.4g}")

    if changes:
        raise ValueError(
            "Cannot continue from this checkpoint: these settings differ from it:\n  " + "\n  ".join(changes) +
            "\nUse the checkpoint's settings, and a schedule that matches its LR at its last step."
        )


def restore_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg,
    plan,
    scaler: Optional[torch.amp.GradScaler] = None,
    rank: int = 0,
    world_size: int = 1,
    continue_as_new_run: bool = False,
    log: Callable = print,
) -> ResumePoint:
    """
    Load a checkpoint and determine the epoch and step where training continues.

    Args:
        checkpoint_path: Path to the checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to restore
        device: Device to load tensors to
        cfg: RunConfig of this invocation
        plan: TrainingPlan of this invocation
        scaler: FP16 gradient scaler to restore, if there is one
        rank: Rank of this process
        world_size: Number of training processes
        continue_as_new_run: Start a new run from the checkpoint (--from-checkpoint) instead of resuming
            its own run. The new run keeps the metric history but logs to a new wandb run.
        log: Print function

    Returns:
        ResumePoint
    """
    def validate(checkpoint):
        check_resume_settings(checkpoint, cfg, plan, world_size, continue_as_new_run, log)
        # A resumed run keeps the record of the checkpoint it was first continued from
        saved_training = (checkpoint.get('configs') or {}).get('training', {}).get('training', {})
        if not continue_as_new_run and 'continued_from' in saved_training:
            cfg.train['training']['continued_from'] = saved_training['continued_from']

    state = load_checkpoint(
        checkpoint_path, model, optimizer, device, scaler=scaler,
        restore_rank_state=True, rank=rank, world_size=world_size, validate=validate,
    )
    if continue_as_new_run:
        # A new wandb run, and early stopping decides afresh under the new schedule
        state.wandb_run_id = None
        state.stopped_early = False
        state.early_stop_best_loss = float('inf')
        state.early_stop_counter = 0

    # Continue from the saved step, which may be mid-epoch
    steps_per_epoch = plan.steps_per_epoch
    start_epoch = state.global_step // steps_per_epoch
    skip_batches = state.global_step % steps_per_epoch
    action = "Continuing as a new run from" if continue_as_new_run else "Resuming at"
    log(f"│  {action}: epoch {start_epoch}, step {state.global_step} (skipping {skip_batches} batches), tokens {state.tokens_seen:,}")
    return ResumePoint(state=state, start_epoch=start_epoch, skip_batches=skip_batches)


def final_results_path(run_name: str) -> str:
    """The file written last when a run finishes. Its absence means the outputs are incomplete."""
    return f"artifacts/experiments/{run_name}/final_results.json"


def run_already_complete(point: ResumePoint, plan, run_name: str, log: Callable = print) -> bool:
    """
    Check whether a resumed run already finished training and saved its final outputs.

    Only a run with no training steps left can be complete: it stopped early or reached its last step.
    If it saved its final outputs too, there is nothing to do and the script exits.
    If it crashed just before saving final results, the training loop is skipped so only the final stage runs.
    Any other run is left unchanged.

    Args:
        point: ResumePoint of this run, updated in place if the training loop is skipped
        plan: TrainingPlan
        run_name: Name of this run
        log: Print function

    Returns:
        True if the run is complete
    """
    state = point.state
    if not (state.stopped_early or state.global_step >= plan.total_steps):
        return False
    if os.path.exists(final_results_path(run_name)):
        reason = "stopped early" if state.stopped_early else "finished"
        log(f"│  ✗ This run already {reason} at step {state.global_step} (total_steps={plan.total_steps}). Nothing to do.")
        return True
    log(f"│  Training finished at step {state.global_step}, but its final outputs are missing. Finishing them.")
    point.start_epoch = plan.num_epochs
    return False


def start_or_resume_run(
    args,
    run_name: str,
    cfg,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    plan,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[ResumePoint, str, str]:
    """
    Start a new run, or resume one from a checkpoint, and pick the run's name and checkpoint directory.

    - New run (no --resume): no checkpoint is read. A new name and directory, starting at step 0.
    - Resume (--resume or --resume-wandb): a previously stopped run continues from its saved step, with its
      original name, directory and saved state.
    - Continue as a new run (--from-checkpoint): training continues from that checkpoint file's step and
      state, under a new name, directory and wandb run. Used to train longer or decay from a kept checkpoint.

    Args:
        args: Parsed command line arguments (resume, resume_wandb, from_checkpoint)
        run_name: The name generated for this run, or the original name if resuming
        cfg: RunConfig of this run
        model: Model to load weights into
        optimizer: Optimizer to restore from the checkpoint, if resuming, otherwise a new optimizer is created
        device: Device to load tensors to
        plan: TrainingPlan of this run
        scaler: FP16 gradient scaler to restore from the checkpoint, if there is one, otherwise a new scaler is created

    Returns:
        point: Where training continues, as a ResumePoint. A resume picks up the checkpoint's
            TrainingState at the exact batch where it stopped. A new run starts at step 0 with an
            empty TrainingState.
        run_name: The run's name. A resume keeps the original one; a new run gets a new one
        checkpoint_dir: The folder this run saves its checkpoints to
    """
    resume_dir = args.resume
    latest_ckpt = find_local_checkpoint(args.resume)

    if args.resume_wandb:
        print(f"│  Downloading {args.resume_wandb} from wandb...")
        resume_dir = f"artifacts/checkpoints/{args.resume_wandb}"
        os.makedirs(resume_dir, exist_ok=True)
        wandb_project = cfg.train['logging'].get('wandb_project', 'tigrinya-lm')
        latest_ckpt = download_run_checkpoint(wandb_project, args.resume_wandb, resume_dir)
        if latest_ckpt is None:
            raise FileNotFoundError(f"No checkpoint in wandb for run: {args.resume_wandb}")
        print(f"│  Downloaded: {os.path.basename(latest_ckpt)}")

    if args.from_checkpoint:
        check_checkpoint_file(args.from_checkpoint)
        print(f"│  Continuing from: {args.from_checkpoint}")
        point = restore_checkpoint(
            args.from_checkpoint, model, optimizer, device, cfg, plan, scaler, continue_as_new_run=True,
        )
        checkpoint_dir = f"artifacts/checkpoints/{run_name}"
    elif latest_ckpt is None:
        print("│  Starting a new training run")
        point = resume_point_at_step_zero()
        checkpoint_dir = f"artifacts/checkpoints/{run_name}"
    else:
        point = restore_checkpoint(latest_ckpt, model, optimizer, device, cfg, plan, scaler)
        # A resumed run keeps its original name and folder
        run_name = os.path.basename(os.path.normpath(resume_dir))
        checkpoint_dir = resume_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    return point, run_name, checkpoint_dir
