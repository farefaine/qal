"""
The schedule of a training run, calculated from the training config and the dataloader length.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from .lr_schedule import get_lr


def _epochs_to_decay_from(
    decay_start_epoch: float, hold_ratio: float, steps_per_epoch: int, warmup_steps_for: Callable[[int], int],
) -> int:
    """
    The run length whose decay, placed by hold_ratio, starts at decay_start_epoch.

    A run of T steps with W warmup steps decays from W + hold_ratio * (T - W), so a decay starting at
    step S needs T = W + (S - W) / hold_ratio. With hold_ratio 0.8 the decay is the last 20% of the
    steps after warmup, the same share as in a full run. The result is rounded to whole epochs.

    Warmup can depend on the run length (warmup_tokens: auto), so the length is recomputed until it settles.

    Args:
        decay_start_epoch: Epoch where the decay starts
        hold_ratio: Fraction of the post-warmup steps held at peak LR
        steps_per_epoch: Number of training batches per epoch
        warmup_steps_for: Warmup steps of a run with a given number of total steps

    Returns:
        Number of epochs
    """
    decay_start_step = round(decay_start_epoch * steps_per_epoch)
    shortest = int(decay_start_epoch) + 1  # at least one step of decay
    num_epochs = shortest
    for _ in range(10):
        warmup = warmup_steps_for(num_epochs * steps_per_epoch)
        total_steps = warmup + (decay_start_step - warmup) / hold_ratio
        new_epochs = max(shortest, round(total_steps / steps_per_epoch))
        if new_epochs == num_epochs:
            break
        num_epochs = new_epochs
    return num_epochs


@dataclass(frozen=True)
class TrainingPlan:
    """How long a pretraining run should be, how the learning rate moves, and when it evaluates and saves."""
    # Length
    num_epochs: int
    steps_per_epoch: int
    total_steps: int
    tokens_per_step: int
    # Learning rate
    initial_lr: float
    peak_lr: float
    min_lr: float
    warmup_steps: int
    hold_ratio: float
    decay_start_step: int  # first step of the decay phase, after warmup and the hold at peak LR
    decay_start_epoch: Optional[float]  # set when the decay start is chosen in epochs instead of by hold_ratio
    epochs_from_decay_start: bool  # num_epochs: auto, calculated from decay_start_epoch and hold_ratio
    grad_clip: float
    # Evaluation and logging
    eval_every_steps: int
    val_batches: Optional[int]
    log_every_steps: int
    progress_every_steps: int
    # Checkpointing
    save_every_steps: int
    keep_last_n: int
    keep_every_steps: Optional[int]
    save_best: bool
    best_metric: str
    # Early stopping
    patience: int
    min_delta: float
    wait_for_decay: bool

    def is_kept_step(self, step: int) -> bool:
        """Whether a checkpoint at this step is saved and never deleted (checkpointing.keep_every_epochs)."""
        return bool(self.keep_every_steps) and step % self.keep_every_steps == 0

    @classmethod
    def from_config(
        cls, train_cfg: dict, steps_per_epoch: int, num_params: Optional[int] = None, world_size: int = 1,
    ) -> "TrainingPlan":
        """
        Build the training plan from the training config.

        Eval and checkpoint spacing is set in epochs by default, so it does not depend on run length.
        An explicit *_every_steps value overrides it.

        Args:
            train_cfg: Training configuration dict
            steps_per_epoch: Number of training batches per epoch (per process)
            num_params: Number of model parameters, needed for warmup_tokens: auto
            world_size: Number of training processes, each training on its own batch

        Returns:
            TrainingPlan
        """
        training = train_cfg['training']
        tokens_per_step = train_cfg['data']['batch_size'] * train_cfg['data']['max_length'] * world_size
        peak_lr = float(training['peak_lr'])
        sched_cfg = train_cfg.get('scheduler', {})

        eval_cfg = train_cfg['evaluation']
        eval_every_steps = eval_cfg.get('eval_every_steps') or max(1, round(steps_per_epoch * eval_cfg.get('eval_every_epochs', 0.25)))

        checkpoint_cfg = train_cfg['checkpointing']
        save_every_steps = checkpoint_cfg.get('save_every_steps') or max(1, round(steps_per_epoch * checkpoint_cfg.get('save_every_epochs', 1)))
        keep_every_epochs = checkpoint_cfg.get('keep_every_epochs')
        keep_every_steps = steps_per_epoch * keep_every_epochs if keep_every_epochs else None

        def warmup_steps_for(total_steps: int) -> int:
            """
            Warmup is set in tokens when warmup_tokens is given, so changing the batch size keeps
            the same warmup in data. warmup_steps is a fixed step count.
            """
            warmup_tokens = training.get('warmup_tokens')
            if warmup_tokens == 'auto':
                # One token per model parameter, capped at 20% of the run (Porian et al., 2024)
                if num_params is None:
                    raise ValueError("warmup_tokens: auto needs the model's parameter count")
                warmup_tokens = min(num_params, 0.2 * total_steps * tokens_per_step)
            if warmup_tokens:
                return max(1, round(warmup_tokens / tokens_per_step))
            return training['warmup_steps']

        # The decay starts after hold_ratio of the post-warmup steps, unless decay_start_epoch
        # names the epoch. That lets a run continued from a checkpoint decay from a chosen point.
        hold_ratio = sched_cfg.get('hold_ratio', 0.5)
        decay_start_epoch = sched_cfg.get('decay_start_epoch')
        num_epochs = training['num_epochs']
        epochs_from_decay_start = num_epochs == 'auto'
        if epochs_from_decay_start:
            if decay_start_epoch is None:
                raise ValueError("num_epochs: auto needs scheduler.decay_start_epoch")
            if hold_ratio <= 0:
                raise ValueError("num_epochs: auto needs scheduler.hold_ratio above 0; set the number of epochs instead")
            num_epochs = _epochs_to_decay_from(decay_start_epoch, hold_ratio, steps_per_epoch, warmup_steps_for)
        total_steps = steps_per_epoch * num_epochs
        warmup_steps = warmup_steps_for(total_steps)

        if decay_start_epoch is None:
            decay_start_step = warmup_steps + int((total_steps - warmup_steps) * hold_ratio)
        else:
            decay_start_step = round(decay_start_epoch * steps_per_epoch)
            if not warmup_steps <= decay_start_step < total_steps:
                raise ValueError(
                    f"decay_start_epoch {decay_start_epoch} must fall after warmup "
                    f"({warmup_steps / steps_per_epoch:.2f} epochs) and before the last epoch ({num_epochs})"
                )

        early_stopping_cfg = train_cfg.get('early_stopping', {})
        if 'patience_epochs' in early_stopping_cfg:
            # Patience is set in epochs and converted to a number of evaluations
            patience = max(1, round(early_stopping_cfg['patience_epochs'] * steps_per_epoch / eval_every_steps))
        else:
            patience = early_stopping_cfg.get('patience', 10)

        return cls(
            num_epochs=num_epochs,
            steps_per_epoch=steps_per_epoch,
            total_steps=total_steps,
            tokens_per_step=tokens_per_step,
            initial_lr=float(training['initial_lr']),
            peak_lr=peak_lr,
            min_lr=sched_cfg.get('min_lr_ratio', 0.01) * peak_lr,
            warmup_steps=warmup_steps,
            hold_ratio=hold_ratio,
            decay_start_step=decay_start_step,
            decay_start_epoch=decay_start_epoch,
            epochs_from_decay_start=epochs_from_decay_start,
            grad_clip=training['grad_clip'],
            eval_every_steps=eval_every_steps,
            val_batches=eval_cfg.get('val_batches'),  # None = full validation set
            log_every_steps=train_cfg['logging']['log_every_steps'],
            progress_every_steps=train_cfg['logging'].get('progress_every_steps', 10),  # progress bar refresh
            save_every_steps=save_every_steps,
            keep_last_n=checkpoint_cfg['keep_last_n'],
            keep_every_steps=keep_every_steps,  # checkpoints at these steps are never deleted
            save_best=checkpoint_cfg['save_best'],
            best_metric=checkpoint_cfg['metric'],  # 'val_loss' or 'val_perplexity'
            patience=patience,
            min_delta=early_stopping_cfg.get('min_delta', 0.001),
            # Validation loss at peak LR is noisy and drops once the LR decays,
            # so early stopping can wait for the decay phase
            wait_for_decay=early_stopping_cfg.get('wait_for_decay', False),
        )

    def lr_at(self, step: int) -> float:
        """The learning rate of a step under this schedule (warmup, hold at peak, cosine decay)."""
        return get_lr(
            step=step,
            warmup_steps=self.warmup_steps,
            total_steps=self.total_steps,
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            initial_lr=self.initial_lr,
            decay_start=self.decay_start_step,
        )

    def set_lr(self, optimizer: torch.optim.Optimizer, step: int) -> float:
        """
        Apply the learning rate schedule for a step.

        Returns:
            The learning rate set on the optimizer
        """
        lr = self.lr_at(step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        return lr

    def print_schedule(self, log: Callable = print) -> None:
        """Print the run length and learning rate schedule."""
        log(f"│  Epochs: {self.num_epochs} | Steps: {self.total_steps:,} | Warmup: {self.warmup_steps} steps, "
            f"{self.warmup_steps * self.tokens_per_step / 1e6:.1f}M tokens ({self.warmup_steps / self.total_steps:.1%})")
        log(f"│  LR: {self.initial_lr:.2g} → {self.peak_lr:.2g} → {self.min_lr:.2g} | Grad clip: {self.grad_clip}")
        if self.warmup_steps >= self.total_steps:
            log(f"│  ⚠ Warmup ({self.warmup_steps:,} steps) takes the whole run ({self.total_steps:,} steps): "
                f"no steps are left for the hold or the decay")
            return
        source = "decay_start_epoch" if self.decay_start_epoch is not None else f"hold ratio {self.hold_ratio}"
        log(f"│  Decay starts at step {self.decay_start_step:,} "
            f"(epoch {self.decay_start_step / self.steps_per_epoch:.1f}, {source})")
        decay_steps = self.total_steps - self.decay_start_step
        decay_share = decay_steps / (self.total_steps - self.warmup_steps)
        length_source = f", run length set from hold ratio {self.hold_ratio}" if self.epochs_from_decay_start else ""
        log(f"│  Decay: {decay_steps:,} steps ({decay_steps / self.steps_per_epoch:.1f} epochs, "
            f"{decay_share:.0%} of the steps after warmup{length_source})")

    def print_eval_and_save_intervals(self, log: Callable = print) -> None:
        """Print how often the run evaluates and saves, and when it stops early."""
        log(f"│  Eval: every {self.eval_every_steps} steps ({self.eval_every_steps / self.steps_per_epoch:.2f} epochs), "
            f"val batches: {self.val_batches or 'all'} | Save: every {self.save_every_steps} steps")
        if self.keep_every_steps:
            log(f"│  Keep: every checkpoint at a multiple of {self.keep_every_steps:,} steps "
                f"({self.keep_every_steps // self.steps_per_epoch} epochs)")
        log(f"│  Early stop: patience={self.patience} evals ({self.patience * self.eval_every_steps / self.steps_per_epoch:.1f} epochs), "
            f"min_delta={self.min_delta}" + (" | only once the LR decays" if self.wait_for_decay else ""))
