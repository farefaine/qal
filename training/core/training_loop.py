"""
The single-GPU training loop.

train() reads top to bottom as one training step: forward, backward, then evaluate and save when
they are due. The functions above it hold the detail of each of those.
"""

import os
import time
from dataclasses import dataclass, fields
from typing import List, Optional

import torch
from tokenizers import Tokenizer
from tqdm import tqdm

from .checkpoint import TrainingState, capture_rank_state, cleanup_old_checkpoints, save_checkpoint
from .dataloaders import RunLoaders
from .evaluation import calc_batch_loss, calculate_perplexity, evaluate_loss
from .generation import generate_text, text_to_token_ids, token_ids_to_text
from .loggers.wandb_logger import log_generated_samples as wandb_log_samples
from .loggers.wandb_logger import log_metrics as wandb_log_metrics
from .loggers.wandb_logger import log_system_metrics as wandb_log_system
from .loggers.wandb_logger import upload_best_checkpoint
from .compute_precision import ComputePrecision
from .parameter_stats import ParameterStats
from .run_setup import RunConfig
from .training_plan import TrainingPlan


@dataclass(frozen=True)
class SampleSettings:
    """Sampling settings for the text generated during training (evaluation.sampling in the config)."""
    max_new_tokens: int = 50
    temperature: float = 0.9
    top_k: int = 25
    top_p: float = 0.95
    repetition_penalty: float = 1.2

    @classmethod
    def from_config(cls, train_cfg: dict) -> "SampleSettings":
        """Read the settings from the training config, using the defaults above for any left out."""
        sampling = train_cfg['evaluation'].get('sampling') or {}
        return cls(**{f.name: sampling[f.name] for f in fields(cls) if f.name in sampling})


class EarlyStopping:
    """
    Stops training when the validation loss has not improved by min_delta for patience evals.

    Progress is kept on TrainingState, so it is saved in checkpoints and survives a resume.
    """

    def __init__(self, state: TrainingState, patience: int, min_delta: float):
        self.state = state
        self.patience = patience
        self.min_delta = min_delta
        self.stopped = False

    @property
    def counter(self) -> int:
        """Evaluations since the last improvement."""
        return self.state.early_stop_counter

    def update(self, val_loss: float) -> None:
        """Record the validation loss of an evaluation."""
        if val_loss < self.state.early_stop_best_loss - self.min_delta:
            self.state.early_stop_best_loss = val_loss
            self.state.early_stop_counter = 0
            return
        self.state.early_stop_counter += 1
        if self.state.early_stop_counter >= self.patience:
            print(f"\n⚠ Early stopping triggered: no improvement for {self.patience} evaluations")
            self.stopped = True
            self.state.stopped_early = True


class Throughput:
    """
    Training speed: tokens and steps per second, with evaluation, checkpoint and sampling time left out.

    The GPU runs behind the CPU, so a clock reading is only accurate right after the CPU has waited
    for the GPU. rate() is called right after the loss is read with .item(), which does that wait.
    """

    def __init__(self, num_params: int, tokens_seen: int, global_step: int):
        self.num_params = num_params
        self.total_train_seconds = 0.0
        self.total_train_tokens = 0
        self.seconds_by_task = {'eval': 0.0, 'checkpoint': 0.0, 'sample': 0.0}
        self._start_interval(tokens_seen, global_step)

    def _start_interval(self, tokens_seen: int, global_step: int) -> None:
        self.interval_start = time.perf_counter()
        self.interval_tokens = tokens_seen
        self.interval_step = global_step
        self.interval_excluded = 0.0

    def exclude(self, task: str, seconds: float) -> None:
        """Leave time spent outside training (eval, checkpoint, sample) out of the speed."""
        self.interval_excluded += seconds
        self.seconds_by_task[task] += seconds

    def rate(self, tokens_seen: int, global_step: int) -> dict:
        """Speed since the last call, as wandb metrics. Starts the next interval."""
        seconds = time.perf_counter() - self.interval_start - self.interval_excluded
        tokens = tokens_seen - self.interval_tokens
        steps = global_step - self.interval_step
        self.total_train_seconds += seconds
        self.total_train_tokens += tokens
        self._start_interval(tokens_seen, global_step)
        tokens_per_sec = tokens / seconds if seconds > 0 else 0.0
        return {
            'perf/tokens_per_sec': tokens_per_sec,
            'perf/steps_per_sec': steps / seconds if seconds > 0 else 0.0,
            # Forward + backward is about 6 FLOPs per parameter per token
            'perf/achieved_tflops': 6 * self.num_params * tokens_per_sec / 1e12,
        }

    def summary(self) -> dict:
        """Totals for this session of the run (a resumed run starts again from zero)."""
        avg = self.total_train_tokens / self.total_train_seconds if self.total_train_seconds > 0 else 0.0
        return {
            'avg_tokens_per_sec': avg,
            'avg_achieved_tflops': 6 * self.num_params * avg / 1e12,
            'train_minutes': self.total_train_seconds / 60,
            'eval_minutes': self.seconds_by_task['eval'] / 60,
            'checkpoint_minutes': self.seconds_by_task['checkpoint'] / 60,
            'sample_minutes': self.seconds_by_task['sample'] / 60,
        }


@dataclass
class TrainingContext:
    """Everything the training loop works with."""
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    tokenizer: Tokenizer
    loaders: RunLoaders
    plan: TrainingPlan
    precision: ComputePrecision
    cfg: RunConfig
    device: torch.device
    run_name: str
    checkpoint_dir: str
    state: TrainingState
    use_wandb: bool
    upload_checkpoints: bool
    start_epoch: int = 0
    skip_batches: int = 0
    train_step_losses: Optional[torch.Tensor] = None  # each step's loss, kept on device
    throughput: Optional[Throughput] = None  # training speed
    parameter_stats: Optional[ParameterStats] = None  # per-group gradient, weight and update sizes

    @property
    def eval_model(self) -> torch.nn.Module:
        """The model to evaluate and sample with."""
        return self.model


def unpack_batch(batch):
    """Return (input_ids, target_ids) from a dataloader batch."""
    if isinstance(batch, dict):
        return batch['input_ids'], batch['target_ids']
    if isinstance(batch, (tuple, list)):
        return batch
    raise ValueError(f"Unexpected batch type: {type(batch)}")


def backward_and_step(
    loss: torch.Tensor,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    grad_clip: float,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> torch.Tensor:
    """
    Backward pass, gradient clipping and optimizer step. Call outside autocast().

    Returns:
        Gradient norm before clipping
    """
    if scaler is None:
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        return grad_norm

    # FP16 only: scale the loss so small gradients don't underflow, and unscale before clipping
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    scaler.step(optimizer)
    scaler.update()
    return grad_norm


def generate_samples(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompts: List[str],
    device: torch.device,
    precision: ComputePrecision,
    context_size: int,
    settings: SampleSettings,
    verbose: bool = True,
) -> List[str]:
    """
    Generate one text per prompt, under the same compute precision as training.

    Sampling draws random numbers. It runs on a forked random state, so how often samples are
    generated has no effect on training.

    Args:
        model: Model to put in eval mode while generating, and back in train mode afterwards
        tokenizer: Tokenizer
        prompts: Prompts to continue
        device: Device to run on
        precision: ComputePrecision
        context_size: Model's context length
        settings: SampleSettings
        verbose: Print the prompts and generated text

    Returns:
        The generated texts
    """
    samples = []
    on_cpu = device.type == 'cpu'
    with torch.random.fork_rng(devices=[] if on_cpu else [device], device_type='cuda' if on_cpu else device.type):
        for prompt in prompts:
            if verbose:
                print(f"\nPrompt: {prompt}")
            model.eval()
            encoded = text_to_token_ids(prompt, tokenizer).to(device)
            with torch.no_grad(), precision.autocast():
                token_ids = generate_text(
                    model=model,
                    idx=encoded,
                    max_new_tokens=settings.max_new_tokens,
                    context_size=context_size,
                    temperature=settings.temperature,
                    top_k=settings.top_k,
                    top_p=settings.top_p,
                    repetition_penalty=settings.repetition_penalty,
                )
            text = token_ids_to_text(token_ids, tokenizer)
            if verbose:
                print(text.replace('\n', ' '))
            samples.append(text)
            model.train()
    return samples


def log_step_metrics(ctx, loss, grad_norm, lr, epoch, batch_pbar, is_eval_step: bool) -> None:
    """Log this step's loss, grad norm and learning rate to wandb, the metrics and the progress bar, when their interval is due."""
    state, plan = ctx.state, ctx.plan

    # The CPU queues work for the GPU and runs ahead of it. Reading a value (.item())
    # makes the CPU stop until the GPU catches up, which leaves the GPU idle for a moment,
    # so loss and grad norm are only read on the intervals where they are logged or shown
    log_now = state.global_step % plan.log_every_steps == 0
    show_now = state.global_step % plan.progress_every_steps == 0
    if not (log_now or show_now):
        return
    loss_value, grad_norm_value = loss.item(), grad_norm.item()

    if log_now:
        state.metrics.grad_norms.append(grad_norm_value)
        # The .item() calls above made the CPU wait for the GPU, so the clock reading is accurate
        if ctx.throughput is not None:
            speed = ctx.throughput.rate(state.tokens_seen, state.global_step)
            if ctx.use_wandb:
                wandb_log_metrics(speed, step=state.global_step, commit=False)
        if ctx.parameter_stats is not None:
            stats = ctx.parameter_stats.metrics(grad_norm_value)
            if ctx.use_wandb:
                wandb_log_metrics(stats, step=state.global_step, commit=False)

    if show_now and not batch_pbar.disable:
        batch_pbar.set_postfix({
            'Step': state.global_step,
            'Loss': f'{loss_value:.4f}',
            'GradNorm': f'{grad_norm_value:.4f}',
            'LR': f'{lr:.6f}',
            'Tokens': f'{state.tokens_seen:,}',
        })

    # On eval steps, run_evaluation logs these values with the eval results
    # Otherwise, log training status without eval results
    if ctx.use_wandb and log_now and not is_eval_step:
        wandb_log_metrics({
            'train/batch_loss': loss_value,
            'train/grad_norm': grad_norm_value,
            'train/learning_rate': lr,
            'train/tokens_seen': state.tokens_seen,
            'train/epoch': epoch,
        }, step=state.global_step)


def run_evaluation(ctx, train_loss, loss, grad_norm, lr, epoch, early_stopping, epoch_pbar) -> bool:
    """
    Run an evaluation, record its metrics, and update the best value and early stopping.

    Returns:
        Whether this evaluation is the best so far
    """
    state, plan = ctx.state, ctx.plan
    eval_start = time.time()

    # Val loss: full validation set (or val_batches), eval mode, token-weighted
    val_loss = evaluate_loss(
        ctx.eval_model, ctx.loaders.val, ctx.device, num_batches=plan.val_batches, **ctx.precision.eval_kwargs
    )
    eval_seconds = time.time() - eval_start
    if ctx.throughput is not None:
        ctx.throughput.exclude('eval', eval_seconds)

    train_perplexity = calculate_perplexity(train_loss)
    val_perplexity = calculate_perplexity(val_loss)

    state.metrics.train_losses.append(train_loss)
    state.metrics.val_losses.append(val_loss)
    state.metrics.train_perplexities.append(train_perplexity)
    state.metrics.val_perplexities.append(val_perplexity)
    state.metrics.tokens_seen.append(state.tokens_seen)
    is_best = update_best(ctx)  # before logging, so the best value reported includes this evaluation

    if not plan.wait_for_decay or state.global_step >= plan.decay_start_step:
        early_stopping.update(val_loss)

    print(f"Epoch {epoch}, Step {state.global_step}, Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}, "
          f"Train PPL {train_perplexity:.2f}, Val PPL {val_perplexity:.2f} "
          f"[ES: {early_stopping.counter}/{plan.patience}] (eval {eval_seconds:.1f}s)")

    epoch_pbar.set_postfix({
        'Train Loss': f'{train_loss:.4f}',
        'Val Loss': f'{val_loss:.4f}',
        'Train PPL': f'{train_perplexity:.2f}',
        'Val PPL': f'{val_perplexity:.2f}',
        **({'Best': f'{state.best_val_loss:.4f}'} if plan.save_best else {}),
        'Tokens': f'{state.tokens_seen:,}',
    })

    if ctx.use_wandb:
        wandb_log_metrics({
            'train/batch_loss': loss.item(),
            'train/grad_norm': grad_norm.item(),
            'train/learning_rate': lr,
            'train/loss': train_loss,
            'train/perplexity': train_perplexity,
            'val/loss': val_loss,
            'val/perplexity': val_perplexity,
            **({'val/best_metric': state.best_val_loss} if plan.save_best else {}),
            'train/tokens_seen': state.tokens_seen,
            'train/epoch': epoch,
            'perf/eval_seconds': eval_seconds,
        }, step=state.global_step, commit=False)
        wandb_log_system(ctx.device, step=state.global_step)

    return is_best


def update_best(ctx) -> bool:
    """Check whether the evaluation that just ran is the best so far, and record it if it is."""
    state, plan = ctx.state, ctx.plan
    if not (plan.save_best and len(state.metrics.val_losses) > 0):
        return False
    metric = state.metrics.val_losses[-1] if plan.best_metric == 'val_loss' else state.metrics.val_perplexities[-1]
    if metric < state.best_val_loss:
        state.best_val_loss = metric
        return True
    return False


def save_and_sample(ctx, epoch, is_best, rank_states: Optional[List[dict]] = None) -> None:
    """
    Save a checkpoint, then generate samples from the current model.

    Args:
        ctx: TrainingContext
        epoch: Current epoch
        is_best: Whether this is the best model so far
        rank_states: Every rank's state, gathered by the caller (default: this process only)
    """
    state = ctx.state
    state.epoch = epoch
    checkpoint_start = time.time()
    if ctx.train_step_losses is not None:
        state.metrics.train_step_losses = ctx.train_step_losses[:state.global_step].tolist()
    save_checkpoint(
        checkpoint_dir=ctx.checkpoint_dir,
        model=ctx.model,
        optimizer=ctx.optimizer,
        state=state,
        configs=ctx.cfg.checkpoint_configs,
        is_best=is_best,
        rank_states=rank_states if rank_states is not None else [capture_rank_state()],
        scaler=ctx.precision.scaler,
        steps_per_epoch=ctx.plan.steps_per_epoch,
    )
    cleanup_old_checkpoints(ctx.checkpoint_dir, ctx.plan.keep_last_n, ctx.plan.keep_every_steps)

    # Upload best checkpoint to wandb (replaces previous to save storage)
    if is_best and ctx.upload_checkpoints:
        upload_best_checkpoint(
            checkpoint_path=os.path.join(ctx.checkpoint_dir, "best_model.pt"),
            artifact_name=f"best-{ctx.run_name}",
            metadata={
                'val_loss': state.metrics.val_losses[-1] if state.metrics.val_losses else None,
                'val_perplexity': state.metrics.val_perplexities[-1] if state.metrics.val_perplexities else None,
                'epoch': epoch,
                'global_step': state.global_step,
                'tokens_seen': state.tokens_seen,
            },
        )
    checkpoint_seconds = time.time() - checkpoint_start

    sample_start = time.time()
    prompts = ctx.cfg.train['evaluation']['sample_prompts']
    settings = SampleSettings.from_config(ctx.cfg.train)
    samples = generate_samples(
        ctx.eval_model, ctx.tokenizer, prompts, ctx.device, ctx.precision,
        context_size=ctx.cfg.model['model']['context_length'],
        settings=settings,
    )
    sample_seconds = time.time() - sample_start
    if ctx.throughput is not None:
        ctx.throughput.exclude('checkpoint', checkpoint_seconds)
        ctx.throughput.exclude('sample', sample_seconds)

    if ctx.use_wandb:
        wandb_log_metrics({
            'perf/checkpoint_seconds': checkpoint_seconds,
            'perf/sample_seconds': sample_seconds,
        }, step=state.global_step, commit=False)
        wandb_log_samples(
            samples=samples,
            prompts=prompts,
            step=state.global_step,
            temperature=settings.temperature,
            top_p=settings.top_p,
            top_k=settings.top_k,
        )


def train(ctx: TrainingContext) -> None:
    """
    Run the training loop until the end of the schedule or early stopping.

    Args:
        ctx: TrainingContext. Training state is updated as training goes.
    """
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║                    STARTING TRAINING                     ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    model, optimizer, plan, state = ctx.model, ctx.optimizer, ctx.plan, ctx.state
    early_stopping = EarlyStopping(state, plan.patience, plan.min_delta)
    seed = ctx.cfg.train['training']['seed']

    saved_train_step_losses = state.metrics.train_step_losses  # empty if a new run
    # A resume with fewer epochs can have more saved steps than the new plan
    ctx.train_step_losses = torch.zeros(max(plan.total_steps, len(saved_train_step_losses)), device=ctx.device)
    ctx.train_step_losses[:len(saved_train_step_losses)] = torch.tensor(saved_train_step_losses)

    num_params = sum(p.numel() for p in ctx.eval_model.parameters())
    ctx.throughput = Throughput(num_params, state.tokens_seen, state.global_step)
    if ctx.use_wandb and ctx.cfg.train['logging'].get('log_parameter_stats', False):
        ctx.parameter_stats = ParameterStats(ctx.eval_model, plan.grad_clip, plan.log_every_steps, ctx.device)

    epoch_pbar = tqdm(range(ctx.start_epoch, plan.num_epochs), desc="Training", position=0, leave=True)

    for epoch in epoch_pbar:
        epoch_pbar.set_description(f"Epoch {epoch+1}/{plan.num_epochs}")
        model.train()
        # Each epoch's shuffle order depends only on the seed and the epoch, so a resumed run
        # sees the same order and skips exactly the batches that were already trained
        ctx.loaders.shuffle_generator.manual_seed(seed + epoch)
        batch_pbar = tqdm(ctx.loaders.train, desc=f"Epoch {epoch+1} Batches", position=1, leave=False)

        for i, batch in enumerate(batch_pbar):
            # Resuming mid-epoch: skip batches that were already trained
            if epoch == ctx.start_epoch and i < ctx.skip_batches:
                continue

            input_batch, target_batch = unpack_batch(batch)

            optimizer.zero_grad()
            state.global_step += 1

            lr = plan.set_lr(optimizer, state.global_step)
            state.metrics.learning_rates.append(lr)

            with ctx.precision.autocast():
                loss = calc_batch_loss(input_batch, target_batch, model, ctx.device)
            if ctx.parameter_stats is not None:
                ctx.parameter_stats.before_step(state.global_step)
            grad_norm = backward_and_step(loss, model, optimizer, plan.grad_clip, ctx.precision.scaler)
            if ctx.parameter_stats is not None:
                ctx.parameter_stats.after_step(grad_norm)

            state.tokens_seen += input_batch.numel()
            ctx.train_step_losses[state.global_step - 1] = loss.detach()

            is_eval_step = state.global_step % plan.eval_every_steps == 0
            log_step_metrics(ctx, loss, grad_norm, lr, epoch, batch_pbar, is_eval_step)

            is_best = False
            if is_eval_step:
                # Reported train loss is the average loss of the steps since the last eval (measured with dropout on)
                since_last_eval = max(0, state.global_step - plan.eval_every_steps)
                train_loss = ctx.train_step_losses[since_last_eval:state.global_step].mean().item()
                is_best = run_evaluation(ctx, train_loss, loss, grad_norm, lr, epoch, early_stopping, epoch_pbar)

            if state.global_step % plan.save_every_steps == 0 or is_best or plan.is_kept_step(state.global_step):
                save_and_sample(ctx, epoch, is_best)

            if early_stopping.stopped:
                break

        batch_pbar.close()

        if early_stopping.stopped:
            break

    epoch_pbar.close()
    state.metrics.train_step_losses = ctx.train_step_losses[:state.global_step].tolist()
