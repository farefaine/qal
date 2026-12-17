"""
What happens after the training loop: the final evaluation and the saved outputs of a run.
"""

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, Optional

import torch
import yaml

from .checkpoint import capture_rank_state, final_results_path, save_checkpoint, unwrap_model
from .evaluation import calculate_perplexity, evaluate_loss
from .loggers.wandb_logger import finish_run as finish_wandb
from .loggers.wandb_logger import log_metrics as wandb_log_metrics
from .loggers.wandb_logger import upload_best_checkpoint


@dataclass
class FinalLosses:
    """Final numbers of a run. The test values are None without a test split."""
    train_loss: float
    val_loss: float
    test_loss: Optional[float]
    train_perplexity: float
    val_perplexity: float
    test_perplexity: Optional[float]


def evaluate_final(model, val_loader, test_loader, state, precision, device) -> FinalLosses:
    """
    Calculate the run's final training, validation and test losses, and their perplexities.

    - Training loss: the last value in metrics.train_losses, recorded at the last evaluation
      (the average batch loss of the steps between the last two evaluations).
    - Validation loss: the model is evaluated on the full validation set.
    - Test loss: the model is evaluated on the held-out test set, if there is one. The test set
      is never used during training, so this is the number to report.

    Args:
        model: Model to evaluate
        val_loader: Validation DataLoader
        test_loader: Test DataLoader, or None
        state: TrainingState
        precision: ComputePrecision
        device: Device to run on

    Returns:
        FinalLosses
    """
    train_loss = state.metrics.train_losses[-1] if state.metrics.train_losses else float('nan')
    val_loss = evaluate_loss(model, val_loader, device, **precision.eval_kwargs)
    test_loss = evaluate_loss(model, test_loader, device, **precision.eval_kwargs) if test_loader else None
    return FinalLosses(
        train_loss=train_loss,
        val_loss=val_loss,
        test_loss=test_loss,
        train_perplexity=calculate_perplexity(train_loss),
        val_perplexity=calculate_perplexity(val_loss),
        test_perplexity=calculate_perplexity(test_loss) if test_loss is not None else None,
    )


def run_performance(throughput, device) -> Dict[str, Any]:
    """Training speed, time per task and peak GPU memory of this session, for the final outputs."""
    performance = throughput.summary() if throughput is not None else {}
    if device.type == 'cuda':
        performance['peak_gpu_memory_gb'] = torch.cuda.max_memory_allocated() / 1e9
    return performance


def log_final_metrics(
    final: FinalLosses, training_minutes: float, tokens_seen: int, step: int,
    performance: Optional[Dict[str, Any]] = None,
) -> None:
    """Log the final numbers to wandb."""
    test_metrics = {}
    if final.test_loss is not None:
        test_metrics = {'final/test_loss': final.test_loss, 'final/test_perplexity': final.test_perplexity}
    wandb_log_metrics({
        'final/train_loss': final.train_loss,
        'final/train_perplexity': final.train_perplexity,
        'final/val_loss': final.val_loss,
        'final/val_perplexity': final.val_perplexity,
        **test_metrics,
        'final/training_minutes': training_minutes,
        'final/total_tokens_seen': tokens_seen,
        **{f'final/{name}': value for name, value in (performance or {}).items()},
    }, step=step)


def save_final_checkpoint(
    checkpoint_dir: str, model, optimizer, state, cfg, steps_per_epoch: int, rank_states, scaler=None,
) -> None:
    """Save the last checkpoint of a run."""
    state.epoch = max(state.global_step - 1, 0) // steps_per_epoch  # epoch of the last step
    save_checkpoint(
        checkpoint_dir=checkpoint_dir,
        model=model,
        optimizer=optimizer,
        state=state,
        configs=cfg.checkpoint_configs,
        is_best=False,
        rank_states=rank_states,
        scaler=scaler,
        steps_per_epoch=steps_per_epoch,
    )


def save_experiment_outputs(
    run_name: str,
    model,
    state,
    cfg,
    final: FinalLosses,
    training_minutes: float,
    optimizer=None,
    extra_metrics: Optional[Dict[str, Any]] = None,
    performance: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Save the final weights, metrics and configs to artifacts/experiments/<run_name>.

    final_results.json is written last, so its presence means the outputs are complete.

    Args:
        run_name: Name of this run
        model: Trained model
        state: TrainingState
        cfg: RunConfig
        final: FinalLosses
        training_minutes: Length of the run
        optimizer: Also save the optimizer state, if given
        extra_metrics: More values to store in metrics.pth
        performance: Training speed, time per task and peak memory, stored in both files

    Returns:
        The output directory
    """
    artifact_dir = f"artifacts/experiments/{run_name}"
    os.makedirs(artifact_dir, exist_ok=True)

    torch.save(unwrap_model(model).state_dict(), os.path.join(artifact_dir, "model.pth"))
    if optimizer is not None:
        torch.save(optimizer.state_dict(), os.path.join(artifact_dir, "optimizer.pth"))

    torch.save({
        'metrics': asdict(state.metrics),
        'training_minutes': training_minutes,
        'final_step': state.global_step,
        'performance': performance or {},
        **(extra_metrics or {}),
        'model_config': cfg.model,
        'train_config': cfg.train,
        'tokenizer_config': cfg.tokenizer,
    }, os.path.join(artifact_dir, "metrics.pth"))

    # Save configurations as separate YAML files for easy inspection
    config_dir = os.path.join(artifact_dir, "configs")
    os.makedirs(config_dir, exist_ok=True)
    configs = {"model_config": cfg.model, "train_config": cfg.train, "tokenizer_config": cfg.tokenizer}
    for name, config in configs.items():
        with open(os.path.join(config_dir, f"{name}.yaml"), 'w') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    results_path = final_results_path(run_name)
    with open(f"{results_path}.tmp", 'w') as f:
        json.dump({
            **asdict(final),
            'training_minutes': training_minutes,
            'final_step': state.global_step,
            'performance': performance or {},
        }, f, indent=2)
    os.replace(f"{results_path}.tmp", results_path)

    return artifact_dir


def upload_final_checkpoint(
    checkpoint_dir: str,
    run_name: str,
    state,
    final: FinalLosses,
    training_minutes: float,
    tokens_seen: int,
    extra_metadata: Dict[str, Any],
) -> None:
    """Upload the last checkpoint to wandb, replacing this run's previous version to save storage."""
    upload_best_checkpoint(
        checkpoint_path=os.path.join(checkpoint_dir, f"checkpoint_step_{state.global_step}.pt"),
        artifact_name=f"final-{run_name}",
        aliases=["latest"],
        metadata={
            'final_train_loss': final.train_loss,
            'final_val_loss': final.val_loss,
            'final_train_perplexity': final.train_perplexity,
            'final_val_perplexity': final.val_perplexity,
            'final_test_loss': final.test_loss,
            'final_test_perplexity': final.test_perplexity,
            'training_minutes': training_minutes,
            'total_steps': state.global_step,
            'tokens_seen': tokens_seen,
            **extra_metadata,
        },
    )


def finish_training(ctx, start_time: datetime) -> None:
    """
    Finish a single-process run: final evaluation, wandb summary, checkpoint and saved outputs.

    Args:
        ctx: TrainingContext of the finished run
        start_time: When the run started
    """
    training_minutes = (datetime.now() - start_time).total_seconds() / 60
    print(f"Training completed in {training_minutes:.2f} minutes")

    performance = run_performance(ctx.throughput, ctx.device)
    if performance:
        print("PERFORMANCE (this session):")
        for name, value in performance.items():
            print(f"-  {name}: {value:,.2f}")

    print("RUNNING FINAL EVALUATION...")
    final = evaluate_final(ctx.model, ctx.loaders.val, ctx.loaders.test, ctx.state, ctx.precision, ctx.device)

    print("FINAL RESULTS:")
    print(f"-  Train Loss: {final.train_loss:.4f} (Perplexity: {final.train_perplexity:.2f})")
    print(f"-  Val Loss: {final.val_loss:.4f} (Perplexity: {final.val_perplexity:.2f})")
    if final.test_loss is not None:
        print(f"-  Test Loss: {final.test_loss:.4f} (Perplexity: {final.test_perplexity:.2f})")
    else:
        print("-  Test: skipped (no data.test_file)")

    if ctx.use_wandb:
        log_final_metrics(final, training_minutes, ctx.state.tokens_seen, ctx.state.global_step, performance)

    print("SAVING FINAL CHECKPOINT...")
    save_final_checkpoint(
        ctx.checkpoint_dir, ctx.model, ctx.optimizer, ctx.state, ctx.cfg, ctx.plan.steps_per_epoch,
        rank_states=[capture_rank_state()], scaler=ctx.precision.scaler,
    )

    print("SAVING FINAL MODEL, OPTIMIZER AND METRICS...")
    artifact_dir = save_experiment_outputs(
        ctx.run_name, ctx.model, ctx.state, ctx.cfg, final, training_minutes, optimizer=ctx.optimizer,
        performance=performance,
    )
    print(f"Model, metrics, and configs saved to directory: {artifact_dir}")

    if ctx.use_wandb:
        if ctx.upload_checkpoints:
            print("UPLOADING FINAL CHECKPOINT TO WANDB...")
            upload_final_checkpoint(
                ctx.checkpoint_dir, ctx.run_name, ctx.state, final, training_minutes, ctx.state.tokens_seen,
                extra_metadata={'epochs': ctx.plan.num_epochs},
            )
        print("FINISHING WANDB RUN...")
        finish_wandb()

    print("TRAINING COMPLETED SUCCESSFULLY! 🎉")
