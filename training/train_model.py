"""
Single-GPU training script for Qal, the Tigrinya GPT model.

Usage:
    # Defaults: small model, default training config, small (8K) tokenizer
    python training/train_model.py

    # Choose configs (the files in config/model, config/training and config/tokenizer)
    python training/train_model.py --model tiny --training full --tokenizer small

    # Debug run: small data slice, wandb off, debug training config
    python training/train_model.py --debug

    # Resume an interrupted run
    python training/train_model.py --resume artifacts/checkpoints/<run_name>

    # New run continuing from a checkpoint file: train longer, or decay from a chosen epoch
    python training/train_model.py --epochs 120 --from-checkpoint artifacts/checkpoints/<run_name>/checkpoint_step_<N>.pt
    python training/train_model.py --decay-start-epoch 40 --from-checkpoint <checkpoint file>

    # Override config values
    python training/train_model.py --epochs 30 --batch-size 32 --lr 3e-4

Runs on CUDA, Apple MPS or CPU (--device picks one). Mixed precision (FP16/BF16) and TF32
are used only on CUDA. See training/README.full-training.md for all options.
"""

from datetime import datetime

from training.core.checkpoint import run_already_complete, start_or_resume_run
from training.core.cli_args import parse_args
from training.core.dataloaders import build_loaders
from training.core.final_results import finish_training
from training.core.loggers.wandb_logger import setup_wandb
from training.core.compute_precision import ComputePrecision, enable_tf32
from training.core.model_setup import setup_model
from training.core.optimizer import build_optimizer
from training.core.run_setup import (
    clear_device_cache,
    create_run_name,
    load_run_config,
    select_device,
    set_seed,
    stage,
)
from training.core.training_loop import TrainingContext, train
from training.core.training_plan import TrainingPlan


def print_run_header(args, start_time: datetime) -> None:
    """Print when the run started and which configs it uses."""
    print(f"TRAINING STARTING AT: {start_time}")
    print(f"\n{'='*60}")
    print(f"  MODEL: {args.model} | TRAINING: {args.training} | TOKENIZER: {args.tokenizer}")
    if args.resume:
        print(f"  RESUME: {args.resume}")
    if args.from_checkpoint:
        print(f"  FROM CHECKPOINT: {args.from_checkpoint}")
    if args.debug:
        print("  DEBUG MODE: Small data slice, WANDB DISABLED")
    print(f"{'='*60}\n")


def main():
    args = parse_args()
    start_time = datetime.now()
    print_run_header(args, start_time)

    with stage("STAGE 1: CONFIGURATION"):
        cfg = load_run_config(args)
        run_name = create_run_name(cfg)
        print(f"│  Run: {run_name}")

        seed = cfg.train['training']['seed']
        set_seed(seed)
        print(f"│  Seed: {seed}")

    with stage("STAGE 2: MODEL & TOKENIZER"):
        tokenizer, model = setup_model(cfg, compile_enabled=not args.no_compile)

    with stage("STAGE 3: DATA LOADING"):
        loaders = build_loaders(cfg, tokenizer, debug=args.debug)

    with stage("STAGE 4: TRAINING SETUP"):
        device = select_device(args.device)
        print(f"│  Device: {device}")
        # TF32 speeds up FP32 matmuls on Ampere+ GPUs (A100, etc.)
        if device.type == 'cuda':
            print(f"│  TF32: {'enabled' if enable_tf32() else 'not available (needs Ampere or newer)'}")
        model.to(device)
        clear_device_cache(device)

        num_params = sum(p.numel() for p in model.parameters())
        plan = TrainingPlan.from_config(cfg.train, steps_per_epoch=len(loaders.train), num_params=num_params)
        plan.print_schedule()
        optimizer = build_optimizer(model, cfg.train, fused=(device.type == 'cuda'))
        precision = ComputePrecision(cfg.train, device)
        print(f"│  Precision: {precision.name}")
        plan.print_eval_and_save_intervals()

    with stage("STAGE 5: START OR RESUME RUN"):
        point, run_name, checkpoint_dir = start_or_resume_run(
            args, run_name, cfg, model, optimizer, device, plan, precision.scaler
        )
        # Only matters when resuming a run with no training steps left
        if run_already_complete(point, plan, run_name):
            return
        print(f"│  Save to: {checkpoint_dir}")

    with stage("STAGE 6: LOGGING"):
        data_cfg = cfg.train['data']
        use_wandb, upload_checkpoints = setup_wandb(
            cfg, run_name, tokenizer, plan, point.state, checkpoint_dir,
            notes_prefix="Single GPU training",
            batch_description=str(data_cfg['batch_size']),
            tags=['transformer', 'qal', f'model-{args.model}'],
        )

    ctx = TrainingContext(
        model=model,
        optimizer=optimizer,
        tokenizer=tokenizer,
        loaders=loaders,
        plan=plan,
        precision=precision,
        cfg=cfg,
        device=device,
        run_name=run_name,
        checkpoint_dir=checkpoint_dir,
        state=point.state,
        use_wandb=use_wandb,
        upload_checkpoints=upload_checkpoints,
        start_epoch=point.start_epoch,
        skip_batches=point.skip_batches,
    )
    train(ctx)
    finish_training(ctx, start_time)


if __name__ == '__main__':
    main()
