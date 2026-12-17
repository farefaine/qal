"""
Command line arguments for the training script.
"""


def parse_args():
    """Parse command line arguments for training."""
    import argparse
    import textwrap
    
    parser = argparse.ArgumentParser(
        description="Train a GPT model on Tigrinya text.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
                Examples:
                # Basic training with defaults
                python training/train_model.py

                # Specify model and training configs
                python training/train_model.py --model small --training debug

                # Resume from checkpoint
                python training/train_model.py --resume artifacts/checkpoints/run_name

                # New run continuing from a kept checkpoint, trained to 120 epochs
                python training/train_model.py --training full --model xlarge --batch-size 192 --lr 1.5e-3 --epochs 120 \\
                    --from-checkpoint artifacts/checkpoints/run_name/checkpoint_step_64280.pt

                # New run that decays from epoch 40's checkpoint (to epoch 50, set from hold_ratio)
                python training/train_model.py --training full --model xlarge --batch-size 192 --lr 1.5e-3 \\
                    --decay-start-epoch 40 --from-checkpoint artifacts/checkpoints/run_name/checkpoint_step_128560.pt

                # Override epochs
                python training/train_model.py --model base --epochs 100
            """),
    )
    
    # Config selection
    parser.add_argument(
        '--model', '-m',
        type=str,
        choices=['tiny', 'small', 'base', 'large', 'xlarge'],
        default='small',
        help='Model size config name, e.g., "tiny", "small", "base", "large", "xlarge" (default: small)'
    )
    parser.add_argument(
        '--training', '-t',
        type=str,
        choices=['debug', 'default', 'full'],
        default=None,
        help='Training config name, e.g., "debug", "default", "full" (default: debug with --debug, else default)'
    )
    parser.add_argument(
        '--tokenizer', '-k',
        type=str,
        choices=['small', 'medium', 'large'],
        default='small',
        help='Tokenizer config name, e.g., "small", "medium", "large" (default: small)'
    )
    
    # Resumption
    parser.add_argument(
        '--resume', '-r',
        type=str,
        default=None,
        metavar='PATH',
        help='Path to checkpoint directory to resume training from'
    )
    parser.add_argument(
        '--resume-wandb',
        type=str,
        default=None,
        metavar='RUN_NAME',
        help='Download this run\'s checkpoint from wandb and resume from it'
    )
    parser.add_argument(
        '--from-checkpoint',
        type=str,
        default=None,
        metavar='FILE',
        help='Start a new run that continues from this checkpoint file (e.g. a kept checkpoint, '
             'to train longer or decay from there). Same settings as resuming, but its own name and wandb run'
    )
    parser.add_argument(
        '--decay-start-epoch',
        type=float,
        default=None,
        help='Start the LR decay at this epoch instead of after hold_ratio of the run. Without --epochs, '
             'the run length is set so the decay takes the same share of the run as hold_ratio gives. '
             'A resume keeps its own decay start; use --from-checkpoint to change it'
    )

    # Common overrides
    parser.add_argument(
        '--epochs', '-e',
        type=int,
        default=None,
        help='Override num_epochs from config (with --resume: from the checkpoint)'
    )
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=None,
        help='Override batch_size from config'
    )
    parser.add_argument(
        '--lr', 
        type=float,
        default=None,
        help='Override peak learning rate from config'
    )
    parser.add_argument(
        '--warmup-tokens',
        type=int,
        default=None,
        help='Override warmup length, in training tokens (converted to steps for the batch size)'
    )
    parser.add_argument(
        '--beta2',
        type=float,
        default=None,
        help='Override AdamW beta2 from config'
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=None,
        help='Override AdamW weight decay from config'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Override random seed from config'
    )
    
    # Flags
    parser.add_argument(
        '--no-wandb',
        action='store_true',
        help='Disable wandb logging even if enabled in config'
    )
    parser.add_argument(
        '--no-compile',
        action='store_true',
        help='Disable torch.compile (useful for debugging)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode (small data slice, no wandb, debug training config unless --training is given)'
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['auto', 'cuda', 'mps', 'cpu'],
        default='auto',
        help='Device to train on (default: auto picks cuda, then mps, then cpu)'
    )
    
    args = parser.parse_args()
    if args.resume and args.resume_wandb:
        parser.error('--resume and --resume-wandb cannot be used together')
    if args.from_checkpoint and (args.resume or args.resume_wandb):
        parser.error('--from-checkpoint starts a new run, so it cannot be used with --resume or --resume-wandb')
    # --debug runs use the debug training config (short warmup) unless one is named
    if args.training is None:
        args.training = 'debug' if args.debug else 'default'
    return args
