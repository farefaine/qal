# Full trainer

`train_model.py` trains any of the five Qal model sizes from the YAML configs in `config/`.

Install the project and prepare the data and tokenizer first. The steps are in
[README.md](README.md#prerequisites).

## Usage

```bash
# Quick check on a small slice of the data
python training/train_model.py --model tiny --debug

# Train with the default config
python training/train_model.py --model small

# Override config values
python training/train_model.py --model small --epochs 30 --batch-size 32 --lr 3e-4
```

It runs on CUDA, Apple MPS or CPU, with mixed precision on CUDA only. The `default` and `full` configs
log to Weights & Biases, so run `wandb login` first or pass `--no-wandb`.

| Option | Meaning |
|---|---|
| `--model`, `-m` | `tiny`, `small` (default), `base`, `large` or `xlarge` |
| `--training`, `-t` | Training config: `default`, `full` or `debug` |
| `--tokenizer`, `-k` | Tokenizer config: `small` (8K, default), `medium` (16K) or `large` (32K) |
| `--epochs`, `--batch-size`, `--lr`, `--seed` | Override the config value |
| `--resume`, `-r` | Continue an interrupted run from its checkpoint folder |
| `--from-checkpoint` | Start a new run from a checkpoint file |
| `--decay-start-epoch` | Start the learning rate decay at this epoch |
| `--no-wandb`, `--no-compile` | Turn off wandb or `torch.compile` |
| `--debug` | Use a small slice of the data, with wandb off |

Run `python training/train_model.py --help` for the rest.

## Reproducing the released models

Use the `full` config with a batch size of 192, 30 epochs and the learning rate for the model size:

| Model | `--lr` |
|---|---|
| `tiny` | `4e-3` |
| `small` | `3e-3` |
| `base` | `2.5e-3` |
| `large` | `1.7e-3` |
| `xlarge` | `1.5e-3` |

```bash
python training/train_model.py --training full --model tiny --batch-size 192 --epochs 30 --lr 4e-3
```

The released `xlarge` was then [continued from epoch 20](#continuing-from-a-checkpoint) and trained to
120 epochs.

## Resuming an interrupted run

Run the same command again and add `--resume` with the run's checkpoint folder:

```bash
python training/train_model.py --training full --model tiny --batch-size 192 --lr 4e-3 \
    --resume artifacts/checkpoints/<run_name>
```

Training continues from the latest checkpoint. The run length is read from the checkpoint, and the
trainer stops with a message if the other settings don't match the original run.

## Continuing from a checkpoint

`--from-checkpoint` starts a new run from a saved checkpoint and leaves the original run untouched. Use
it to train for longer, or to start the learning rate decay earlier:

```bash
# Continue from epoch 20 and train to 120 epochs
python training/train_model.py --training full --model xlarge --batch-size 192 --lr 1.5e-3 --epochs 120 \
    --from-checkpoint artifacts/checkpoints/<run_name>/checkpoint_step_64280.pt

# Start the decay at epoch 40
python training/train_model.py --training full --model xlarge --batch-size 192 --lr 1.5e-3 \
    --decay-start-epoch 40 --from-checkpoint artifacts/checkpoints/<run_name>/checkpoint_step_128560.pt
```

Pick a checkpoint from before the decay started, so the learning rate doesn't jump. The `full` config
keeps one every 10 epochs for this.

## How training works

- **Learning rate:** it warms up, holds at its peak, then decays over the last part of the run (the
  last 20% in the `full` config).
- **Evaluation:** the validation loss is measured every quarter epoch on the full validation set. The
  test set is only used once, at the end.
- **Early stopping:** training stops after 3 epochs without improvement. In the `full` config, this
  only applies once the learning rate decays.
- **Data:** the `full` config tokenizes the training data once and reuses it from
  `datasets/tokenized/` in later runs.

These settings are in `config/training/`, with a comment on each.

## Outputs

| Path | Contents |
|---|---|
| `artifacts/checkpoints/<run_name>/` | The best checkpoint and the most recent ones |
| `artifacts/experiments/<run_name>/` | The final model, metrics and configs |

Run names are built from the settings. For example, `L4H8C128D512_B48_T8k_CL128_LR3e-4_1104_113000` has
4 layers, 8 heads, a context of 128, an embedding size of 512 and a batch size of 48.

## Code structure

```
training/
├── train_model.py            # Runs the steps below in order
└── core/
    ├── cli_args.py           # Command-line options
    ├── run_setup.py          # Configs, seed, run name, device
    ├── model_setup.py        # Tokenizer and model
    ├── dataloaders.py        # Train, validation and test loaders
    ├── optimizer.py          # AdamW and weight decay
    ├── compute_precision.py  # Mixed precision
    ├── training_plan.py      # Run length and evaluation spacing
    ├── lr_schedule.py        # Learning rate schedule
    ├── training_loop.py      # The training loop
    ├── parameter_stats.py    # Gradient and weight sizes
    ├── evaluation.py         # Loss and perplexity
    ├── generation.py         # Sample text
    ├── checkpoint.py         # Saving, loading and resuming
    ├── final_results.py      # Final evaluation and outputs
    └── loggers/
        └── wandb_logger.py   # Weights & Biases logging
```
