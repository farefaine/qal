# Training

Training scripts and utilities for the Tigrinya GPT language model.

## Structure

```
training/
├── train_simple.py         # Minimal training loop (the starting point for the series)
├── train_model.py          # Full trainer: a short main() over the modules below
└── core/
    ├── cli_args.py         # Command line arguments
    ├── run_setup.py        # Configs, overrides, validation, seed, run name, device
    ├── model_setup.py      # Tokenizer, model, torch.compile
    ├── dataloaders.py      # Train, validation and test dataloaders
    ├── optimizer.py        # AdamW and its weight decay groups
    ├── compute_precision.py  # FP16, BF16 or FP32 (autocast, gradient scaler), TF32
    ├── training_plan.py    # Run length, LR schedule settings, eval/save spacing, patience
    ├── lr_schedule.py      # Warmup, hold at peak, cosine decay
    ├── training_loop.py    # The training loop and its evaluation, reporting and saving steps
    ├── parameter_stats.py  # Gradient, weight and update sizes per parameter group
    ├── evaluation.py       # Token-weighted loss, evaluate_loss, perplexity
    ├── generation.py       # Text sampling (temperature, top-k, top-p, repetition penalty)
    ├── checkpoint.py       # Save, load and resume; TrainingState, unwrap_model
    ├── final_results.py    # Final evaluation and saved outputs
    └── loggers/
        └── wandb_logger.py  # Weights & Biases logging
```

The dataset and DataLoader code lives in the `data` package (`data/dataset.py`, `data/dataloader.py`).
`training/core/dataloaders.py` builds them from the training config.

## Prerequisites

Run everything from the project root, with the project installed (`uv sync` or `pip install -e .`).

1. Download the raw data from [farefaine/tigrinya-pretraining](https://huggingface.co/datasets/farefaine/tigrinya-pretraining).

   ```bash
   hf download farefaine/tigrinya-pretraining --repo-type=dataset --local-dir datasets/raw/
   ```

2. Build the train, validation and test splits in `datasets/training/`.

   ```bash
   python -m data.build_dataset
   ```

3. Train the tokenizer, which writes `artifacts/tokenizers/tigrinya_tokenizer_8k.json`. See `tokenization/README.md`.

## Usage

```bash
# Defaults: small model, default training config, 8K tokenizer
python training/train_model.py

# Choose configs
python training/train_model.py --model tiny --training full --tokenizer small

# Quick check on a 50K-character slice, wandb off, debug training config
python training/train_model.py --model tiny --debug

# Override hyperparameters
python training/train_model.py --epochs 30 --batch-size 32 --lr 3e-4
```

It runs on CUDA, Apple MPS or CPU. Mixed precision and fused AdamW are used only on CUDA.

The `default` and `full` configs log to Weights & Biases. Run `wandb login` first, or pass `--no-wandb`.

### Reproducing the released models

`full.yaml` holds the settings the five released models share, except the batch size, run length and
peak learning rate, which were set on the command line:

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

The released `xlarge` continues its 30-epoch run from epoch 20 and trains to 120 epochs. See
[Continuing from a checkpoint as a new run](#continuing-from-a-checkpoint-as-a-new-run).

### Command-line options

| Option | Meaning |
|---|---|
| `--model`, `-m` | Model config: `tiny`, `small`, `base`, `large`, `xlarge` |
| `--training`, `-t` | Training config: `debug`, `default`, `full` (default: `default`, or `debug` with `--debug`) |
| `--tokenizer`, `-k` | Tokenizer config: `small` (8K), `medium` (16K), `large` (32K) |
| `--resume`, `-r` | Checkpoint directory to resume from |
| `--resume-wandb RUN_NAME` | Download that run's checkpoint from wandb and resume from it |
| `--from-checkpoint FILE` | Start a new run that continues from this checkpoint file (see below) |
| `--decay-start-epoch N` | Start the LR decay at epoch N instead of after `hold_ratio` of the run. Without `--epochs`, the run length is set from `hold_ratio` |
| `--epochs`, `--batch-size`, `--lr`, `--seed` | Override the config value |
| `--warmup-tokens`, `--beta2`, `--weight-decay` | Override warmup length (in tokens), AdamW beta2 and weight decay, for sweeps |
| `--no-wandb`, `--no-compile` | Turn off wandb or `torch.compile` |
| `--debug` | Run on a 50K-character slice with wandb off, using the `debug` training config unless `--training` is given |

The trainer stops with a clear error if the tokenizer is larger than the model's `vocab_size`,
or if `data.max_length` is longer than the model's `context_length`.

## Data

By default the trainer reads the text splits and tokenizes them at startup.

With `data.use_mmap: true` (on in `full.yaml`), the training split is tokenized once and cached on
disk under `data.tokenized_dir`, for example `datasets/tokenized/train_tigrinya_tokenizer_8k_L128_S128`.
Later runs reuse the cache. The trainer opens it memory-mapped, so the tokens are read from disk as
needed instead of being held in RAM.

The cache records the settings it was built with (text file and size, tokenizer, `max_length`,
`stride`). If they no longer match, the trainer stops and asks you to delete the folder, so a run
never trains on stale data.

Debug runs always use the text path, since they slice the raw text.

## Evaluation

- Validation loss is computed on the full validation set at every eval, in order and in eval mode
  (dropout off). Each batch counts in proportion to its number of tokens. Set
  `evaluation.val_batches` to cap the number of batches.
- Training loss is the token-weighted running average of the training steps since the last eval.
  It is measured with dropout on, so it is not directly comparable to the validation loss.
- The final evaluation reports the full validation set and the held-out test set (`data.test_file`).
  The test set is never used for decisions, so its number is the one to report.
- Evals run every `evaluation.eval_every_epochs` (default 0.25 of an epoch), so their spacing does
  not depend on how many epochs the run has. `eval_every_steps` overrides it with a fixed step count.

## Checkpoints and Resuming

Checkpoints are written to `artifacts/checkpoints/<run_name>/`.

- `checkpoint_step_<N>.pt` is saved every `checkpointing.save_every_epochs` (default 1). The last
  `keep_last_n` are kept. With `keep_every_epochs` set, the checkpoints every that many epochs are
  also saved and never deleted, so a learning rate decay can be started from one of them later.
- `best_model.pt` is saved whenever the validation loss improves.
- Each checkpoint holds the model weights, optimizer and gradient scaler state, step count, metrics,
  early stopping progress and the state of the random generators.
  Weights are saved without `torch.compile` prefixes, so they load directly into a plain `GPT`.
- Checkpoints are written to a temporary file and renamed when complete, so a crash during a save
  never leaves a broken checkpoint.

Resuming picks the periodic checkpoint with the highest step and continues from it, mid-epoch if
needed. Each epoch's shuffle order depends only on the seed and the epoch, so the batches that were
already trained are the ones skipped. The random sequence also continues from where it was saved, so on
CPU a resumed run ends with the same weights and metrics as one that was never interrupted. Apple's
MPS backend gives different results between identical runs, so this cannot hold there. A resumed run
keeps its original run name, so its outputs stay in the same folders, and it continues the same wandb
run. Metrics logged after the checkpoint and before the crash stay in the wandb chart, and wandb
ignores steps below the highest it has seen.

```bash
python training/train_model.py --resume artifacts/checkpoints/<run_name>
```

A resume refuses to start if the model, tokenizer, data, batch size, seed, learning rate, optimizer
or precision differ from the checkpoint, because the saved step would no longer mean
the same thing. The run length comes from the checkpoint, so `--epochs` is only needed to change it.
That prints a warning, since the LR schedule is recomputed for the new length, and the resume is
refused if the new schedule would make the LR jump. Changing where the decay starts takes a new run
(`--from-checkpoint`, below). Evaluation, logging and checkpointing settings
may change freely, except `checkpointing.metric`, because the saved best value is in that metric.

With `--resume-wandb` the checkpoint is downloaded after the run length is set, so pass the run's own
`--epochs` and `--decay-start-epoch` if they differ from the config. The resume is refused if they don't match.

If a run finished training but crashed before saving its final outputs, resuming it only runs the
final stage. Resuming a run that stopped early, or that is complete, does nothing.

### Continuing from a checkpoint as a new run

`--from-checkpoint FILE` loads one checkpoint file, usually a kept one, and continues training from
its step under a new run name, checkpoint folder and wandb run. The original run is left untouched.
Use it to train a finished run for longer, or to decay the learning rate from an earlier point of a
warmup-stable-decay run. The new run keeps the checkpoint's metric history.

The same settings must match as for a resume, and the new schedule must give the checkpoint's last
step the LR it trained with, so the LR does not jump. Two settings may change: `--epochs`, and
`--decay-start-epoch`, which starts the decay at a chosen epoch instead of after `hold_ratio`.

With `--decay-start-epoch` and no `--epochs`, the run length is calculated so the decay takes the
same share of the run as in a full run: `hold_ratio` 0.8 makes the decay the last 20% of the steps
after warmup. A run of T steps with W warmup steps decays from W + 0.8 (T - W), so a decay starting
at step S needs T = W + (S - W) / 0.8, rounded to whole epochs. From epoch 40 that is 50 epochs (10 of
decay), and from epoch 60 it is 75 (15 of decay). `--epochs` overrides it for a shorter or longer decay.

```bash
# Train to 120 epochs from epoch 20 (the decay starts after hold_ratio of the 120 epochs)
python training/train_model.py --training full --model xlarge --batch-size 192 --lr 1.5e-3 --epochs 120 \
    --from-checkpoint artifacts/checkpoints/<run_name>/checkpoint_step_<N>.pt

# Decay from the epoch-40 checkpoint (runs to epoch 50: 10 epochs of decay)
python training/train_model.py --training full --model xlarge --batch-size 192 --lr 1.5e-3 \
    --decay-start-epoch 40 --from-checkpoint artifacts/checkpoints/<run_name>/checkpoint_step_<N>.pt
```

To resume a run started this way after an interruption, use `--resume` on its own folder. Its
`--epochs` and `--decay-start-epoch` are read from the checkpoint.

Checkpoint files are not uploaded to wandb unless `logging.upload_checkpoints` is `true`. The free
wandb tier has 5 GB of storage, and a full checkpoint of the largest models is about 1.3 GB. Each run
keeps one best and one final version. Old versions are deleted only after wandb confirms the new
one, so training pauses during each upload. A failed upload prints a warning and training continues.

## Optimization

- AdamW uses `betas` and `eps` from the `optimizer` section of the training config.
- Weight decay applies to parameters with two or more dimensions (weight matrices and embedding
  tables), and not to biases or LayerNorm parameters. This is the nanoGPT rule.
- Gradients are clipped to `training.grad_clip`.
- Mixed precision (`training.mixed_precision`, with `mixed_precision_dtype` set to `bfloat16` or
  `float16`) is used on CUDA only. FP16 uses a gradient scaler.

### Learning rate schedule

1. Linear warmup from `initial_lr` to `peak_lr`. `training.warmup_tokens` sets its length in
   tokens and is converted to steps for the batch size, so a larger batch warms up over the same
   amount of data. `auto` (the full config) uses one token per model parameter, capped at 20% of
   the run's tokens (Porian et al., 2024). Without `warmup_tokens`, `training.warmup_steps` is a
   fixed step count.
2. Hold at `peak_lr` for `scheduler.hold_ratio` of the remaining steps.
3. Cosine decay to `scheduler.min_lr_ratio × peak_lr` (default 1%).

The full config holds for 80% and decays over the last 20%. This is a warmup-stable-decay schedule,
which matches a tuned cosine schedule at equal compute, and lets a decay start from any checkpoint
kept during the hold.

The startup output shows the warmup as a share of the run and the step where the decay starts. If
the warmup is longer than the whole run, the learning rate never leaves warmup, so check that line
for short runs.

## Early Stopping

Training stops when the validation loss has not improved by `early_stopping.min_delta` for
`early_stopping.patience_epochs` epochs (converted to a number of evals). With
`early_stopping.wait_for_decay`, evals only count once the learning rate starts to decay. At peak
learning rate the validation loss is noisy and falls sharply once the decay starts, so stopping
during the hold would end a run before most of its improvement.

## Configuration

Training is configured with YAML files in `config/`.

- `config/model/{tiny,small,base,large,xlarge}.yaml` sets the architecture.
- `config/training/{debug,default,full}.yaml` sets data, optimization, evaluation, checkpointing and logging.
- `config/tokenizer/{small,medium,large}.yaml` sets the tokenizer.

See `config/README.md` for the model sizes.

## Logging

With `logging.use_wandb: true`, the trainer logs loss, perplexity, learning rate, gradient norm,
tokens seen, system stats and generated samples to wandb. Loss and gradient norm are read from the
GPU every `logging.progress_every_steps` steps for the progress bar and every `log_every_steps` for
the logs, since reading them forces the CPU to wait for the GPU.

Samples are generated from `evaluation.sample_prompts` with the `evaluation.sampling` settings
whenever a checkpoint is saved. Sampling uses its own random state, so it has no effect on training.

## Run Names

Run names are generated from the configuration:

```
L{layers}H{heads}C{context}D{emb_dim}_B{batch}_T{vocab}k_CL{max_length}[_ST{stride}]_LR{lr}_{MMDD_HHMMSS}
```

For example, `L4H8C128D512_B48_T8k_CL128_LR3e-4_1104_113000` is the base model with a batch size of 48.
The stride is included only when it differs from `max_length`.

## Outputs

| Path | Contents |
|---|---|
| `artifacts/checkpoints/<run_name>/` | Periodic and best checkpoints, plus the configs |
| `artifacts/experiments/<run_name>/` | Final `model.pth`, metrics and configs |
| `datasets/tokenized/` | Cached tokenized training data |

## Troubleshooting

- If you run out of GPU memory, reduce `data.batch_size`. Gradient accumulation is not implemented yet.
- If training is slow, keep `torch.compile` on (the default) and enable `mixed_precision` on CUDA.
- If resuming fails, check that the model and training configs match the ones used for the checkpoint.
  They are saved in the checkpoint folder under `configs/`.

## See Also

- `config/README.md` for the configuration files and model sizes
- `data/README.md` for the data pipeline
- `model/README.md` for the model architecture
- `tokenization/README.md` for tokenizer training
