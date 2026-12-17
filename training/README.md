# Training

There are two ways to train the Tigrinya GPT model:

| Script | Use it to | Guide |
|---|---|---|
| `train_model.py` | Train any of the five model sizes, with validation, a learning rate schedule, mixed precision, checkpoints and resuming | [README.full-training.md](README.full-training.md) |
| `train_simple.py` | Read and run the core training loop in one short file | [Below](#the-simple-training-loop) |

```bash
# Full trainer: quick check on a small slice of the data
python training/train_model.py --model tiny --debug

# Simple loop: 1% of the corpus, 2 epochs
python training/train_simple.py --fraction 0.01 --epochs 2
```

Both need the data and tokenizer from the steps below.

## Prerequisites

Run everything from the project root, with the project installed (`uv sync` or `pip install -e .`).

1. **Download the raw data** (from [farefaine/tigrinya-pretraining](https://huggingface.co/datasets/farefaine/tigrinya-pretraining)):

   ```bash
   hf download farefaine/tigrinya-pretraining --repo-type=dataset --local-dir datasets/raw/
   ```

2. **Build the train/validation/test splits** (writes `datasets/training/`):

   ```bash
   python -m data.build_dataset
   ```

   See `data/README.md` for details.

3. **Train the tokenizer** (writes `artifacts/tokenizers/tigrinya_tokenizer_8k.json`):
   see `tokenization/README.md`.

## The simple training loop

`train_simple.py` is a minimal training loop for the Tigrinya GPT model.

This simple training loop is deliberately bare. It uses AdamW, cross-entropy on
next-token prediction, gradient clipping and a progress bar. It has no validation
loss, LR schedule, gradient accumulation, mixed precision or multi-GPU support.
It shows the core loop end to end.

### Usage

```bash
# Quick check: 1% of the corpus, 2 epochs
python training/train_simple.py --fraction 0.01 --epochs 2

# Defaults: full corpus, 3 epochs, tiny model
python training/train_simple.py
```

| Flag | Default | Meaning |
|---|---|---|
| `--text` | `datasets/training/train.txt` | Raw corpus text |
| `--tokenizer` | `artifacts/tokenizers/tigrinya_tokenizer_8k.json` | Tokenizer file |
| `--model-config` | `config/model/tiny.yaml` | Model hyperparameters |
| `--fraction` | `1.0` | Fraction of the corpus to use |
| `--epochs` | `3` | Passes over the data |
| `--batch-size` | `16` | Sequences per step |
| `--lr` | `3e-4` | AdamW learning rate |
| `--log-every` | `50` | Steps between loss/throughput refreshes |
| `--seed` | `42` | Random seed |
| `--out` | `artifacts/pretrained/simple_model.pt` | Where weights are saved |
