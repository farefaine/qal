import json
import os
import shutil
from pathlib import Path

import torch
from torch.utils.data import Dataset

MMAP_META_FILE = 'qal_meta.json'


def encode_in_chunks(text, tokenizer, chunk_lines=10_000):
    """
    Tokenize a large text in batches of lines, and return all token ids as one tensor.

    Encoding the whole corpus in one call is slow and needs a lot of memory. Here each batch
    of `chunk_lines` lines is encoded in parallel across CPU cores (`encode_batch`), and its
    ids are turned into a tensor right away. The tokenizer returns ids as Python ints, which
    take far more memory than a tensor, so a list of them is only ever held for one batch,
    never the whole corpus.

    Returns:
        torch.Tensor: 1-D tensor of all token ids (int64).
    """
    lines = text.splitlines(keepends=True)
    chunks = []
    for start in range(0, len(lines), chunk_lines):
        encodings = tokenizer.encode_batch(lines[start: start + chunk_lines])
        ids = [token_id for enc in encodings for token_id in enc.ids]
        chunks.append(torch.tensor(ids, dtype=torch.long))
    return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.long)


class TigrinyaDataset(Dataset):
    """
    PyTorch Dataset for pretraining language models on Tigrinya text using a sliding window.

    Creates input-target token id pairs using a given tokenizer.
    Each sample consists of two sequences:
      - input_ids:  A sequence of tokens of length `max_length`
      - target_ids: The input shifted left by one token, so target[i] is the token
                    that follows input[i] (next-token prediction)

    The dataset slides a window of size `max_length + 1` over the tokenized text with the
    specified `stride` (sequence overlap). Each window produces one input-target example.

    The corpus has one sentence per line and the tokenizer has no end-of-text token.
    Newlines are dropped, but each sentence ends with the Tigrinya full stop (`▁።`),
    which marks the sentence boundary in the token stream. Windows may start mid-sentence
    and run across boundaries, as in standard GPT-style pretraining.

    Args:
        text (str): The raw Tigrinya text corpus as a single string.
        tokenizer (PreTrainedTokenizerFast or Tokenizer): Tokenizer for the text.
        max_length (int): Length of input sequence for each sample.
        stride (int): Step size of each sliding window (controls overlap).

    Example:
        >>> dataset = TigrinyaDataset(text, tokenizer, max_length=128, stride=32)
        >>> input_ids, target_ids = dataset[0]
    """

    def __init__(self, text, tokenizer, max_length, stride):
        # Keep a single token tensor; windows are sliced from it on demand
        # instead of materializing two tensors per sample.
        self.token_ids = encode_in_chunks(text, tokenizer)
        if len(self.token_ids) <= max_length:
            raise ValueError(
                f"Text has {len(self.token_ids)} tokens; need more than "
                f"max_length={max_length} to build at least one sample."
            )
        self.max_length = max_length
        self.stride = stride
        self.num_samples = len(range(0, len(self.token_ids) - max_length, stride))

    def __len__(self):
        """Returns the total number of input-target pairs."""
        return self.num_samples

    def __getitem__(self, idx):
        """
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: (input_ids, target_ids) for a given index.
        """
        if not 0 <= idx < self.num_samples:
            raise IndexError(idx)
        i = idx * self.stride
        return (
            self.token_ids[i: i + self.max_length],
            self.token_ids[i + 1: i + self.max_length + 1],
        )


def create_mmap_dataset(text, tokenizer, max_length, stride, save_path, metadata=None):
    """
    Tokenize text into training windows and save them to disk as a Hugging Face dataset.

    Each row is one window: `input_ids` holds max_length tokens, and `target_ids` holds the
    same tokens shifted one ahead, the next token to predict at each position. A new window
    starts every `stride` tokens.

    It is saved to disk so training doesn't need the whole dataset in RAM. Training opens
    the folder with `load_from_disk`, which reads rows from the file as they are needed. With
    several GPUs on one machine, they all share one cached copy instead of one each.

    Token ids are stored as int32, half the size of PyTorch's default int64. The build
    writes to `<save_path>.tmp` and renames it when done, so a crashed build never looks
    finished.

    Args:
        text (str): Raw text corpus.
        tokenizer: Tokenizer instance.
        max_length (int): Tokens per window.
        stride (int): Tokens between the starts of consecutive windows.
        save_path (str): Folder to save the dataset in.
        metadata (dict, optional): Build settings, saved in the folder as `qal_meta.json`.

    Returns:
        HFDataset: The dataset that was just built.
    """
    import numpy as np
    from datasets import Dataset as HFDataset  # imported lazily: only this function needs it

    token_ids = encode_in_chunks(text, tokenizer).to(torch.int32).numpy()
    num_samples = len(range(0, len(token_ids) - max_length, stride))
    if num_samples == 0:
        raise ValueError(
            f"Text has {len(token_ids)} tokens; need more than "
            f"max_length={max_length} to build at least one sample."
        )

    # Row i is token_ids[i * stride : i * stride + max_length + 1]
    windows = np.lib.stride_tricks.sliding_window_view(token_ids, max_length + 1)
    windows = windows[: num_samples * stride : stride]
    hf_dataset = HFDataset.from_dict({
        'input_ids': np.ascontiguousarray(windows[:, :-1]),
        'target_ids': np.ascontiguousarray(windows[:, 1:]),
    })

    tmp_path = save_path.rstrip('/') + '.tmp'
    if os.path.exists(tmp_path):
        shutil.rmtree(tmp_path)
    hf_dataset.save_to_disk(tmp_path)
    if metadata is not None:
        with open(os.path.join(tmp_path, MMAP_META_FILE), 'w') as f:
            json.dump({**metadata, 'num_samples': num_samples}, f, indent=2)
    os.rename(tmp_path, save_path)

    return hf_dataset


def mmap_dataset_path(text_path, tokenizer_path, max_length, stride, root="datasets/tokenized"):
    """
    Folder where the tokenized version of `text_path` is cached for these settings.

    Example: datasets/tokenized/train_tigrinya_tokenizer_8k_L128_S128
    """
    name = f"{Path(text_path).stem}_{Path(tokenizer_path).stem}_L{max_length}_S{stride}"
    return os.path.join(root, name)


def get_or_build_mmap_dataset(text_path, tokenizer_path, max_length, stride, root="datasets/tokenized"):
    """
    Return the path to the tokenized dataset for these settings, building it on first use.

    Each combination of text file, tokenizer, max_length and stride gets its own folder
    (see `mmap_dataset_path`), so switching settings back and forth reuses earlier builds.

    The folder also records what it was built from in `qal_meta.json`. If the files behind
    the same name changed, for example `train.txt` was regenerated, this raises ValueError
    rather than train on stale data. Delete that folder to rebuild it.

    Returns:
        str: Path to the dataset folder, ready for `load_from_disk`.
    """
    from tokenizers import Tokenizer

    path = mmap_dataset_path(text_path, tokenizer_path, max_length, stride, root)
    expected = {
        'text_path': str(text_path),
        'text_bytes': os.path.getsize(text_path),
        'tokenizer_path': str(tokenizer_path),
        'max_length': max_length,
        'stride': stride,
    }

    meta_file = os.path.join(path, MMAP_META_FILE)
    if os.path.exists(meta_file):
        with open(meta_file) as f:
            saved = json.load(f)
        mismatched = [k for k, v in expected.items() if saved.get(k) != v]
        if mismatched:
            raise ValueError(
                f"Cached dataset {path} was built with different settings ({', '.join(mismatched)}). "
                f"Delete the folder to rebuild it."
            )
        print(f"Using cached tokenized dataset: {path}")
        return path

    print(f"Building tokenized dataset (one time): {path}")
    with open(text_path, encoding='utf-8') as f:
        text = f.read()
    os.makedirs(root, exist_ok=True)
    create_mmap_dataset(text, Tokenizer.from_file(tokenizer_path), max_length, stride, path, metadata=expected)
    return path
