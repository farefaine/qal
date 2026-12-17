"""
Builds the train, validation and test dataloaders for the training scripts.

It reads the data settings from the training config and calls the dataset and DataLoader
code in the `data` package. The training split is either tokenized in memory at startup or
read from a copy tokenized once and saved to disk (data.use_mmap). Validation and test are
always tokenized in memory.
"""

import os
from dataclasses import dataclass, replace
from typing import Callable, Optional, Tuple

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from data import dataloader as _dataloader
from data.dataset import get_or_build_mmap_dataset

DEBUG_TEXT_CHARS = 50_000  # --debug trains and evaluates on a slice this long


@dataclass
class DataLoaderConfig:
    """The loader settings from the `data` section of the training config (see create_loader_config)."""
    batch_size: int
    max_length: int
    stride: int
    shuffle: bool = True
    drop_last: bool = True
    num_workers: int = 0


def import_text_data(data_path: str) -> str:
    """
    Import text data from a file.

    Args:
        data_path: Path to the data file

    Returns:
        Text data
    """

    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    return text


def create_dataloader(
    text: str,
    tokenizer: Tokenizer,
    config: DataLoaderConfig,
    generator: Optional[torch.Generator] = None,
) -> DataLoader:
    """
    Create a dataloader from raw text, tokenizing all of it in memory first.

    Used for validation and test, and for training when data.use_mmap is off.
    create_mmap_dataloader is the alternative that reads a copy tokenized once and saved to disk.

    Args:
        text: Raw text of one split
        tokenizer: Tokenizer
        config: DataLoaderConfig
        generator: Random generator for the shuffle order (default: global RNG)

    Returns:
        DataLoader yielding (input_ids, target_ids) batches
    """
    return _dataloader.create_dataloader(
        text,
        tokenizer,
        batch_size=config.batch_size,
        max_length=config.max_length,
        stride=config.stride,
        shuffle=config.shuffle,
        drop_last=config.drop_last,
        num_workers=config.num_workers,
        generator=generator,
    )


def create_mmap_dataloader(
    dataset_path: str,
    config: DataLoaderConfig,
    generator: Optional[torch.Generator] = None,
) -> DataLoader:
    """
    Create a dataloader over a pre-tokenized (memory-mapped) dataset on disk.

    Args:
        dataset_path: Path to the dataset stored on disk
        config: DataLoaderConfig
        generator: Random generator for the shuffle order (default: global RNG)

    Returns:
        DataLoader
    """
    return _dataloader.create_mmap_dataloader(
        dataset_path,
        batch_size=config.batch_size,
        shuffle=config.shuffle,
        drop_last=config.drop_last,
        num_workers=config.num_workers,
        generator=generator,
    )


@dataclass
class RunLoaders:
    """
    The dataloaders of a run. test is None without a test file.

    shuffle_generator decides the shuffle order. Seeding it per epoch makes each epoch's order
    reproducible, so a mid-epoch resume can skip exactly the batches that were already trained.
    """
    train: DataLoader
    val: DataLoader
    test: Optional[DataLoader] = None
    shuffle_generator: Optional[torch.Generator] = None


def load_text(path: str, debug: bool = False) -> str:
    """Read a text split, keeping only a small slice in debug mode."""
    text = import_text_data(path)
    return text[:DEBUG_TEXT_CHARS] if debug else text


def uses_mmap(train_cfg: dict, debug: bool) -> bool:
    """
    Whether the training split is read from its tokenized copy on disk (data.use_mmap).

    Never in debug runs: they train on a slice of the raw text, so it is tokenized in memory.
    """
    return train_cfg['data'].get('use_mmap', False) and not debug


def create_loader_config(train_cfg: dict, debug: bool) -> DataLoaderConfig:
    """Build the training DataLoaderConfig from the training config."""
    data_cfg = train_cfg['data']
    return DataLoaderConfig(
        batch_size=data_cfg['batch_size'],
        max_length=data_cfg['max_length'],
        stride=data_cfg['stride'],
        shuffle=data_cfg['shuffle'],
        drop_last=False if debug else data_cfg['drop_last'],
        num_workers=data_cfg['num_workers'],
    )


def mmap_settings(train_cfg: dict, tokenizer_cfg: dict) -> dict:
    """
    Arguments for get_or_build_mmap_dataset and mmap_dataset_path: which text, tokenizer and
    window settings the training split's tokenized copy is built from, and where it is saved.
    """
    data_cfg = train_cfg['data']
    return dict(
        text_path=data_cfg['train_file'],
        tokenizer_path=tokenizer_cfg['tokenizer']['tokenizer_path'],
        max_length=data_cfg['max_length'],
        stride=data_cfg['stride'],
        root=data_cfg.get('tokenized_dir', 'datasets/tokenized'),
    )


def build_eval_loaders(
    val_text: str,
    train_cfg: dict,
    tokenizer: Tokenizer,
    config: DataLoaderConfig,
    debug: bool,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Build the validation and test dataloaders. Both keep their order and all their batches.

    The test split is used only for the final reported numbers, never for decisions.

    Args:
        val_text: Validation text
        train_cfg: Training configuration dict
        tokenizer: Tokenizer
        config: DataLoaderConfig to base the eval loaders on
        debug: Keep only a small slice of the test text

    Returns:
        (val_loader, test_loader). test_loader is None if there is no test file.
    """
    eval_config = replace(config, shuffle=False, drop_last=False)
    # Each loader gets its own generator, so starting one never draws from the global random sequence.
    # With persistent workers that draw happens once per process, which a resume would repeat.
    val_loader = create_dataloader(text=val_text, tokenizer=tokenizer, config=eval_config, generator=torch.Generator())

    test_loader = None
    test_file = train_cfg['data'].get('test_file')
    if test_file and os.path.exists(test_file):
        test_text = load_text(test_file, debug)
        test_loader = create_dataloader(text=test_text, tokenizer=tokenizer, config=eval_config, generator=torch.Generator())
    return val_loader, test_loader


def build_loaders(cfg, tokenizer: Tokenizer, debug: bool, log: Callable = print) -> RunLoaders:
    """
    Build the train, validation and test dataloaders of a single-process run.

    Args:
        cfg: RunConfig
        tokenizer: Tokenizer
        debug: Use a small slice of the data
        log: Print function

    Returns:
        RunLoaders
    """
    data_cfg = cfg.train['data']
    # Pre-tokenized (memory-mapped) training data: tokenized once and reused across runs
    use_mmap = uses_mmap(cfg.train, debug)

    if not use_mmap:
        train_text = load_text(data_cfg['train_file'], debug)
    val_text = load_text(data_cfg['val_file'], debug)

    if debug:
        log(f"│  ⚠ DEBUG: using {DEBUG_TEXT_CHARS // 1000}k char slice")
        
    if use_mmap:
        log("│  Train: pre-tokenized (memory-mapped)")
    else:
        log(f"│  Train: {len(train_text):,} chars")
    log(f"│  Val: {len(val_text):,} chars")

    config = create_loader_config(cfg.train, debug)
    shuffle_generator = torch.Generator()
    if use_mmap:
        train_path = get_or_build_mmap_dataset(**mmap_settings(cfg.train, cfg.tokenizer))
        log(f"│  Tokenized: {train_path}")
        train_loader = create_mmap_dataloader(train_path, config, generator=shuffle_generator)
    else:
        train_loader = create_dataloader(text=train_text, tokenizer=tokenizer, config=config, generator=shuffle_generator)

    val_loader, test_loader = build_eval_loaders(val_text, cfg.train, tokenizer, config, debug)

    test_batches = len(test_loader) if test_loader else 0
    log(f"│  Batches: train={len(train_loader)}, val={len(val_loader)}, test={test_batches}")
    log(f"│  Batch size: {data_cfg['batch_size']} | Max len: {data_cfg['max_length']} | Stride: {data_cfg['stride']}")
    return RunLoaders(train=train_loader, val=val_loader, test=test_loader, shuffle_generator=shuffle_generator)
