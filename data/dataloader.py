import torch
from data.dataset import TigrinyaDataset
from torch.utils.data import DataLoader, RandomSampler


def _collate_pairs(batch):
    """
    Stack Arrow dataset rows ({'input_ids', 'target_ids'}) into an (input_ids, target_ids) tuple.

    Rows are stored as int32 on disk; cross-entropy needs int64 targets, so both are cast to long.
    """
    input_ids = torch.stack([row['input_ids'] for row in batch]).long()
    target_ids = torch.stack([row['target_ids'] for row in batch]).long()
    return input_ids, target_ids


def _order_kwargs(dataset, shuffle, generator):
    """
    DataLoader arguments for the shuffle order.

    With a generator, the order comes from that generator alone. The DataLoader also draws a worker
    seed each time it creates an iterator, which with persistent workers happens once per run instead
    of once per epoch, so that draw gets a generator of its own and cannot shift the shuffle order.
    """
    if generator is None:
        return dict(shuffle=shuffle)
    sampler = RandomSampler(dataset, generator=generator) if shuffle else None
    return dict(sampler=sampler, generator=torch.Generator())


def create_dataloader(
    text,
    tokenizer,
    batch_size, 
    max_length, 
    stride,
    shuffle, 
    drop_last=True,
    num_workers=0,
    generator=None):
    """
    Create a DataLoader for Tigrinya pretraining using TigrinyaDataset.

    Args:
        text (str): Raw corpus text (Tigrinya).
        tokenizer (PreTrainedTokenizerFast or Tokenizer): Hugging Face tokenizer or compatible object.
        batch_size (int): Number of samples per batch.
        max_length (int): Sequence length (input sequence token count).
        stride (int): Number of tokens to slide for the next sequence (overlap = max_length - stride).
        shuffle (bool): If True, randomly shuffle dataset each epoch.
        drop_last (bool, optional): Drop last batch if its size < batch_size. Default: True.
        num_workers (int, optional): Number of data loading worker processes. Default: 0.
        generator (torch.Generator, optional): Random generator for the shuffle order. Default: global RNG.

    Returns:
        DataLoader: PyTorch DataLoader yielding batches of (input_ids, target_ids).
    """
    dataset = TigrinyaDataset(text, tokenizer, max_length, stride)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        **_order_kwargs(dataset, shuffle, generator),
    )

    return dataloader


def create_mmap_dataloader(
    dataset_path,
    batch_size,
    shuffle,
    drop_last=True,
    num_workers=0,
    generator=None
):
    """
    Create a PyTorch DataLoader from a memory-mapped HuggingFace "datasets" Arrow dataset on disk.

    Loads a dataset in Arrow format from the specified path, sets it up to return PyTorch tensors
    for the specified columns, and wraps it with a DataLoader suitable for batching and iteration.

    Args:
        dataset_path (str): Path to the memory-mapped dataset directory (produced by `datasets.save_to_disk`).
        batch_size (int): Number of examples per batch.
        shuffle (bool): Whether to shuffle the dataset at each epoch.
        drop_last (bool, optional): Whether to drop the last incomplete batch if the dataset size is not divisible by batch_size. Default: True.
        num_workers (int, optional): Number of worker threads to use for data loading. Default: 0.
        generator (torch.Generator, optional): Random generator for the shuffle order. Default: global RNG.

    Returns:
        DataLoader: An iterable PyTorch DataLoader over the dataset, yielding batches of (input_ids, target_ids) tensors.
    """
    from datasets import load_from_disk
    dataset = load_from_disk(dataset_path)

    # Set the dataset format to PyTorch tensors for input_ids and target_ids
    dataset.set_format(type='torch', columns=['input_ids', 'target_ids'])

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        collate_fn=_collate_pairs,
        **_order_kwargs(dataset, shuffle, generator),
    )

    return loader
