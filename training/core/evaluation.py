import itertools
import math
import torch
from typing import Optional
from torch.utils.data import DataLoader


def calculate_perplexity(loss: float) -> float:
    """
    Calculate perplexity from loss.
    
    Perplexity = exp(loss)
    
    Args:
        loss: Cross-entropy loss value
    
    Returns:
        Perplexity value
    """
    return math.exp(loss)


def calc_batch_loss(
    input_batch: torch.Tensor, 
    target_batch: torch.Tensor, 
    model: torch.nn.Module, 
    device: torch.device
) -> torch.Tensor:
    """
    Run the model on one batch and return its next-token cross-entropy loss.

    Args:
        input_batch: Token ids, shape (batch, seq_len)
        target_batch: The next token at each input position, same shape
        model: Model that returns logits of shape (batch, seq_len, vocab_size)
        device: Device to move the batch to

    Returns:
        Mean loss per token in the batch, as a scalar tensor
    """

    input_batch = input_batch.to(device, non_blocking=True)
    target_batch = target_batch.to(device, non_blocking=True)

    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0,1), target_batch.flatten()
    )

    return loss 

def calc_loader_loss(
    dataloader: DataLoader, 
    model: torch.nn.Module, 
    device: torch.device, 
    num_batches: Optional[int] = None, 
    use_autocast: bool = False, 
    autocast_dtype: Optional[torch.dtype] = None
) -> float:
    """
    Calculate the token-weighted average loss over a dataloader.

    Each batch loss is weighted by its number of target tokens, so a smaller last
    batch counts for exactly its share of the data.
    
    Args:
        dataloader: DataLoader to iterate over
        model: Model to evaluate
        device: Device to run on
        num_batches: Number of batches to evaluate (None = all)
        use_autocast: Whether to use autocast for mixed precision
        autocast_dtype: dtype for autocast (torch.bfloat16 or None for float16)

    Returns:
        Average loss per target token
    """
    if len(dataloader) == 0:
        return float('nan')

    total_loss = 0.
    total_tokens = 0

    for batch in itertools.islice(dataloader, num_batches):
        if isinstance(batch, dict):
            input_batch = batch['input_ids']
            target_batch = batch['target_ids']
        else:
            input_batch, target_batch = batch

        if use_autocast:
            # mixed precision 
            with torch.amp.autocast('cuda', dtype=autocast_dtype if autocast_dtype else torch.float16):
                loss = calc_batch_loss(input_batch, target_batch, model, device)
        else:
            loss = calc_batch_loss(input_batch, target_batch, model, device)

        n_tokens = target_batch.numel()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    return total_loss / total_tokens


def evaluate_loss(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_batches: Optional[int] = None,
    use_autocast: bool = False,
    autocast_dtype: Optional[torch.dtype] = None
) -> float:
    """
    Evaluate the token-weighted loss on a dataloader in eval mode (dropout off).

    Args:
        model: Model to evaluate
        dataloader: DataLoader to evaluate on (validation or test)
        device: Device to run on
        num_batches: Number of batches to evaluate (None = all)
        use_autocast: Whether to use autocast for mixed precision
        autocast_dtype: dtype for autocast (torch.bfloat16 or None for float16)

    Returns:
        Average loss per target token
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        loss = calc_loader_loss(
            dataloader, model, device, num_batches,
            use_autocast=use_autocast, autocast_dtype=autocast_dtype
        )
    model.train(was_training)
    return loss
