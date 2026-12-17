from typing import Optional

import torch
from tokenizers import Tokenizer


def generate_text(
    model: torch.nn.Module,
    idx: torch.Tensor, 
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    repetition_penalty: float = 1.0,
    eos_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate text using the model with various sampling strategies.
    
    Args:
        model: The transformer model
        idx: Input token indices [batch_size, seq_len]
        max_new_tokens: Maximum number of tokens to generate
        context_size: Maximum context window size
        temperature: Sampling temperature (higher = more random, lower = more deterministic)
        top_k: If set, only sample from top k tokens (fixed number)
        top_p: If set, nucleus sampling - sample from tokens with cumulative probability >= p (dynamic)
               Common values: 0.9, 0.95. Can be combined with top_k.
        repetition_penalty: Penalty for repeating tokens (1.0 = no penalty, >1.0 = discourage repetition)
        eos_id: End of sequence token id to stop generation
    
    Returns:
        Generated token indices [batch_size, seq_len + generated_len]
    
    Note:
        - The order matches Hugging Face: repetition penalty, then temperature, then top_k, then top_p
        - temperature <= 0 means greedy decoding, and top_k / top_p are ignored
        - top_k and top_p can be used together (top_k filters first, then top_p)
        - top_p is generally more adaptive than top_k alone
    """
    for _ in range(max_new_tokens):
        with torch.no_grad():
            logits = model(idx[:, -context_size:])

        # The model returns logits at every position; the next token comes from the last one
        logits = logits[:, -1, :]
        logits = apply_repetition_penalty(logits, idx, repetition_penalty)

        if temperature <= 0.0:
            # Greedy decoding: take the highest-scoring token, no sampling
            id_next = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            # Temperature reshapes the distribution before top-k and top-p choose which tokens to keep
            logits = logits / temperature
            logits = apply_top_k(logits, top_k)
            logits = apply_top_p(logits, top_p)
            probs = torch.softmax(logits, dim=-1)
            id_next = torch.multinomial(probs, num_samples=1)

        if eos_id is not None and id_next.item() == eos_id:
            break
        idx = torch.cat((idx, id_next), dim=1)

    return idx


def apply_repetition_penalty(logits: torch.Tensor, idx: torch.Tensor, penalty: float) -> torch.Tensor:
    """
    Make every token already in the sequence (prompt included) less likely to be picked again.

    A positive logit is divided by the penalty and a negative one multiplied by it, so the token's
    score always moves down (the rule from the CTRL paper, also used by Hugging Face).

    Args:
        logits: Next-token logits [1, vocab_size]
        idx: Token ids of the sequence so far [1, seq_len]
        penalty: 1.0 leaves the logits unchanged; above 1.0 discourages repeats

    Returns:
        Penalized logits (a new tensor)
    """
    if penalty == 1.0:
        return logits
    logits = logits.clone()
    seen = torch.unique(idx[0])
    scores = logits[0, seen]
    logits[0, seen] = torch.where(scores > 0, scores / penalty, scores * penalty)
    return logits


def apply_top_k(logits: torch.Tensor, top_k: Optional[int]) -> torch.Tensor:
    """
    Keep only the top_k highest logits and set the rest to -inf.

    Args:
        logits: Next-token logits [batch, vocab_size]
        top_k: Number of tokens to keep, or None to keep all

    Returns:
        Filtered logits
    """
    if top_k is None:
        return logits
    kth_best = torch.topk(logits, top_k).values[:, -1:]
    return logits.masked_fill(logits < kth_best, float('-inf'))


def apply_top_p(logits: torch.Tensor, top_p: Optional[float]) -> torch.Tensor:
    """
    Keep the smallest set of top tokens whose probabilities add up to at least top_p (nucleus sampling).

    The token that crosses top_p is kept, so the kept tokens always cover at least top_p of the
    probability, and the top token is always kept.

    Args:
        logits: Next-token logits [batch, vocab_size]
        top_p: Probability mass to keep, or None to keep all

    Returns:
        Filtered logits
    """
    if top_p is None:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    # Drop a token only if the tokens ranked above it already reach top_p
    sorted_to_remove = (cumulative_probs - torch.softmax(sorted_logits, dim=-1)) >= top_p
    to_remove = sorted_to_remove.scatter(dim=-1, index=sorted_indices, src=sorted_to_remove)
    return logits.masked_fill(to_remove, float('-inf'))


def text_to_token_ids(text: str, tokenizer: Tokenizer) -> torch.Tensor:
    """
    Convert text to token ids.

    Args:
        text: Text to convert
        tokenizer: Tokenizer to use

    Returns:
        Token ids
    """
    encoded = tokenizer.encode(text).ids
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids: torch.Tensor, tokenizer: Tokenizer) -> str:
    """
    Convert token ids to text.

    Args:
        token_ids: Token ids
        tokenizer: Tokenizer to use

    Returns:
        Text
    """
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())
