"""
Tokenizer and model setup.
"""

from typing import Callable, Tuple

import torch
from tokenizers import Tokenizer

from model import GPT


def load_tokenizer(cfg) -> Tokenizer:
    """
    Load the tokenizer of a run.

    Token ids index the embedding table, so the tokenizer size must not be larger than the model's vocab.

    Args:
        cfg: RunConfig

    Returns:
        Tokenizer
    """
    tokenizer = Tokenizer.from_file(cfg.tokenizer['tokenizer']['tokenizer_path'])
    if tokenizer.get_vocab_size() > cfg.model['model']['vocab_size']:
        raise ValueError(
            f"Tokenizer has {tokenizer.get_vocab_size()} tokens but the model's vocab_size is "
            f"{cfg.model['model']['vocab_size']}; pick a matching --tokenizer"
        )
    return tokenizer


def print_model_summary(cfg, tokenizer: Tokenizer, log: Callable = print) -> None:
    """Print the model architecture and vocabulary size."""
    m = cfg.model['model']
    log(f"│  Model: {m['n_layers']}L × {m['n_heads']}H × {m['emb_dim']}D (ctx={m['context_length']})")
    log(f"│  Vocab: {tokenizer.get_vocab_size():,} tokens")


def compile_model(model: torch.nn.Module, enabled: bool, log: Callable = print) -> torch.nn.Module:
    """
    Apply torch.compile, falling back to the uncompiled model if it fails.

    Args:
        model: Model to compile
        enabled: False leaves the model as it is
        log: Print function

    Returns:
        The compiled model, or the original one
    """
    if not enabled:
        log("│  Compile: disabled")
        return model
    try:
        model = torch.compile(model)
        log("│  Compile: success")
    except Exception as e:
        log(f"│  Compile: failed ({e})")
    return model


def setup_model(cfg, compile_enabled: bool, log: Callable = print) -> Tuple[Tokenizer, torch.nn.Module]:
    """
    Load the tokenizer and build the model of a single-process run.

    Args:
        cfg: RunConfig
        compile_enabled: Apply torch.compile
        log: Print function

    Returns:
        (tokenizer, model)
    """
    tokenizer = load_tokenizer(cfg)
    model = GPT(cfg.model['model'])
    print_model_summary(cfg, tokenizer, log)
    return tokenizer, compile_model(model, compile_enabled, log)
