"""
Learning rate schedulers for transformer training.
"""

import math
from typing import Optional


def get_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    peak_lr: float,
    min_lr: Optional[float] = None,
    initial_lr: Optional[float] = None,
    hold_ratio: float = 0.0,
    decay_start: Optional[int] = None,
) -> float:
    """
    Compute learning rate for a given step using warmup + optional hold + cosine decay.

    Schedule phases:
    1. Warmup: Linear increase from initial_lr to peak_lr
    2. Hold (optional): Stay at peak_lr for hold_ratio of remaining steps
    3. Decay: Cosine decay from peak_lr to min_lr

    Args:
        step: Current training step (1-indexed)
        warmup_steps: Number of warmup steps
        total_steps: Total training steps
        peak_lr: Maximum learning rate
        min_lr: Minimum learning rate (default: 0.1 * peak_lr)
        initial_lr: Starting learning rate for warmup (default: 0.1 * peak_lr)
        hold_ratio: Fraction of post-warmup steps to hold at peak_lr (0.0 to 1.0)
        decay_start: First step of the decay. Overrides hold_ratio when given.

    Returns:
        Learning rate for this step
    
    Example:
        # Simple warmup + cosine decay
        lr = get_lr(step=500, warmup_steps=1000, total_steps=10000, peak_lr=3e-4)
        
        # Warmup + 50% hold + cosine decay (flat-cosine schedule)
        lr = get_lr(step=500, warmup_steps=1000, total_steps=10000, 
                    peak_lr=3e-4, hold_ratio=0.5)
    """
    if min_lr is None:
        min_lr = 0.1 * peak_lr
    if initial_lr is None:
        initial_lr = 0.1 * peak_lr
    
    # Phase 1: Warmup
    if step < warmup_steps:
        # Linear warmup
        return initial_lr + (peak_lr - initial_lr) * (step / warmup_steps)
    
    if decay_start is None:
        decay_start = warmup_steps + int((total_steps - warmup_steps) * hold_ratio)

    # Phase 2: Hold at peak (optional)
    if step < decay_start:
        return peak_lr

    # Phase 3: Cosine decay
    decay_length = total_steps - decay_start
    
    if decay_length <= 0:
        # No decay: the run ends at peak
        return peak_lr if step <= decay_start else min_lr
    
    progress = (step - decay_start) / decay_length
    progress = min(progress, 1.0)  # Clamp to [0, 1]
    
    # Cosine decay
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
