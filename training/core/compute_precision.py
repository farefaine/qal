"""
Compute precision: FP16 or BF16 mixed precision, plain FP32, and TF32.
"""

import contextlib

import torch
from torch.amp import GradScaler


def get_compute_precision_settings(train_cfg: dict, device: torch.device) -> tuple:
    """
    Read the training precision from the config.

    training.mixed_precision turns it on, and training.mixed_precision_dtype picks 'bfloat16' (the default)
    or 'float16'. It only applies when training on CUDA. Otherwise, or with any other dtype,
    training runs in FP32.

    Args:
        train_cfg: Training configuration dict
        device: The device the run trains on

    Returns:
        (use_fp16, use_bf16, autocast_dtype). autocast_dtype is None for FP32.
    """
    use_mixed = train_cfg['training'].get('mixed_precision', False) and device.type == 'cuda'
    dtype_str = train_cfg['training'].get('mixed_precision_dtype', 'bfloat16')

    use_fp16 = use_mixed and dtype_str == 'float16'
    use_bf16 = use_mixed and dtype_str == 'bfloat16'
    
    if use_bf16:
        autocast_dtype = torch.bfloat16
    elif use_fp16:
        autocast_dtype = torch.float16
    else:
        autocast_dtype = None
    
    return use_fp16, use_bf16, autocast_dtype


def enable_tf32() -> bool:
    """
    Let FP32 matmuls run as TF32 on the tensor cores of Ampere or newer NVIDIA GPUs.

    Returns:
        True if TF32 was enabled, False if there is no CUDA GPU or it is older than Ampere
        (compute capability below 8.0), in which case nothing is changed.
    """
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return False
    torch.set_float32_matmul_precision('high')
    return True


class ComputePrecision:
    """
    The training compute precision: plain FP32 by default, or FP16 or BF16 mixed precision
    when training.mixed_precision is true and the device is CUDA. On CPU or MPS it is
    always FP32.

    Weights and optimizer state stay FP32 either way. In FP32, autocast() does nothing.
    """

    def __init__(self, train_cfg: dict, device: torch.device):
        self.use_fp16, self.use_bf16, self.dtype = get_compute_precision_settings(train_cfg, device)
        self.scaler = GradScaler('cuda') if self.use_fp16 else None
        # Asked for mixed precision in the config but not used, because the run is not on CUDA
        self.ignored = train_cfg['training'].get('mixed_precision', False) and device.type != 'cuda'

    @property
    def name(self) -> str:
        """Description for the startup output."""
        if self.use_fp16:
            return "FP16 (with GradScaler)"
        if self.use_bf16:
            return "BF16"
        return "FP32 (mixed precision needs CUDA)" if self.ignored else "FP32"

    @property
    def eval_kwargs(self) -> dict:
        """Arguments for evaluate_loss, so evaluation runs under the same precision as training."""
        return dict(
            use_autocast=(self.use_fp16 or self.use_bf16),
            autocast_dtype=self.dtype,
        )

    def autocast(self):
        """Context to run forward passes in at the training precision. Does nothing in FP32."""
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.amp.autocast('cuda', dtype=self.dtype)
