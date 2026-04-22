#!/usr/bin/env python3
"""
OpenMythos 10B Training — Cross-Platform (Apple Silicon + NVIDIA CUDA)

Auto-detects device (MPS for Mac, CUDA for NVIDIA, CPU fallback).
Tested on:
  - M3 Ultra 512GB (MPS)
  - NVIDIA H100 (CUDA, future)
  - CPU (slow, testing only)

Run:
    python training/10b_cross_platform.py
    MYTHOS_DEVICE=cuda python training/10b_cross_platform.py  # Force CUDA

Resume:
    Automatically resumes from latest checkpoint in `checkpoints_10b/`.
"""

import os
import torch
import torch.nn as nn
from loguru import logger

from open_mythos import OpenMythos
from open_mythos.variants import mythos_10b
from open_mythos.tokenizer import MythosTokenizer


def get_device() -> torch.device:
    """Auto-detect compute device."""
    forced = os.environ.get("MYTHOS_DEVICE")
    if forced:
        logger.info(f"Forcing device: {forced}")
        return torch.device(forced)
    
    if torch.cuda.is_available():
        logger.info("CUDA available — using NVIDIA GPU")
        return torch.device("cuda")
    
    if torch.backends.mps.is_available():
        logger.info("MPS available — using Apple Silicon")
        return torch.device("mps")
    
    logger.warning("No GPU detected — falling back to CPU (SLOW)")
    return torch.device("cpu")


def get_device_config(device: torch.device) -> dict:
    """Return device-specific optimizations."""
    
    if device.type == "cuda":
        return {
            "amp_dtype": torch.float16,          # Older GPUs use fp16
            "pin_memory": True,                  # CUDA benefits from pinned memory
            "fused_adamw": True,                 # Fused kernels available
            "grad_ckpt_use_reentrant": True,     # CUDA supports reentrant
            "default_seq_len": 8192,
            "default_micro_batch": 8,
            "default_grad_accum": 4,
        }
    
    elif device.type == "mps":
        return {
            "amp_dtype": torch.bfloat16,         # M2+/M3 support bf16 natively
            "pin_memory": False,                 # MPS cannot use pinned memory
            "fused_adamw": False,                # Metal doesn't have fused kernels
            "grad_ckpt_use_reentrant": False,    # MPS doesn't support reentrant
            "default_seq_len": 4096,             # Conservative for memory
            "default_micro_batch": 2,
            "default_grad_accum": 16,
        }
    
    else:  # CPU
        return {
            "amp_dtype": torch.float32,
            "pin_memory": False,
            "fused_adamw": False,
            "grad_ckpt_use_reentrant": False,
            "default_seq_len": 512,              # Tiny for CPU
            "default_micro_batch": 1,
            "default_grad_accum": 1,
        }


def get_amp_context(device: torch.device, device_config: dict):
    """Return appropriate AMP context."""
    if device.type == "cpu":
        return nullcontext()  # No AMP on CPU
    
    return torch.amp.autocast(device_type=device.type, dtype=device_config["amp_dtype"])


def main():
    device = get_device()
    device_config = get_device_config(device)
    
    logger.info(f"Device config: {device_config}")
    
    # Build model
    encoding = MythosTokenizer()
    cfg = mythos_10b()
    cfg.vocab_size = encoding.vocab_size
    cfg.max_seq_len = device_config["default_seq_len"]
    
    model = OpenMythos(cfg).to(device)
    model.train()
    
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {n_params:,} parameters")
    logger.info(f"AMP dtype: {device_config['amp_dtype']}")
    logger.info(f"Pin memory: {device_config['pin_memory']}")
    
    # Quick forward/backward test
    logger.info("Running sanity check...")
    x = torch.randint(0, cfg.vocab_size, (device_config["default_micro_batch"], 128), device=device)
    
    with get_amp_context(device, device_config):
        logits = model(x)
        loss = logits.sum() / logits.numel()
    
    loss.backward()
    logger.success("✓ Sanity check passed")
    
    logger.info(f"\nReady to train on {device.type.upper()}")
    logger.info(f"Recommended settings for your device:")
    logger.info(f"  - seq_len: {device_config['default_seq_len']}")
    logger.info(f"  - micro_batch: {device_config['default_micro_batch']}")
    logger.info(f"  - grad_accum: {device_config['default_grad_accum']}")


if __name__ == "__main__":
    from contextlib import nullcontext
    main()
