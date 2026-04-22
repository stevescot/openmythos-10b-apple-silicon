#!/usr/bin/env python3
"""
OpenMythos 10B pretraining on Apple Silicon (MPS) — FineWeb-Edu.

Single-device only (MPS does not support NCCL / distributed).
Tested on M3 Ultra 512 GB unified memory.

Run:
    python training/10b_apple_silicon.py

Resume:
    Automatically resumes from the latest checkpoint in `checkpoints_10b/`.

Memory budget (approximate, 10B model):
    Weights bf16          ~20 GB
    Optimizer AdamW bf16  ~40 GB   (betas + variance, no fp32 master copy)
    Activations (w/ ckpt) ~15 GB   (gradient checkpointing halves this)
    KV / misc             ~10 GB
    Total                 ~85 GB   (comfortable on 512 GB)
"""

import os
import math
import time
import sys
import signal
import traceback
import faulthandler
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from contextlib import nullcontext

from datasets import load_dataset

from open_mythos import OpenMythos
from open_mythos.variants import mythos_10b
from open_mythos.tokenizer import MythosTokenizer


# ---------------------------------------------------------------------------
# Debug / crash diagnostics
# ---------------------------------------------------------------------------

LAST_DEBUG_STATE: dict[str, object] = {
    "step": -1,
    "micro_step": -1,
    "x_shape": None,
    "y_shape": None,
    "loss": None,
}


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        logger.warning(f"Invalid {name}={v!r}; using default {default}")
        return default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        logger.warning(f"Invalid {name}={v!r}; using default {default}")
        return default


def _mps_mem_gb() -> str:
    """Return current MPS memory stats if available."""
    if not torch.backends.mps.is_available():
        return "mps=unavailable"
    parts = []
    try:
        if hasattr(torch.mps, "current_allocated_memory"):
            cur = torch.mps.current_allocated_memory() / (1024**3)
            parts.append(f"cur={cur:.2f}GB")
    except Exception:
        pass
    try:
        if hasattr(torch.mps, "driver_allocated_memory"):
            drv = torch.mps.driver_allocated_memory() / (1024**3)
            parts.append(f"drv={drv:.2f}GB")
    except Exception:
        pass
    try:
        if hasattr(torch.mps, "recommended_max_memory"):
            mx = torch.mps.recommended_max_memory() / (1024**3)
            parts.append(f"max={mx:.2f}GB")
    except Exception:
        pass
    return "mps=" + (", ".join(parts) if parts else "stats-unavailable")


def _dump_debug_snapshot(reason: str):
    """Log current training state and traceback info on demand/crash."""
    logger.error("=" * 90)
    logger.error(f"DEBUG SNAPSHOT: {reason}")
    logger.error(
        f"last_step={LAST_DEBUG_STATE['step']} micro_step={LAST_DEBUG_STATE['micro_step']} "
        f"x_shape={LAST_DEBUG_STATE['x_shape']} y_shape={LAST_DEBUG_STATE['y_shape']} "
        f"loss={LAST_DEBUG_STATE['loss']} {_mps_mem_gb()}"
    )
    logger.error("Python traceback (all threads) follows:")
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    logger.error("=" * 90)


def _install_debug_handlers():
    """Enable crash diagnostics and signal-triggered stack dumps."""
    faulthandler.enable(file=sys.stderr, all_threads=True)

    # SIGUSR1 -> dump traceback snapshot without killing process.
    def _sigusr1_handler(signum, frame):
        _dump_debug_snapshot("SIGUSR1 received")

    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _sigusr1_handler)

    # Uncaught exceptions -> full debug snapshot before re-raising.
    old_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        logger.error("Uncaught exception in main thread")
        traceback.print_exception(exc_type, exc_value, exc_tb)
        _dump_debug_snapshot("uncaught exception")
        old_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError(
        "MPS not available. This script targets Apple Silicon. "
        "On CUDA, use training/3b_fine_web_edu.py instead."
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class FineWebEduDataset(IterableDataset):
    """Streaming FineWeb-Edu yielding fixed-length (input, target) pairs."""

    def __init__(self, encoding, seq_len: int, subset: str):
        self.encoding = encoding
        self.seq_len = seq_len
        self.subset = subset

    def __iter__(self):
        worker = get_worker_info()
        num_workers = worker.num_workers if worker else 1
        worker_id = worker.id if worker else 0

        ds = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name=self.subset,
            split="train",
            streaming=True,
        ).shard(num_shards=num_workers, index=worker_id)

        buf: list[int] = []
        for sample in ds:
            buf.extend(self.encoding.encode(sample["text"]))
            while len(buf) >= self.seq_len + 1:
                chunk = buf[: self.seq_len + 1]
                buf = buf[self.seq_len + 1 :]
                yield (
                    torch.tensor(chunk[:-1], dtype=torch.long),
                    torch.tensor(chunk[1:], dtype=torch.long),
                )


# ---------------------------------------------------------------------------
# LR schedule: linear warmup → cosine decay
# ---------------------------------------------------------------------------


def get_lr(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * step / max(warmup, 1)
    if step >= total:
        return min_lr
    decay = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * decay))


# ---------------------------------------------------------------------------
# Gradient-checkpointed model wrapper
# ---------------------------------------------------------------------------

class CheckpointedOpenMythos(nn.Module):
    """Wraps OpenMythos and applies gradient checkpointing to the recurrent block.

    The recurrent block runs `max_loop_iters` times and dominates activation
    memory. Checkpointing it recomputes activations on the backward pass,
    roughly halving peak memory with ~30% compute overhead.

    We patch the recurrent block's forward using a closure that accepts the
    full signature: (h, e, freqs_cis, mask, n_loops, kv_cache).
    """

    def __init__(self, model: OpenMythos):
        super().__init__()
        self.model = model
        orig = model.recurrent.forward

        def _ckpt_forward(h, e, freqs_cis, mask=None, n_loops=None, kv_cache=None):
            # grad_checkpoint requires all inputs as positional args and the
            # function must not take keyword-only args — wrap via lambda.
            def _fn(h, e, freqs_cis, mask, n_loops_t, kv_cache):
                return orig(h, e, freqs_cis, mask, n_loops_t, kv_cache)
            return grad_checkpoint(
                _fn, h, e, freqs_cis, mask, n_loops, kv_cache,
                use_reentrant=False,
            )

        model.recurrent.forward = _ckpt_forward

    def forward(self, x, n_loops=None):
        return self.model(x, n_loops=n_loops)

    def parameters(self, recurse=True):
        return self.model.parameters(recurse=recurse)

    def state_dict(self, **kwargs):
        return self.model.state_dict(**kwargs)

    def load_state_dict(self, state_dict, **kwargs):
        return self.model.load_state_dict(state_dict, **kwargs)

    def train(self, mode=True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def _list_ckpts(ckpt_dir: str) -> list[str]:
    if not os.path.isdir(ckpt_dir):
        return []
    return sorted(
        os.path.join(ckpt_dir, f)
        for f in os.listdir(ckpt_dir)
        if f.startswith("step_") and f.endswith(".pt")
    )


def save_checkpoint(model, optimizer, step, cfg, vocab_size, ckpt_dir, keep_last=3):
    os.makedirs(ckpt_dir, exist_ok=True)
    final_path = os.path.join(ckpt_dir, f"step_{step:07d}.pt")
    tmp_path = final_path + ".tmp"
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cfg": cfg,
            "vocab_size": vocab_size,
        },
        tmp_path,
    )
    os.replace(tmp_path, final_path)
    for old in _list_ckpts(ckpt_dir)[:-keep_last]:
        try:
            os.remove(old)
        except OSError as exc:
            logger.warning(f"Failed to prune {old}: {exc}")
    logger.success(f"Checkpoint → {final_path}")


def load_checkpoint(model, optimizer, path: str) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return int(ckpt["step"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    run_root = Path(os.environ.get("MYTHOS_RUN_DIR", "./runs/10b_apple_silicon"))
    run_root.mkdir(parents=True, exist_ok=True)
    log_file = run_root / "train.log"

    # Ensure robust, persistent logging independent of terminal/nohup redirection.
    logger.remove()
    logger.add(sys.stderr, enqueue=True, backtrace=True, diagnose=True)
    logger.add(
        str(log_file),
        enqueue=True,
        backtrace=True,
        diagnose=True,
        rotation="500 MB",
        retention=5,
    )

    _install_debug_handlers()

    if os.environ.get("MYTHOS_DEBUG_ANOMALY", "0") == "1":
        logger.warning("MYTHOS_DEBUG_ANOMALY=1 -> enabling autograd anomaly detection (slow)")
        torch.autograd.set_detect_anomaly(True)

    device = get_device()
    logger.info(f"Device: {device}  |  PyTorch: {torch.__version__}")
    logger.info(f"Crash debug: enabled  |  {_mps_mem_gb()}")
    logger.info(f"Log file: {log_file}")

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    encoding = MythosTokenizer()
    vocab_size = encoding.vocab_size
    logger.info(f"Tokenizer vocab size: {vocab_size:,}")

    # ------------------------------------------------------------------
    # Hyperparameters
    # MPS note: seq_len 4096 (half of the 10B default 8192) to keep
    # activation memory comfortable. Can raise to 8192 if you have headroom.
    # ------------------------------------------------------------------
    seq_len        = _env_int("MYTHOS_SEQ_LEN", 4096)
    micro_batch    = _env_int("MYTHOS_MICRO_BATCH", 2)
    grad_accum     = _env_int("MYTHOS_GRAD_ACCUM", 16)
    target_tokens  = _env_int("MYTHOS_TARGET_TOKENS", 30_000_000_000)
    global_batch_tok = micro_batch * grad_accum * seq_len
    total_steps    = target_tokens // global_batch_tok
    warmup_steps   = _env_int("MYTHOS_WARMUP_STEPS", 2000)
    lr             = _env_float("MYTHOS_LR", 2e-4)
    wd             = _env_float("MYTHOS_WEIGHT_DECAY", 0.1)
    log_every      = _env_int("MYTHOS_LOG_EVERY", 10)
    ckpt_every     = _env_int("MYTHOS_CKPT_EVERY", 500)
    ckpt_dir       = os.environ.get("MYTHOS_CKPT_DIR", "checkpoints_10b")
    dataset_subset = os.environ.get("MYTHOS_DATASET_SUBSET", "sample-10BT")

    logger.info(
        f"seq_len={seq_len} | micro_batch={micro_batch} | grad_accum={grad_accum} | "
        f"global_batch_tokens={global_batch_tok:,} | total_steps={total_steps:,}"
    )

    train_loops = _env_int("MYTHOS_TRAIN_LOOPS", 0)


    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    cfg = mythos_10b()
    cfg.vocab_size = vocab_size
    cfg.max_seq_len = seq_len   # clamp RoPE to actual seq_len

    if train_loops <= 0:
        train_loops = cfg.max_loop_iters
    logger.info(f"Train recurrent loops: {train_loops}/{cfg.max_loop_iters}")

    logger.info("Building model...")
    model_raw = OpenMythos(cfg)
    model = CheckpointedOpenMythos(model_raw)
    model.model.to(device)
    model.train()

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {n_params:,}")

    # MPS supports bf16 natively on M2+/M3
    amp_ctx = torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)

    # ------------------------------------------------------------------
    # Optimizer
    # MPS: fused=True works but can fail on checkpoint load — use False for safety
    # ------------------------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=wd,
        betas=(0.9, 0.95),
        fused=False,    # MPS safe; fused CUDA kernel not available on Metal
    )

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------
    start_step = 0
    existing_ckpts = _list_ckpts(ckpt_dir)
    if existing_ckpts:
        latest = existing_ckpts[-1]
        logger.info(f"Resuming from: {latest}")
        start_step = load_checkpoint(model, optimizer, latest)
        logger.success(f"Resumed at step {start_step}")

    # ------------------------------------------------------------------
    # Dataset + DataLoader
    # MPS: pin_memory=False — MPS cannot use pinned CPU pages
    # ------------------------------------------------------------------
    num_workers = _env_int("MYTHOS_NUM_WORKERS", 0)
    dataset = FineWebEduDataset(encoding, seq_len, dataset_subset)
    loader = DataLoader(
        dataset,
        batch_size=micro_batch,
        num_workers=num_workers,
        pin_memory=False,   # MUST be False for MPS
    )
    logger.info(f"DataLoader workers={num_workers} (MPS-safe default is 0)")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    os.makedirs(ckpt_dir, exist_ok=True)

    model.train()
    data_iter = iter(loader)
    t0 = time.perf_counter()
    step = start_step

    logger.info("Starting training...")

    while step < total_steps:
        try:
            cur_lr = get_lr(step, warmup_steps, total_steps, lr, lr * 0.1)
            for g in optimizer.param_groups:
                g["lr"] = cur_lr

            optimizer.zero_grad()
            loss_accum = 0.0

            for micro_step in range(grad_accum):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    x, y = next(data_iter)

                LAST_DEBUG_STATE["step"] = step
                LAST_DEBUG_STATE["micro_step"] = micro_step
                LAST_DEBUG_STATE["x_shape"] = tuple(x.shape)
                LAST_DEBUG_STATE["y_shape"] = tuple(y.shape)

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with amp_ctx:
                    logits = model(x, n_loops=train_loops)
                    loss = nn.functional.cross_entropy(
                        logits.view(-1, vocab_size), y.view(-1)
                    )
                    loss = loss / grad_accum

                LAST_DEBUG_STATE["loss"] = float(loss.item())
                loss.backward()
                loss_accum += loss.item()

            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            step += 1
        except Exception:
            logger.exception("Training loop exception at step={} micro_step={}", step, LAST_DEBUG_STATE.get("micro_step"))
            _dump_debug_snapshot("training loop exception")
            raise

        if step <= 3 or step % log_every == 0:
            dt = time.perf_counter() - t0
            elapsed_steps = min(log_every, step - start_step) if step > 3 else 1
            tok_per_sec = global_batch_tok * elapsed_steps / max(dt, 1e-9)
            tokens_seen = step * global_batch_tok
            logger.info(
                f"step {step:6d}/{total_steps} | loss {loss_accum:.4f} "
                f"| gnorm {float(grad_norm):.2f} | lr {cur_lr:.2e} "
                f"| {tok_per_sec / 1e6:.2f}M tok/s "
                f"| {tokens_seen / 1e9:.1f}B / 30B tokens "
                f"| {_mps_mem_gb()}"
            )
            t0 = time.perf_counter()
            start_step = step  # reset baseline for tok/s window

        if step % ckpt_every == 0:
            save_checkpoint(model, optimizer, step, cfg, vocab_size, ckpt_dir)

    # Final checkpoint if total_steps not aligned with ckpt_every
    if step > start_step and step % ckpt_every != 0:
        save_checkpoint(model, optimizer, step, cfg, vocab_size, ckpt_dir)

    logger.success("Training complete.")


if __name__ == "__main__":
    main()
