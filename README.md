# OpenMythos 10B — Apple Silicon Training

Training harness for [OpenMythos](https://github.com/kyegomez/OpenMythos/tree/main) 10B model on Mac Studios (MPS) and NVIDIA GPUs (CUDA).

**Part of:** [openmythos-swarm](https://github.com/stevescot/openmythos-swarm) federated training network

## Quick Start

```bash
# Clone & install
git clone https://github.com/YOUR-ORG/openmythos-10b-apple-silicon.git
cd openmythos-10b-apple-silicon
pip install -r requirements.txt

# Run training (defaults: seq_len=4096, 30B tokens)
python 10b_apple_silicon.py

# Or customize
MYTHOS_SEQ_LEN=2048 MYTHOS_GRAD_ACCUM=8 python 10b_apple_silicon.py

# Mac: Uses MPS automatically
# NVIDIA: Uses CUDA automatically (via 10b_cross_platform.py)
```

## What's Included

| File | Purpose |
|------|---------|
| `10b_apple_silicon.py` | Main training script (MPS-optimized) |
| `10b_cross_platform.py` | Multi-device trainer (MPS + CUDA + CPU) |
| `requirements.txt` | Dependencies |

**To run as a worker in the federated network:** Use `worker/contrib.py` in openmythos-swarm which auto-detects your device and calls the appropriate training script.

## Architecture: How Training Works

### 1. Master Publishes Task (RoundSpec)

```python
# In openmythos-swarm, master/server.py publishes:
RoundSpec(
    round_id=1,
    version="10b-mps-v1",
    config=TrainingConfig(
        seq_len=1024,
        train_loops=8,
        learning_rate=2e-4,
        target_tokens=5_000_000,
    ),
    dataset_shard="fineweb-edu/sample-10BT",
    worker_count=N,
)
```

**Master controls:**
- What model to load
- What dataset to train on  
- Training hyperparameters
- Deterministic work assignment (RNG seed)

### 2. Worker Fetches Spec

```python
# In openmythos-swarm, worker/client.py:
worker = WorkerClient("mac_studio_01")
spec = worker.fetch_round_spec(round_id=1)
```

**Worker reads:**
- Model architecture
- Dataset shard
- Training config

### 3. Worker Trains Locally

```python
# Run THIS script with config from spec
result = worker.train_locally(spec)
# Returns: final_loss, gradient_norm, delta_hash
```

### 4. Worker Submits Update

```python
# Submit signed result to master
worker.submit_results(result)
```

### 5. Master Aggregates

```python
# Master collects N submissions
# Validates & combines them
# Publishes new RoundResult + next RoundSpec
```

## Supported Devices

| Device | Status | Notes |
|--------|--------|-------|
| **Apple Silicon (M2/M3/M4)** | ✅ Tested | MPS backend, bf16, gradient checkpointing |
| **NVIDIA CUDA** | ✅ Supported | Use `10b_cross_platform.py` |
| **CPU** | ⚠️ Works | Very slow; testing only |
| **Multi-GPU (FSDP)** | 🚧 Future | Would require separate harness |

### Device Auto-Detection

```python
# 10b_cross_platform.py auto-detects:
device = get_device()  # Returns cuda, mps, or cpu

# Or force:
MYTHOS_DEVICE=cuda python 10b_cross_platform.py
```

## Mixed Contributors (Mac + NVIDIA)

The federated swarm **CAN** have mixed hardware:

### ✅ Works
- Master publishes unified `RoundSpec`
- Mac worker runs `10b_apple_silicon.py` (MPS)
- NVIDIA worker runs same script with `CUDA` auto-detect
- Both produce compatible `checkpoint.pt` files
- Master aggregates them together

### ⚠️ Requires
1. **Same model architecture** — both load `OpenMythos(cfg)`
2. **Compatible checkpoints** — both use `torch.save()` with same state_dict
3. **Deterministic dataset sharding** — RNG seed from master ensures no duplication
4. **Gradient format compatibility** — both produce bf16/fp32 deltas

### Example: Mac + NVIDIA Round

```
Round 1: Master publishes spec (seq_len=4096, loops=8)
         ├─ Mac Studio runs:   10b_apple_silicon.py (MPS)
         ├─ NVIDIA H100 runs:  10b_cross_platform.py (auto-detects CUDA)
         └─ Both submit deltas → Master aggregates
```

## Environment Variables

### Training Control

```bash
MYTHOS_SEQ_LEN=4096              # Sequence length (MPS: 4096; CUDA: 8192)
MYTHOS_MICRO_BATCH=2            # Batch size per micro-step
MYTHOS_GRAD_ACCUM=16            # Gradient accumulation steps
MYTHOS_TARGET_TOKENS=30_000_000_000  # Total training tokens
MYTHOS_TRAIN_LOOPS=8            # Recurrent loops (8 for stabilization, 24 for production)
MYTHOS_LR=2e-4                   # Learning rate
MYTHOS_WEIGHT_DECAY=0.1          # Weight decay

MYTHOS_LOG_EVERY=10              # Log metrics every N steps
MYTHOS_CKPT_EVERY=500            # Save checkpoint every N steps
MYTHOS_CKPT_DIR=checkpoints_10b  # Checkpoint directory
MYTHOS_DATASET_SUBSET=sample-10BT # FineWeb-Edu subset
```

### Device Control

```bash
MYTHOS_DEVICE=cuda              # Force CUDA (auto-detect if unset)
MYTHOS_NUM_WORKERS=0            # DataLoader workers (0 for MPS safety)
MYTHOS_DEBUG_ANOMALY=1          # Enable autograd anomaly detection
```

### Paths

```bash
MYTHOS_RUN_DIR=./runs/10b_apple_silicon  # Where logs go
```

## Performance Benchmarks

### Mac Studio M3 Ultra (512 GB)

| Setting | Throughput | Memory | Duration (5M tok) |
|---------|-----------|--------|-------------------|
| seq=1024, loops=8, accum=4 | 3.9M tok/s | 159GB | 21 min |
| seq=2048, loops=24, accum=8 | 1.5M tok/s | 287GB | 56 min |
| seq=4096 (full) | N/A | ~350GB+ | OOM risk |

### Optimization Tips

**Reduce memory:**
- Lower `MYTHOS_GRAD_ACCUM` (fewer accumulated gradients)
- Lower `MYTHOS_SEQ_LEN` (shorter sequences)
- Enable gradient checkpointing (built-in)

**Increase speed:**
- Raise `MYTHOS_MICRO_BATCH` (larger batch sizes)
- Increase `MYTHOS_NUM_WORKERS` (parallel data loading) — but 0 is safe for MPS

**For CUDA (NVIDIA):**
- Can use 8192 seq_len safely
- Larger batch sizes available
- fused kernels faster

## Integration with openmythos-swarm

This training script is designed to be called by workers in the [openmythos-swarm](https://github.com/stevescot/openmythos-swarm) federated network:

```python
# In worker/client.py
result = worker.train_locally(spec)
# Internally calls: subprocess.run(["python", "10b_apple_silicon.py", ...])
# Or directly imports and runs training loop
```

## Contributing Mixed Hardware

Want to add your NVIDIA or other accelerator?

1. Create `10b_<device>.py` (e.g., `10b_nvidia.py`)
2. Follow same interface as `10b_apple_silicon.py`:
   - Accept `RoundSpec` from stdin/env
   - Save checkpoint with same state_dict
   - Write metrics to stdout
3. Test with swarm coordinator
4. Submit PR with device config

## Checkpoints

Checkpoints are saved in `checkpoints_10b/`:

```
checkpoints_10b/
├── step_0000100.pt
├── step_0000200.pt
└── step_0000500.pt  (latest, auto-resumed)
```

**Format:**
```python
{
    "step": 500,
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "cfg": OpenMythos config,
    "vocab_size": 199998,
}
```

## Monitoring

### Logs

```bash
tail -f runs/10b_apple_silicon/train.log

# Example output
2026-04-22 10:26:41.737 | INFO | step      1/1220 | loss 10.7416 | gnorm 39.61 | lr 0.00e+00 | 3.91M tok/s
2026-04-22 10:30:33.754 | INFO | step      2/1220 | loss 13.0338 | gnorm 28.32 | lr 1.00e-07 | 3.89M tok/s
```

### Memory

**macOS:**
```bash
# Watch MPS memory
watch -n 1 'top -l1 | grep -i memory'
```

**NVIDIA:**
```bash
# Watch GPU memory
watch nvidia-smi
```

## Troubleshooting

### OOM (Out of Memory)

**On Mac:**
- Lower `MYTHOS_GRAD_ACCUM`
- Lower `MYTHOS_SEQ_LEN`
- Use `10b_cross_platform.py` for auto-tuning

**On NVIDIA:**
- Lower batch size
- Enable gradient checkpointing (add to script)

### Slow Training

- Check GPU utilization: `nvidia-smi` or Activity Monitor
- Increase micro_batch if memory available
- Reduce logging frequency (`MYTHOS_LOG_EVERY`)

### Checkpoint Load Error

- Delete corrupted checkpoint: `rm checkpoints_10b/step_*.pt`
- Script will resume from scratch

## References

- **[OpenMythos](https://github.com/open-mythos/openmythos)** — Model code
- **[openmythos-swarm](https://github.com/stevescot/openmythos-swarm)** — Federated coordinator
- **[PyTorch MPS](https://pytorch.org/docs/stable/notes/mps.html)** — Apple Silicon training
- **[PyTorch Distributed](https://pytorch.org/docs/stable/distributed.html)** — Multi-GPU (future)

## License

MIT (same as OpenMythos)

---

**Status**: Production-ready (v0.1.0)  
**Maintained**: Yes  
**Last updated**: 2026-04-22
