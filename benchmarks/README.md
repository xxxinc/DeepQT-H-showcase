# GaN/AlN decoder benchmark

Does moving structural AO selection ahead of the fixed decoder reduce full-model compute time while preserving the training update?

## Matched setup

| Item | Setup |
| --- | --- |
| Hardware and runtime | One NVIDIA A100 80 GB PCIe, PyTorch 2.4.0 with CUDA 11.8 |
| Workload | One paired epoch, 347 training structures, 36 validation structures and 87 AdamW updates per arm |
| Controls | Same starting checkpoint and optimizer state, data split, sample order, batch size of four and numerical precision. No AMP, TF32 or accumulation. |
| Change | Native full-output decoding versus grouped decoding of structurally valid AO blocks |
| Timing window | Steady-state training and validation. Offline preparation, first-use verification and warmup, checkpoint writes, and epoch-end bookkeeping were recorded separately or excluded. |

## Read the measurements

[gan-aln-decoder.csv](gan-aln-decoder.csv) contains the timings and peak memory counters transcribed from the archived full-model benchmark record in the decoder ablation chapter. The timing rows use seconds. Peak allocated and reserved memory are PyTorch counters in bytes. Divide by 2³⁰ to convert to GiB.

| Derived metric | Calculation | Result |
| --- | --- | --- |
| Training + validation time reduction | `1 - grouped compute_seconds / native compute_seconds` | **29.11%** |
| Sampling and input share of grouped training | `grouped sample_input_seconds / grouped train_seconds` | **62.52%** |
| Increase in peak allocation | `(grouped peak_allocated_bytes - native peak_allocated_bytes) / 2^30` | **0.499 GiB** |

Sampling and input includes reads, sampling, index handling and transfers. Phase rows are selected counters from within the training window. Validation rose from 45.1 to 118.6 seconds and has no phase-level breakdown in this run. This measurement covers one paired epoch, so it gives a point comparison for this workload.

The numerical acceptance run compared predictions, loss, gradients and one AdamW update with a repeated native baseline at recorded tolerances. See the [runtime optimization discussion](../README.md#runtime-optimization) for the decoder ablations and remaining trade-offs.
