# DeepQT-H

DeepQT-H is an equivariant neural system for materials researchers who need atomic-orbital Hamiltonians from structure. It combines local graph learning with a differentiable long-range electrostatic model and moves fixed basis-dependent work out of the training loop.

| Result | Measurement scope |
| --- | --- |
| **29.1% lower training + validation compute time** | Grouped AO decoding on the full GaN/AlN model, 1,032.9 → 732.2 s in one matched A100 epoch |
| **1.76–2.01× faster hopping forward + backward** | Bond-local O(2) readout versus a global O(3) reference on three Bi₂Te₃ graph shapes |
| **14.6% lower Hamiltonian MAE on the fixed test split** | Two-center reference plus an environment correction, Bi₂Te₃ with spin–orbit coupling, one matched training seed |

[System architecture](#system-architecture) · [Network design](#network-design-and-ablations) · [Runtime optimization](#runtime-optimization) · [Configuration examples](#configuration-examples) · [Limits](#limits-and-next-steps)

## System architecture

![DeepQT-H architecture. Offline DFT preparation publishes a versioned dataset. An equivariant graph encoder feeds short-range AO decoding and long-range electrostatic projection, which combine into a Hamiltonian for training, inference and evaluation.](assets/system-architecture.svg)

**Prepare once, bind at runtime.** DFT (density functional theory) adapters normalize backend-specific input into a manifest and memory-mappable arrays. The release records geometry, reference Hamiltonian (`H`), orbital overlap (`S`), atomic-orbital (AO) layouts, masks and fixed splits. Preparation builds graph mappings and requested operators. The prepared-data path verifies required artifact identities and reuses successful checks. Run YAML selects the release, architecture, losses and checkpoint. A missing or stale prepared asset fails explicitly.

**Preserve scientific semantics across execution paths.** Training and labeled evaluation use the same AO order and declared support. The prepared format also supports unlabeled inference. Packing valid blocks keeps the original loss denominators and the error terms for omitted targets where the recipe requires them. This lets a faster execution path preserve the objective used to compare checkpoints.

**Stage supervision without changing the data interface.** T0 pretrains electrostatic sources. T1 trains Hamiltonians through a short-range baseline (SR) or a coupled short- and long-range model (LR). T2 adds one feedback step in the slab workflow. T3 warm-starts a periodic GaN/AlN model and supervises selected band energies using the reference overlap. The applicable stage depends on the material and prepared operators.

The research stack uses **PyTorch** for differentiated solves and GPU execution, **e3nn** for representation algebra, and **NumPy** arrays for memory-mapped data exchange. The fixed AO transforms and the trainable model can therefore be profiled at separate boundaries.

## Network design and ablations

### Bond-local hopping and a separate onsite readout

A nonzero bond supplies a natural axis. I use a rotation-equivariant graph encoder, rotate hopping features into a bond-aligned frame, apply an O(2)-constrained map, and rotate the result back. The O(2) map includes reflection constraints on top of axial rotations. An onsite block has zero displacement, so it keeps a separate O(3) readout without an arbitrary bond frame.

Two controlled experiments isolate different questions. On three 90-atom Bi₂Te₃ graph shapes with roughly 4.5k hopping edges, the RTX 5090 FP32 benchmark includes frame construction, rotations, readout layers, normalization and scatter. Each timing is a median of five process-level medians.

| Hopping measurement | Global O(3) reference | Bond-local O(2) | Observed change |
| --- | ---: | ---: | --- |
| Forward | 88.06–88.43 ms | 49.72–50.05 ms | 1.76–1.78× faster |
| Forward + backward | 482.36–486.76 ms | 242.71–274.48 ms | 1.76–2.01× faster |
| Peak allocated, forward + backward | 5.37–5.40 GiB | 4.40–4.43 GiB | About 18.1% lower |

- **Isolate the reflection constraint.** A separate SO(2) control restores reflection-breaking terms while holding widths and ranks fixed. The O(2) variant uses **22.65% fewer hopping parameters** and passes typed reflection checks. Setting the extra terms to zero recovers its output and shared gradients in the tested cases. Full hopping forward + backward ranges from **0.999× to 1.183×** in this control. The whole-call gain is smaller than the local gate gain.
- **Measure the scaling boundary.** At low angular order, the local path took 11.19 ms versus 11.00 ms for the global reference in one synthetic case. At higher angular order with 10,000 edges, the global reference ran out of memory in all five forward + backward processes. The local path completed all five at about 9.86 GiB peak allocated. These are operator measurements. The global and local implementations differ in factorization and low rank, and the experiment does not rank their predictive accuracy.
- **Debug numerical equivariance at module boundaries.** Layerwise rotation checks located an ordinary-rotation error at an attention grid activation and a smaller near-axis frame effect. The fix uses bandwidth-aware de-aliasing, a stable auxiliary frame that preserves the true direction, and explicit rotation state for activation-checkpoint recomputation. The typed readout and the rotation behavior of the full network have separate acceptance checks.

### Two-center reference plus environment correction

The hopping head adds a learnable two-center reference to an environment-dependent correction. The reference uses the element pair, bond length and direction. The graph branch supplies neighborhood information, allowing identical center pairs to respond to different surroundings. The fixed affine mean is added once. The two-center branch contributes zero on onsite blocks.

The Bi₂Te₃ spin–orbit coupling ablation independently retrained the model with the pair branch removed. Both arms shared the common initialization, fixed **204/38/12** structure split, **2,520-epoch** budget and validation-based selection rule. MAE is the magnitude of complex entry errors, aggregated across valid entries, before Hermitian postprocessing.

| Split and target | Pair off | Pair on | MAE reduction |
| --- | ---: | ---: | ---: |
| Validation, full Hamiltonian | 0.1862 meV | 0.1569 meV | 15.7% |
| Test, full Hamiltonian | 0.1823 meV | 0.1557 meV | 14.6% |
| Test, hopping blocks | 0.1741 meV | 0.1479 meV | 15.1% |
| Test, onsite blocks | 0.5908 meV | 0.5445 meV | 7.8% |

In 81 fixed-center perturbation probes, the pair term stayed unchanged when a third atom moved, while the environment term responded. Those probes check the designed dependency; no new DFT labels were computed. The ablation is one seed, the pair branch adds 68,038 parameters, and legacy normalization includes evaluation structures. Supervision is on the total Hamiltonian, so the learned components can share explanatory degrees of freedom.

### Long-range electrostatics with a compact learned source

The long-range head predicts radial redistribution and dipoles along with the local conditions for a split charge equilibration (SQE) solve. Charge transfer runs along bonds, preserving the required charge total within each connected component. The resulting charge, radial and dipole coefficients (QRD) define a continuous source for the electrostatic operators. The solve and field operators are differentiable.

| ZnO smoothed deformation potential MAE | Q: net charge | QR: + radial | QRD: + dipole |
| --- | ---: | ---: | ---: |
| 54 test structures, each arm's best validation checkpoint | 230.32 meV | 63.24 meV | **47.62 meV** |
| 54 validation structures, common 224-epoch budget | 229.17 meV | 62.91 meV | **49.81 meV** |
| Two thicker development structures, full potential, common 200-epoch budget | 144.55 meV | **72.43 meV** | 77.73 meV |
| Same two structures and budget, centered potential | 144.49 meV | 66.48 meV | **51.73 meV** |

The radial term gives the largest improvement in these comparisons. The dipole term improves the centered field on the thicker development structures, while QR has lower full-potential error under the same budget. The full test row uses different training lengths, so the common-budget comparisons carry the tighter control.

### Project the field with offline orbital moments

Direct three-dimensional integration weights every orbital product by the current potential. An endpoint approximation is cheap, but it misses the effect of potential curvature across finite-width onsite orbitals. The moment method prepares first- and second-order AO integrals offline. Runtime combines midpoint potential, gradient and Hessian with the overlap and those moments. This retains information about the field variation while replacing repeated grid integration with contractions.

| ZnO b40, fixed field and AO support | Onsite MAE vs grid | Strong-overlap hopping MAE vs grid | Projection forward |
| --- | ---: | ---: | ---: |
| Endpoint | 13.08 meV | 4.38 meV | 5.54 ms |
| Midpoint, first order | 11.74 meV | 1.85 meV | 22.57 ms |
| Midpoint, second order | **6.92 meV** | **1.80 meV** | 52.89 ms |
| Grid integration | Reference | Reference | 7.71 s |

In the four-thread FP64 CPU contraction benchmark, second order is about **146× faster than the grid reference** and about **9.5× slower than endpoint**. The b40 moment arrays occupy 55.93 MiB in sparse FP32 and required 36.29 s of offline moment construction in the archived run. Across six structures and both learned and DFT input fields, the curvature term consistently reduced onsite projection error. The b40 AO diagonal still has 89.22 meV MAE, showing why block-level metrics matter alongside aggregate error.

### Feed a coarse field back once

The feedback path samples the first predicted field at atomic sites and predicts increments to the source conditions. It reuses the intra-forward SQE factorization for the second solve. Zero-initialized increments give an implementation check against the parent path. In one matched ZnO continuation, onsite MAE on two thicker development structures went from 6.195 to 5.505 meV, and long-wave potential RMSE went from 61.02 to 53.60 meV. The feedback arm adds capacity. A planned control with matched local capacity and solve count is needed to attribute the gain to the global field.

## Runtime optimization

### Move structural selection ahead of the fixed AO decoder

**Profile.** A sampled GPU training-step trace attributed 53.1% of execution time to slice backward. The decoder produced a universal layout of **1,936 AO slots per edge** for GaN/AlN, while an actual element pair required only **169–324** valid slots. Selection after decoding preserved the loss support but incurred work for all slots and generated many small backward operations.

**Change the execution plan.** Offline preparation maps valid shell pairs and folds the original input and output permutations into a fixed plan. At runtime, tasks that share a Clebsch–Gordan transform use batched small matrix multiplies. Each task keeps its own coefficients. The output is packed in the original AO order. Backward initializes one global coefficient-gradient buffer and adds contributions for shared inputs. The learned coefficient head, physical precision and loss definition stay the same.

**Ablate the mechanisms.** The packed path retains complete angular-momentum blocks, including legal zero values.

| Controlled change | Workload | Observed result |
| --- | --- | --- |
| Native decode → grouped valid blocks + unified backward | 2,048-edge toy, decoder plus Hamiltonian loss, forward + backward | 450.040 → 3.790 ms. This is the combined local effect. |
| Generic autograd → one backward buffer | Same toy, both paths already grouped and masked | 4.657 → 3.790 ms and 39.848 → 20.369 MiB added decoder peak allocation |
| Grouped full output → grouped valid blocks | Separate 2,048-edge control, both with unified backward | 41.869 → 20.369 MiB added decoder peak allocation. Median time fell 4.1%, with overlapping ranges. |

In a separate 128-edge profile, recorded `slice_backward` operations fell from 1,768 to zero. Among the two grouped paths, `zero_` operations fell from nine to one after unifying backward. These are PyTorch operator counts. The added decoder peak excludes resident plans, and permutation folding was measured as part of the combined change.

### Measure the full model and check the update

![Paired A100 benchmark. Native and grouped train and validation times, with sampling, forward and backward shown separately.](assets/gan-aln-decoder-benchmark.png)

| Full GaN/AlN workload | Native | Grouped |
| --- | ---: | ---: |
| Training compute | 987.8 s | 613.6 s |
| Validation compute | 45.1 s | 118.6 s |
| **Training + validation compute** | **1,032.9 s** | **732.2 s** |
| Peak GPU allocation | 55.67 GiB | 56.17 GiB |

The [benchmark CSV](benchmarks/gan-aln-decoder.csv) and [measurement notes](benchmarks/README.md) give the source counters and calculations behind this table.

The comparison measures one epoch per path on an **A100 80 GB PCIe**, from the same checkpoint and optimizer state, with **347 training structures, 36 validation structures and 87 AdamW updates**. It excludes preparation, first-use checks, writes and epoch-end bookkeeping. Forward plus backward fell from **588.9 to 220.9 s**. The sampling and input phase stayed near 384 s and accounted for **62.5%** of the grouped training time. That phase includes reads, sampling, indexing and transfers, so its timing alone cannot identify the next bottleneck.

**Acceptance covers training behavior.** The decoder passed toy FP64 gradient and second-gradient checks and a 30-step Adam replay. Full-model acceptance compared predictions, loss, parameter gradients and an AdamW update against a repeated native baseline. Grouped parameter-gradient relative L2 differences were **5.7–6.9 × 10⁻⁶** versus **9.3 × 10⁻⁶** for the native repeat. The full-model checks passed at the recorded tolerances.

**Account for preparation and storage.** The archived setup stored about **23.6 GB** of fixed plans for 419 structures. First-use verification and warmup were timed separately. The one-epoch comparison leaves open the source of the validation slowdown and the number of epochs needed to amortize preparation.

## Configuration examples

- [SIESTA preprocessing recipe](examples/siesta-gan-aln-preprocess.example.yaml) shows how the backend, DFT export, fixed split and offline operators are selected.
- [GaN/AlN T1 long-range run input](examples/gan-aln-t1-lr.example.yaml) shows how the run pins the dataset release and starts from a T0 checkpoint.

Both are annotated configuration excerpts. Running the workflow requires the research implementation and the matching local inputs.

## Limits and next steps

- **Profile the remaining input and validation costs.** Split reads, point sampling, indexing and device transfer in the trace, then compare matched cold and warm runs. Include artifact preparation and first-use verification when reporting time to first result.
- **Repeat across workloads.** Alternate native and grouped runs across multiple epochs and test other AO layouts, spinful outputs and distributed runs. The current measurements cover the specific hardware, precision and workload described above.
- **Close the architecture controls.** Run train-only normalization and multiple seeds for Pair–Env, add the capacity-matched feedback control, and remeasure projection on the current moment assets before reporting current end-to-end throughput.

This repository is a technical showcase. It contains the architecture and benchmark summaries. The research implementation, DFT datasets, weights and raw profiling traces are kept in the private research repository.
