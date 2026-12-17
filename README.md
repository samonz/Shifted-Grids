# Shifted Grids

A standalone CUDA solver for Multiple Flow Direction (MFD) flow accumulation on Digital Elevation Models (DEMs). On an RTX 4080, it solves 8192 × 8192 (67.1M-cell) DEMs in a median 32.2 ms (2.09 billion cells/sec, routing + accumulation) across 50 test heightmaps, using exact 32-bit floating point with no external CUDA headers.

## Background

Flow accumulation computes how much water drains through each cell of a terrain heightmap. Every cell starts with a unit of rainfall (e.g. `1.0`) and passes its total downhill to lower neighbors:

- **Single Flow Direction (SFD / D8)** sends all flow to the single steepest lower neighbor. Because every cell has at most one outgoing edge, the drainage network is a tree, which works well with parallel tree contraction or pointer jumping on GPUs.
- **Multiple Flow Direction (MFD)** splits flow across all lower neighbors in proportion to slope. This gives smoother hillslope dispersion and braided channels, but turns the flow network into a general Directed Acyclic Graph (DAG).

Once the graph is a DAG instead of a tree, tree-based GPU methods no longer apply. Standard alternatives (global topological sorts on the CPU, or global Kahn wavefronts on the GPU) tend to bottleneck on memory traffic, atomic contention, or long chains of kernel launches along river channels.

Shifted Grids keeps most of the DAG traversal inside on-chip shared memory without doing a global topological sort.

## Algorithm

The solver runs in three stages (**Route**, **Shifted Tile Epochs**, and **Single-Block Tail**) built around four main techniques:

![3-Phase Hybrid Execution and Automatic Tail Handoff](assets/hybrid_handoff.svg)

### 1. Local transitive reduction

In D8 MFD, a cell can have up to 8 downhill neighbors, which naively means up to 8 atomic notifications when it finishes. Inside a 3×3 neighborhood, however, adjacent neighbors are often ordered by elevation:

- **Donor case** (`h(A) > h(B) > h(C)`): Since `A` drains into `B`, `B` cannot finish until `A` has written its flow. `C` only needs to wait on `B`; waiting on `A` is redundant.
- **Receiver case** (`h(C) > h(A) > h(B)`): `A` will notify `B` after `C` notifies `A`, so `C` does not need to notify `B` directly.

During `hybrid_route`, each cell inspects all 12 mutually adjacent D8 neighbor pairs and strips redundant synchronization bits from its `wait_mask` and `tell_mask`. All 8 MFD flow weights stay intact, so atomic traffic drops significantly without changing any floating-point values.

![Local Transitive Reduction](assets/transitive_pruning.svg)

### 2. Quarter-tile shifting

Static tile grids on GPUs run into a predictable stall: a wavefront moves fast across a tile in shared memory, then stops at the tile border waiting for global synchronization.

Shifted Grids processes active `128 × 128` tiles in parallel waves, then shifts the tile grid origin by a quarter-tile (`32` cells) every epoch on a 4-step cycle (`0 → 96 → 64 → 32`):

- Any frontier that stalled on a tile edge in epoch `e` lands 32 cells inside a tile in epoch `e + 1`, so shared-memory waves can immediately continue.
- Cross-tile notifications set an `epoch_flag` bit atomically alongside the donor bit, deferring cross-block receivers to `epoch + 1`. Publication writes are then guaranteed visible across the epoch kernel boundary without extra memory fences.

![Quarter-Tile Shifting](assets/shifted_tiling.svg)

### 3. Concurrent Gather/Tell waves and shared-memory ring buffer

Each active `128 × 128` tile is assigned to one 256-thread CUDA block, draining ready cells in local waves (up to 48 waves per visit) backed by a 256-slot shared-memory ring buffer:

- **Gather (64 threads):** For each ready cell in the current wave, reads its 8 neighbor flow values and weights (using `0.0` weights for non-donors to avoid branching), adds `rain`, and writes the cell's final accumulation.
- **Tell (192 threads):** Runs alongside Gather, notifying downhill receivers via the pruned `tell_mask`. When a receiver's last donor arrives, it is queued into the shared-memory ring buffer for the next wave, or deferred to the next epoch if it crosses a tile border.
- **One barrier per wave:** Because receivers unlocked by Tell are not read until the next wave, Gather and Tell can overlap without a barrier between them. A single `__syncthreads()` at the end of each wave (paired with ping-pong wave counters) makes all Gather writes visible before the next wave starts.
- **Breadth-Limited Frontier Splitting (BLFS):** With 192 Tell threads and 4 partitions per cell, one full Tell pass handles 48 cells (which also fits in a single 64-thread Gather pass). When `49–96` cells are sitting in the queue, draining them all at once forces a half-empty second Tell pass (e.g. 48 + 12 cells) and pushes more unlocked cells into the queue at once. Instead, BLFS caps the wave at 48 cells and leaves the rest (at most 48) in the ring buffer to merge with whatever unlocks next wave. Keeping the cutoff at 96 means those leftovers are always cleared on the very next wave, so ring reads never span more than two wave generations in the 256-slot buffer. In practice, this wipes out 83%–98.5% of extra critical-path Tell passes, trims critical-path Gather passes by 4%–9%, and shaves 5.3%–9.2% off total solve time at 2048²–4096².

![Inside a 128x128 Tile: Concurrent Gather/Tell Wave Loop](assets/wave_execution.svg)

### 4. CUDA Graphs and automatic tail handoff

- **CUDA Graphs:** Epochs replay via cached CUDA Graphs with per-block monotonic epoch tickets (`trace`), cutting out host launch latency.
- **Single-block tail (`hybrid_tail` / `hybrid_tail_wide`):** Once 95%+ of the DEM is solved, the remaining frontier shrinks to a few long flow paths where launching a multi-block grid is mostly overhead. An analytical cost check watches for active tiles `≤ 1024`, epoch throughput below 25% of peak, and multi-block pass cost exceeding single-block pass cost. When those trigger, the remaining frontier is handed off to a single-block global Kahn solver that finishes the DAG without another kernel launch.

If you want to read the core algorithm without inline PTX, ring buffers, or CUDA Graphs, start with [`simplified_shifted_grids.cu`](simplified_shifted_grids.cu). It is a standalone reference kernel implementing transitive reduction, quarter-tile shifting, and the tail handoff.

## Benchmarks

### Related approaches

| Approach | Examples | Notes / Trade-offs |
| :--- | :--- | :--- |
| **Shifted Grids (ours)** | `shifted_grids.cu` | Transitive-reduced D8 DAG, shifting `128×128` tiles, concurrent Gather/Tell waves, automatic single-block tail. |
| **GPU Sparse Triangular Solve (SpTRSV / SpSV)** | NVIDIA cuSPARSE SpSV, YuenyeungSpTRSV (Zhang/Su et al., TPDS 2021) | Treats DAG accumulation as a sparse triangular solve. Good throughput, but lacks spatial tile locality and transitive edge pruning; cuSPARSE also needs prebuilt CSR buffers with high VRAM overhead. |
| **GPU Persistent / Wavefront MFD** | PyFastFlow (MFD), `cuda_kahn` | Global wavefront or persistent-thread DAG traversal; bottlenecked by global atomic traffic, lower cache locality, or approximation drift. |
| **Static Domain Decomposition / Coarsened DAG** | Gondhalekar (2025), Böhnlein (2025) | Fixed `32×32` or `16×16` tiles; wavefronts stall repeatedly on fixed tile borders. |
| **CPU Topological Solvers** | RichDEM, Fastscapelib, xarray-spatial, DAGGER, Landlab, WhiteboxTools | Exact C++/Rust/Cython CPU solvers; fine for small rasters, much slower on 1K–8K+ DEMs. |

### Testbed and protocol

- **Dataset:** 50 heightmaps per resolution: 25 real-world multi-scale DEMs (Alps, Himalayas, Grand Canyon, Rockies, Andes, fjords, and 0.5–1 m LiDAR tiles) and 25 synthetic terrains (smooth landforms, stream-power eroded basins, and adversarial serpentine, spiral, diagonal-ramp, and switchback DAGs), evaluated raw without pit-filling or breaching.
- **Hardware & software:** NVIDIA GeForce RTX 4080 (16 GB GDDR6X, 76 SMs, 716.8 GB/s), Driver `616.56`, CUDA `13.2`, NVRTC `--std=c++14 --fmad=false`; AMD Ryzen 7 7800X3D, 32 GB RAM, Windows 11; Python `3.12.8`, NumPy `2.5.5`, CuPy `14.2.0` (`cupy-cuda13x`), PyFastFlow `0.2.0`, Fastscapelib `0.3.0`, xarray-spatial `0.10.20`, and RichDEM.
- **Timing:** 10 warm-up runs + 50 timed runs per DEM per solver. **Pure Median** times on-device routing + accumulation via `cp.cuda.Event()` (no PCIe transfers); **E2E Median** includes H2D upload, solve, and D2H download. CPU baselines measure total routing + accumulation wall-clock time. Ratios are relative to Shifted Grids (higher = slower).

### 8192 × 8192 DEMs (67.1M cells, 50 heightmaps)

| Solver | Flow Type | Pure Median (ms) | Route / Accum (ms) | E2E Median (ms) | Throughput (Mcells/s) | vs. Shifted | Peak VRAM (MB) | Max Rel. Error | Notes |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Shifted Grids (Ours)** | **MFD** | **32.16** | **4.85 / 27.30** | **71.66** | **2,086.8** | **1.00×** | **3,494** | `0.000000` | Exact `float32` MFD (`wide` 8K+ kernel; 100% bit-exact) |
| CUDA Kahn Wavefront | MFD | 95.59 | 4.51 / 91.02 | 135.43 | 702.1 | 2.97× slower | 3,394 | `0.000000` | `[self-impl]` Global GPU Kahn wavefront (`benchmark_solvers/`) |
| PyFastFlow (Persistent MFD) | MFD | 100.43 | 4.40 / 96.08 | 185.17 | 668.2 | 3.03× slower | 8,984 | `10.712890` | `[official]` GPU MFD (no 1/√2 diag weight; `0.0293` med. rel. err) |
| YuenyeungSpTRSV (grid port) | MFD | 135.96 | 25.89 / 109.89 | 175.87 | 493.6 | 3.98× slower | 5,438 | `0.000000` | `[self-impl]` GPU SpTRSV port (Zhang/Su et al., TPDS 2021) |
| GPU Coarsened DAG (16×16) | MFD | 136.80 | 6.00 / 130.80 | 176.73 | 490.6 | 4.36× slower | 3,970 | `0.000000` | `[self-impl]` Coarsened GrowLocal port (Böhnlein et al., IPDPSW 2025) |
| GPU Domain Decomp (32×32) | MFD | 416.80 | 4.55 / 412.22 | 457.57 | 161.0 | 10.77× slower | 2,882 | `0.000000` | `[self-impl]` Static 32×32 tiling port (Gondhalekar et al., PP26) |
| *PyFastFlow SFD (`pointer_jump_push`)* | *SFD* | *60.80* | *0.91 / 59.89* | *144.97* | *1,103.8* | *1.79× slower* | *7,810* | *N/A (SFD)* | *`[official]` GPU SFD (included for reference)* |
| *PyFastFlow SFD (`rake_compress`)* | *SFD* | *90.55* | *0.91 / 89.63* | *174.86* | *741.2* | *2.56× slower* | *12,522* | *N/A (SFD)* | *`[official]` GPU SFD (included for reference)* |
| *Optimized Tile-Packed SFD (`rake_compress`, ours)* | *SFD* | *20.59* | *1.12 / 19.46* | *65.11* | *3,259.8* | *0.64× (1.56× faster)* | *2,186* | *N/A (SFD)* | *Independent tile-packed SFD inspired by FastFlow (Jain et al., 2024; `benchmark_solvers/`)* |

> *Note on `[self-impl]` baselines:* YuenyeungSpTRSV, GrowLocal, and Gondhalekar et al. target general CSR sparse triangular solves (and Gondhalekar et al. has no public code) rather than 2D DEM grids. To benchmark their algorithms directly on DEM grids without CSR overhead, we wrote grid-specialized CUDA MFD ports (using the same `--fmad=false` `float32` weights and CUDA Graphs where applicable) in [`benchmark_solvers/`](benchmark_solvers/). All four match Shifted Grids with 100.00% bit-for-bit agreement.

### Scaling across resolutions (512²–8192²)

Each cell shows `pure median ms (ratio vs. Shifted Grids)` across all 50 heightmaps. CPU baselines were run at `512²–1024²`; `cuSPARSE SpSV` was run up to `4096²` (solve-only, excluding CSR construction; `3,704 MB` VRAM at 4K).

| Solver | Type | 512² (0.26M) | 1024² (1.05M) | 2048² (4.19M) | 4096² (16.8M) | 8192² (67.1M) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Shifted Grids (Ours)** | **GPU MFD** | **0.55 (1.00×)** | **1.18 (1.00×)** | **3.14 (1.00×)** | **9.27 (1.00×)** | **32.16 (1.00×)** |
| CUDA Kahn Wavefront | GPU MFD | 2.38 (4.35×) | 4.94 (3.97×) | 13.10 (3.94×) | 31.13 (3.32×) | 95.59 (2.97×) |
| PyFastFlow (Persistent MFD) | GPU MFD | 2.55 (4.67×) | 4.96 (4.04×) | 11.30 (3.44×) | 30.36 (3.17×) | 100.43 (3.03×) |
| NVIDIA cuSPARSE SpSV *(solve only)* | GPU MFD | 2.31 (4.22×) | 4.90 (4.09×) | 14.66 (4.61×) | 53.49 (5.69×) | — |
| YuenyeungSpTRSV (grid port) | GPU MFD | 3.31 (6.05×) | 7.39 (6.15×) | 17.04 (5.06×) | 42.94 (4.59×) | 135.96 (3.98×) |
| GPU Coarsened DAG (16×16) | GPU MFD | 4.22 (7.72×) | 9.99 (7.73×) | 25.72 (7.69×) | 55.67 (5.81×) | 136.80 (4.36×) |
| GPU Domain Decomp (32×32) | GPU MFD | 5.61 (10.26×) | 14.42 (11.97×) | 45.04 (13.74×) | 129.17 (12.99×) | 416.80 (10.77×) |
| *PyFastFlow SFD (`pointer_jump_push`)* | *GPU SFD* | *0.36 (0.66×)* | *0.39 (0.31×)* | *1.32 (0.39×)* | *14.12 (1.39×)* | *60.80 (1.79×)* |
| *PyFastFlow SFD (`rake_compress`)* | *GPU SFD* | *0.42 (0.77×)* | *0.69 (0.52×)* | *4.00 (1.15×)* | *20.88 (2.00×)* | *90.55 (2.56×)* |
| *Optimized Tile-Packed SFD (`rake_compress`, ours)* | *GPU SFD* | *0.19 (0.35×)* | *0.27 (0.23×)* | *1.00 (0.32×)* | *4.84 (0.52×)* | *20.59 (0.64×)* |
| RichDEM (Freeman MFD) | CPU MFD | 25.07 (45.8×) | 88.91 (68.2×) | — | — | — |
| xarray-spatial (MFD) | CPU MFD | 60.37 (110.3×) | 245.78 (191.3×) | — | — | — |
| Fastscapelib (`MultiFlowRouter`) | CPU MFD | 61.03 (111.5×) | 327.51 (250.3×) | — | — | — |

### Shifted Grids breakdown (50 heightmaps)

| Resolution | Cells | Pure Median (ms) | Min–Max (ms) | Route / Accum (ms) | E2E Median (ms) | Pure Throughput | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **512 × 512** | 0.26M | 0.55 | 0.32–1.46 | 0.05 / 0.50 | 0.82 | 479.0 Mcells/s | 18 MB |
| **1024 × 1024** | 1.05M | 1.18 | 0.66–5.18 | 0.09 / 1.09 | 1.91 | 886.4 Mcells/s | 62 MB |
| **2048 × 2048** | 4.19M | 3.14 | 1.94–15.08 | 0.30 / 2.83 | 5.73 | 1,336.2 Mcells/s | 220 MB |
| **4096 × 4096** | 16.78M | 9.27 | 7.66–43.73 | 1.20 / 8.07 | 19.10 | 1,810.8 Mcells/s | 874 MB |
| **8192 × 8192** | 67.11M | **32.16** | 25.74–94.72 | 4.85 / 27.30 | **71.66** | **2,086.8 Mcells/s** | **3,494 MB** |

### Notes and limitations

- Across `512²–8192²`, Shifted Grids is 3.0×–4.7× faster than CUDA Kahn and PyFastFlow MFD, 4.0×–6.2× faster than YuenyeungSpTRSV, 4.1×–5.7× faster than cuSPARSE SpSV (solve-only), 4.4×–7.7× faster than Coarsened DAG, and 10.3×–13.7× faster than static 32×32 Domain Decomposition.
- Almost all of the speedup comes from accumulation. At 8K, routing takes ~4.4–6.0 ms across the grid-based GPU MFD solvers (25.9 ms for YuenyeungSpTRSV), whereas accumulation takes 27.3 ms here versus 91–412 ms for the other GPU MFD solvers.
- At 4K–8K, it is also faster than PyFastFlow's GPU SFD solvers (1.39×–1.79× over `pointer_jump_push`, 2.00×–2.56× over `rake_compress`), and stays within 1.56× of the fastest SFD kernel at 8K (`32.16 ms` vs. `20.59 ms`).
- Against CPU MFD at `1024²` (`1.18 ms`), it is 68.2× faster than RichDEM (`88.9 ms`), 191.3× faster than xarray-spatial (`245.8 ms`), and 250.3× faster than Fastscapelib (`327.5 ms`).
- Output matches all four exact `--fmad=false` `float32` reference MFD solvers bit-for-bit, using 3.49 GB VRAM at 8K (2.57× less than PyFastFlow MFD, and 4.24× less than cuSPARSE SpSV at 4K).
- **Trade-offs:** `float32` only (no `float64` mode yet), no built-in pit-filling or breaching (expects raw or pre-conditioned DEMs), and one-off host calls pay ~39.5 ms of PCIe H2D + D2H overhead at 8K (`71.66 ms` end-to-end). Static 32×32 Domain Decomposition uses slightly less VRAM (`2.88 GB` vs. `3.49 GB` at 8K).

## Usage

### Requirements

- NVIDIA GPU with CUDA 12.x or 13.x
- Python 3.10+ with `numpy` and `cupy`

```bash
pip install numpy cupy-cuda12x   # or cupy-cuda13x for CUDA 13
```

*(Optional: `pip install pillow` if you want the CLI to load `.png`/`.tif` DEMs or export log-scaled `.png` flow maps.)*

### Python API

For one-off runs:

```python
import numpy as np
from shifted_grids import accumulate_mfd

# dem: any finite 2-D NumPy elevation array
acc = accumulate_mfd(dem, edge_outlets=False, rain=1.0)
```

For repeated solves at the same resolution (e.g. landscape evolution or parameter sweeps), reuse `ShiftedGridSolver` so GPU buffers and CUDA Graphs are only allocated once:

```python
import cupy as cp
from shifted_grids import ShiftedGridSolver

ny, nx = dem_f32.shape
solver = ShiftedGridSolver(nx, ny, edge_outlets=False)
z_gpu = cp.asarray(dem_f32, dtype=cp.float32)

drainage_gpu = solver.solve(z_gpu, rain=1.0)
```

- `edge_outlets=False` (default): perimeter cells route downhill along the border. Set `True` to treat perimeter cells as outlets.
- Automatically picks the compact 24-bit tail kernel for grids up to `4096 × 4096` (`≤ 2^24` cells) and the wide 32-bit tail kernel for larger grids (`8K+`).

### CLI and benchmarking

`shifted_grids_benchmark.py` includes a synthetic multi-scale DEM generator, file/folder batch support (`.npy`, `.tif`, `.tiff`, `.png`), and a comparison suite:

```bash
# 1. Quick test on a synthetic 2048x2048 DEM (saves log-scaled PNG or .npy)
python shifted_grids_benchmark.py run --size 2048 -o flow.png
python shifted_grids_benchmark.py run path/to/dem.tif -o flow.npy

# 2. CUDA Event (pure solver) + End-to-End (H2D/D2H) benchmark on 4K or 8K DEMs
python shifted_grids_benchmark.py benchmark --size 4096 --warmups 10 --trials 50
python shifted_grids_benchmark.py benchmark --size 8192 --warmups 10 --trials 50

# 3. Benchmark only our optimized tile-packed SFD (rake-compress) solver
python shifted_grids_benchmark.py benchmark-sfd --size 4096 --warmups 10 --trials 50

# 4. Benchmark against all installed baseline solvers (skips uninstalled ones)
python shifted_grids_benchmark.py benchmark-all --size 4096 --warmups 10 --trials 50
python shifted_grids_benchmark.py benchmark-all path/to/dem_folder/ --summary-out results.csv
```

### Optional external baselines

`benchmark-all` picks up any installed baseline automatically (CPU baselines are capped at `≤ 1024×1024` / `≤ 512×512` to keep runtimes reasonable):

| Solver | Backend | Install |
| :--- | :--- | :--- |
| **PyFastFlow (MFD & SFD)** | GPU (CuPy / CUDA) | `pip install pyfastflow` |
| **xarray-spatial** | GPU (Numba CUDA) / CPU | `pip install xarray-spatial` |
| **Fastscapelib** | C++ (`MultiFlowRouter`) | `conda install -c conda-forge fastscapelib` |
| **RichDEM** | C++ (`Freeman` MFD) | `pip install richdem` |
| **DAGGER** | C++ Linearized MFD DAG | `pip install daggerpy` |
| **Landlab** | Cython (`FlowDirectorMFD`) | `pip install landlab` |
| **WhiteboxTools** | Rust (`fd8_flow_accumulation`) | `pip install whitebox` |

You can also register your own solver in Python:

```python
from shifted_grids_benchmark import register_solver, benchmark_all

register_solver("my_solver", my_runner_fn, install_hint="pip install my-solver")
benchmark_all(dem)
```

## Repository layout

- [`shifted_grids.cu`](shifted_grids.cu) — Standalone CUDA kernel (NVRTC/NVCC compatible, no external headers).
- [`simplified_shifted_grids.cu`](simplified_shifted_grids.cu) — Readable reference CUDA implementation of the core algorithm.
- [`shifted_grids.py`](shifted_grids.py) — Python wrapper (`ShiftedGridSolver`, `accumulate_mfd`).
- [`shifted_grids_benchmark.py`](shifted_grids_benchmark.py) — Benchmarking suite, solver registry, synthetic DEM generator, and CLI.
- [`benchmark_solvers/`](benchmark_solvers/) — CUDA baseline ports (`cuda_kahn.cu`, `yuenyeung_sptrsv.cu`, `gpu_coarsened_dag.cu`, `gpu_domain_decomp.cu`) and our tile-packed SFD reference kernel (`optimized_sfd_rake.cu`).
- [`assets/`](assets/) — SVG diagrams of the algorithm.
- [`LICENSE`](LICENSE) — GNU Affero General Public License v3.0 (AGPL-3.0).

## References

- **Quinn et al. (1991) / Freeman (1991):** Slope-proportional Multiple Flow Direction (MFD) routing with $1/\sqrt{2}$ diagonal weighting.
- **FastFlow:** A. Jain, B. Kerbl, J. Gain, B. Finley, & G. Cordonnier, *"FastFlow: GPU Acceleration of Flow and Depression Routing for Landscape Simulation"*, Computer Graphics Forum (Pacific Graphics), 2024.
- **PyFastFlow:** GPU flow routing and accumulation — [github.com/bgailleton/pyfastflow](https://github.com/bgailleton/pyfastflow)
- **YuenyeungSpTRSV:** F. Zhang, J. Su, et al., *"YuenyeungSpTRSV: A Thread-Level and Warp-Level Fusion Synchronization-Free Sparse Triangular Solve"*, IEEE TPDS, 2021 — [github.com/JiyaSu/YuenyeungSpTRSV](https://github.com/JiyaSu/YuenyeungSpTRSV)
- **Coarsened DAG (GrowLocal):** T. Böhnlein, P. A. Papp, R. S. Steiner, & A.-J. N. Yzelman, *"Efficient Parallel Scheduling for Sparse Triangular Solvers"*, IEEE IPDPSW, 2025 (`arXiv:2503.05408`) — [github.com/Algebraic-Programming/OneStopParallel](https://github.com/Algebraic-Programming/OneStopParallel)
- **GPU Domain Decomposition:** A. Gondhalekar, K. Haugen, T. Gibson, & W.-c. Feng, *"Mapping Sparse Triangular Solves to GPUs via Fine-grained Domain Decomposition"*, SIAM PP26, 2026 (`arXiv:2508.04917`).
- **RichDEM:** R. Barnes, *"RichDEM: Terrain Analysis Software"* — [github.com/r-barnes/richdem](https://github.com/r-barnes/richdem)
- **Fastscapelib:** B. Bovy et al., *"Fastscapelib: A C++/Python library for landscape evolution modeling"* — [github.com/fastscape-lem/fastscapelib](https://github.com/fastscape-lem/fastscapelib)
- **xarray-spatial:** Makepath, *"xarray-spatial: Raster-based Spatial Analytics for Python"* — [github.com/makepath/xarray-spatial](https://github.com/makepath/xarray-spatial)
- **DAGGER / Landlab / WhiteboxTools:** [DAGGER](https://github.com/bgailleton/dagger), [Landlab](https://github.com/landlab/landlab), [WhiteboxTools](https://github.com/jblindsay/whitebox-tools).

## License

Licensed under the GNU Affero General Public License v3.0 (`AGPL-3.0-only`); see [`LICENSE`](LICENSE).

- **Academic, research, personal, and AGPLv3 open-source use:** Free under the AGPLv3.
- **Any other use cases:** Please get in touch.
