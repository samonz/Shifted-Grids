# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Sam Ollivier

"""Benchmarking suite for Hybrid Shifted Grids MFD flow accumulation.

Public API:
    benchmark_shifted_grids(dem, edge_outlets=False, rain=1.0, warmups=5, trials=30)
    benchmark_optimized_sfd(dem, edge_outlets=False, rain=1.0, warmups=5, trials=30)
    benchmark_all(dem, solvers=None, edge_outlets=False, rain=1.0, warmups=5, trials=30)
    register_solver(name, runner, install_hint="")
    make_synthetic_dem(size=2048, seed=42)
"""

from __future__ import annotations

import argparse
import csv
import gc
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Callable

import cupy as cp
import numpy as np

from shifted_grids import ShiftedGridSolver, _prepare_dem, accumulate_mfd


def _release_gpu_memory() -> None:
    """Force garbage collection and return all cached CuPy device/pinned memory to CUDA."""
    try:
        cp.cuda.get_current_stream().synchronize()
    except Exception:
        pass
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

def _gpu_free_bytes() -> int:
    """Return current free device memory in bytes."""
    free_b, _total_b = cp.cuda.runtime.memGetInfo()
    return int(free_b)


def _wake_gpu_clocks(duration_ms: float = 60.0) -> None:
    """Run brief GPU work so the device exits idle P-states before timing small grids.

    Without this, running multi-second CPU baselines between DEMs in `benchmark-all`
    lets the GPU drop to P8 idle clocks, unfairly penalizing whichever GPU solver
    runs first on small rasters (e.g., 512x512) where 5 warmups take <3 ms total.
    """
    stream = cp.cuda.get_current_stream()
    a = cp.ones(1 << 21, dtype=cp.float32)  # 8 MB
    b = cp.ones(1 << 21, dtype=cp.float32)
    t_end = perf_counter() + duration_ms / 1000.0
    while perf_counter() < t_end:
        cp.add(a, b, out=a)
    stream.synchronize()
    del a, b
    _release_gpu_memory()


# ---------------------------------------------------------------------------
# Benchmarking Data Structures & Shifted Grids Benchmark
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkResult:
    solver: str
    shape: tuple[int, int]
    # Pure Solver Time (ms): CUDA Events on device for GPU solvers; in-memory solve for CPU solvers.
    samples_ms: list[float] = field(default_factory=list)
    gpu_samples_ms: list[float] = field(default_factory=list)
    # End-to-End Pipeline Time (ms): wall-clock including H2D/D2H copies (GPU) or array prep/conversion (CPU).
    e2e_samples_ms: list[float] = field(default_factory=list)
    # Phase breakdown (ms): routing vs. accumulation (CUDA Events on GPU, wall-clock on CPU where separable).
    route_samples_ms: list[float] = field(default_factory=list)
    accum_samples_ms: list[float] = field(default_factory=list)
    peak_vram_mb: float = float("nan")
    drainage: np.ndarray | None = None
    device: str = ""
    status: str = "ok"
    note: str = ""
    max_rel_err: float = float("nan")
    med_rel_err: float = float("nan")
    max_abs_err: float = float("nan")
    exact_match_pct: float = float("nan")

    @property
    def median_ms(self) -> float:
        return float(np.median(self.samples_ms)) if self.samples_ms else float("nan")

    @property
    def iqr_ms(self) -> float:
        if not self.samples_ms:
            return float("nan")
        q25, q75 = np.percentile(self.samples_ms, [25, 75])
        return float(q75 - q25)

    @property
    def e2e_median_ms(self) -> float:
        return float(np.median(self.e2e_samples_ms)) if self.e2e_samples_ms else self.median_ms

    @property
    def e2e_iqr_ms(self) -> float:
        if not self.e2e_samples_ms:
            return self.iqr_ms
        q25, q75 = np.percentile(self.e2e_samples_ms, [25, 75])
        return float(q75 - q25)

    @property
    def route_median_ms(self) -> float:
        return float(np.median(self.route_samples_ms)) if self.route_samples_ms else float("nan")

    @property
    def accum_median_ms(self) -> float:
        return float(np.median(self.accum_samples_ms)) if self.accum_samples_ms else float("nan")

    @property
    def min_ms(self) -> float:
        return float(np.min(self.samples_ms)) if self.samples_ms else float("nan")

    @property
    def p10_ms(self) -> float:
        return float(np.percentile(self.samples_ms, 10)) if self.samples_ms else float("nan")

    @property
    def p90_ms(self) -> float:
        return float(np.percentile(self.samples_ms, 90)) if self.samples_ms else float("nan")

    @property
    def mcells_per_sec(self) -> float:
        if not self.samples_ms or self.median_ms <= 0:
            return float("nan")
        cells = self.shape[0] * self.shape[1]
        return (cells / 1e6) / (self.median_ms / 1e3)

    @property
    def e2e_mcells_per_sec(self) -> float:
        med = self.e2e_median_ms
        if not np.isfinite(med) or med <= 0:
            return float("nan")
        cells = self.shape[0] * self.shape[1]
        return (cells / 1e6) / (med / 1e3)


def benchmark_shifted_grids(
    dem: np.ndarray,
    *,
    edge_outlets: bool = False,
    rain: float = 1.0,
    warmups: int = 5,
    trials: int = 30,
    verbose: bool = True,
) -> BenchmarkResult:
    """Precisely benchmark the CUDA Shifted Grids MFD solver on a 2-D DEM.

    Measures:
      - Pure Solver Time (`samples_ms` / `gpu_samples_ms`): CUDA Event device time
        for on-device `route()` + `accumulate()`, plus separate `route_samples_ms`
        and `accum_samples_ms`.
      - End-to-End Pipeline Time (`e2e_samples_ms`): synchronized wall-clock time
        including H2D upload, `route()`, `accumulate()`, and D2H download.
      - Peak VRAM footprint (`peak_vram_mb`).
    """
    if warmups < 0 or trials < 1:
        raise ValueError("warmups must be >= 0 and trials must be >= 1.")

    dem_f32 = _prepare_dem(dem)
    ny, nx = dem_f32.shape
    device_name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()

    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()

    solver = ShiftedGridSolver(nx, ny, edge_outlets=edge_outlets)
    z_gpu = cp.asarray(dem_f32)
    stream = cp.cuda.get_current_stream()

    pure_samples: list[float] = []
    route_samples: list[float] = []
    accum_samples: list[float] = []
    e2e_samples: list[float] = []
    mode_label = "wide (8K+)" if solver.wide else "standard (<=4K)"
    peak_vram_mb = float("nan")

    try:
        # Measure Pure Solver Time (CUDA Events: route + accumulate on device)
        # and End-to-End Pipeline Time (wall-clock: H2D + route + accumulate + D2H)
        # in the same loop so both share identical GPU boost clocks and thermal state.
        drainage: np.ndarray | None = None
        for i in range(-warmups, trials):
            ev_start = cp.cuda.Event()
            ev_route = cp.cuda.Event()
            ev_end = cp.cuda.Event()

            stream.synchronize()
            t0 = perf_counter()
            z_gpu.set(dem_f32, stream=stream)
            ev_start.record(stream)
            solver.route(z_gpu)
            ev_route.record(stream)
            solver.accumulate(rain=rain)
            ev_end.record(stream)
            out_host = solver.drainage.get(stream=stream)
            stream.synchronize()
            elapsed_e2e_ms = 1000.0 * (perf_counter() - t0)

            if i >= 0:
                pure_samples.append(float(cp.cuda.get_elapsed_time(ev_start, ev_end)))
                route_samples.append(float(cp.cuda.get_elapsed_time(ev_start, ev_route)))
                accum_samples.append(float(cp.cuda.get_elapsed_time(ev_route, ev_end)))
                e2e_samples.append(elapsed_e2e_ms)
                drainage = out_host

        peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
        drainage = drainage.copy() if drainage is not None else solver.drainage.get().copy()
    finally:
        del solver, z_gpu
        _release_gpu_memory()

    result = BenchmarkResult(
        solver="shifted_grids",
        shape=(ny, nx),
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=drainage,
        device=device_name,
        note=mode_label,
    )
    if verbose:
        print(
            f"[shifted_grids | {mode_label}] {nx}x{ny} ({nx * ny:,} cells) on {device_name} "
            f"(warmups={warmups}, trials={trials})\n"
            f"  pure (CUDA) : {result.median_ms:8.3f} ms median "
            f"(IQR {result.iqr_ms:.3f}, min {result.min_ms:.3f}, P10-P90 {result.p10_ms:.3f}-{result.p90_ms:.3f} ms) "
            f"| {result.mcells_per_sec:7.1f} Mcells/s\n"
            f"    breakdown : route {result.route_median_ms:7.3f} ms + accum {result.accum_median_ms:7.3f} ms\n"
            f"  end-to-end  : {result.e2e_median_ms:8.3f} ms median "
            f"(IQR {result.e2e_iqr_ms:.3f} ms) | {result.e2e_mcells_per_sec:7.1f} Mcells/s "
            f"| VRAM ~{result.peak_vram_mb:.1f} MB"
        )
    return result


# ---------------------------------------------------------------------------
# Extensible State-of-the-Art Solver Registry (`benchmark_all`)
# ---------------------------------------------------------------------------

SolverFn = Callable[[np.ndarray, bool, float, int, int], BenchmarkResult]


@dataclass
class _SolverEntry:
    name: str
    runner: SolverFn
    install_hint: str


SOLVER_REGISTRY: dict[str, _SolverEntry] = {}


def register_solver(name: str, runner: SolverFn, *, install_hint: str = "") -> None:
    """Register an external MFD solver for inclusion in `benchmark_all`.

    `runner(dem_f32, edge_outlets, rain, warmups, trials) -> BenchmarkResult`
    """
    SOLVER_REGISTRY[name] = _SolverEntry(name=name, runner=runner, install_hint=install_hint)


def _time_cpu_solver(
    name: str,
    run_once: Callable[[], np.ndarray],
    shape: tuple[int, int],
    warmups: int,
    trials: int,
    *,
    run_e2e: Callable[[], np.ndarray] | None = None,
    run_route: Callable[[], None] | None = None,
    run_accum: Callable[[], np.ndarray] | None = None,
    note: str = "",
) -> BenchmarkResult:
    pure_samples: list[float] = []
    route_samples: list[float] = []
    accum_samples: list[float] = []
    e2e_samples: list[float] = []
    drainage: np.ndarray | None = None

    for i in range(-warmups, trials):
        if run_route is not None and run_accum is not None:
            t0 = perf_counter()
            run_route()
            t1 = perf_counter()
            drainage = run_accum()
            t2 = perf_counter()
            if i >= 0:
                route_samples.append(1000.0 * (t1 - t0))
                accum_samples.append(1000.0 * (t2 - t1))
                pure_samples.append(1000.0 * (t2 - t0))
        else:
            t0 = perf_counter()
            drainage = run_once()
            elapsed_ms = 1000.0 * (perf_counter() - t0)
            if i >= 0:
                pure_samples.append(elapsed_ms)

    if run_e2e is not None:
        for i in range(-warmups, trials):
            t0 = perf_counter()
            drainage = run_e2e()
            elapsed_ms = 1000.0 * (perf_counter() - t0)
            if i >= 0:
                e2e_samples.append(elapsed_ms)
    else:
        e2e_samples = list(pure_samples)

    return BenchmarkResult(
        solver=name,
        shape=shape,
        samples_ms=pure_samples,
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        drainage=np.asarray(drainage, dtype=np.float32) if drainage is not None else None,
        device="CPU",
        note=note,
    )


def _time_gpu_loops(
    *,
    stream: cp.cuda.Stream,
    warmups: int,
    trials: int,
    run_route: Callable[[], None] | None,
    run_accum: Callable[[], None],
    upload_h2d: Callable[[], None],
    download_d2h: Callable[[], np.ndarray],
) -> tuple[list[float], list[float], list[float], list[float], np.ndarray]:
    """Run standardized Pure Solver (CUDA Events) and End-to-End (wall-clock) GPU loops."""
    pure_samples: list[float] = []
    route_samples: list[float] = []
    accum_samples: list[float] = []
    e2e_samples: list[float] = []

    # Measure Pure Solver Time (CUDA Events on device) and End-to-End Pipeline Time
    # (wall-clock: H2D + route + accumulate + D2H) in the same loop so both share
    # identical GPU boost clocks and thermal state.
    out: np.ndarray | None = None
    for i in range(-warmups, trials):
        ev_start = cp.cuda.Event()
        ev_route = cp.cuda.Event() if run_route is not None else None
        ev_end = cp.cuda.Event()

        stream.synchronize()
        t0 = perf_counter()
        upload_h2d()
        ev_start.record(stream)
        if run_route is not None:
            run_route()
            ev_route.record(stream)  # type: ignore[union-attr]
        run_accum()
        ev_end.record(stream)
        out_host = download_d2h()
        stream.synchronize()
        elapsed_e2e_ms = 1000.0 * (perf_counter() - t0)

        if i >= 0:
            pure_ms = float(cp.cuda.get_elapsed_time(ev_start, ev_end))
            pure_samples.append(pure_ms)
            if ev_route is not None:
                route_samples.append(float(cp.cuda.get_elapsed_time(ev_start, ev_route)))
                accum_samples.append(float(cp.cuda.get_elapsed_time(ev_route, ev_end)))
            else:
                accum_samples.append(pure_ms)
            e2e_samples.append(elapsed_e2e_ms)
            out = out_host

    if out is None:
        out = download_d2h()
        stream.synchronize()
    return pure_samples, route_samples, accum_samples, e2e_samples, out


def _run_pyfastflow(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    from pyfastflow.core import Backend
    from pyfastflow.flow import MFDFlowProgram

    ny, nx = dem.shape
    stream = cp.cuda.get_current_stream()
    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()
    peak_vram_mb = float("nan")

    try:
        with MFDFlowProgram(Backend.from_name("cupy"), nx=nx, ny=ny, local_minima="none") as flow:
            pure_samples, route_samples, accum_samples, e2e_samples, drainage = _time_gpu_loops(
                stream=stream,
                warmups=warmups,
                trials=trials,
                run_route=flow.build_topology,
                run_accum=flow.accumulate,
                upload_h2d=lambda: flow.z.from_numpy(dem),
                download_d2h=lambda: flow.drainage.to_numpy().astype(np.float32, copy=False) * np.float32(rain),
            )
            peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
    finally:
        _release_gpu_memory()

    return BenchmarkResult(
        solver="pyfastflow",
        shape=dem.shape,
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=drainage,
        device="GPU (CuPy)",
        note="[official] PyFastFlow GPU Persistent MFD (no 1/sqrt(2) diag weight)",
    )


def _run_pyfastflow_sfd_variant(
    dem: np.ndarray,
    edge_outlets: bool,
    rain: float,
    warmups: int,
    trials: int,
    *,
    solver_name: str,
    accumulation: str,
    note: str,
) -> BenchmarkResult:
    from pyfastflow.core import Backend
    from pyfastflow.flow import SFDFlowProgram

    ny, nx = dem.shape
    stream = cp.cuda.get_current_stream()
    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()
    peak_vram_mb = float("nan")

    try:
        with SFDFlowProgram(
            Backend.from_name("cupy"), nx=nx, ny=ny, local_minima="none", accumulation=accumulation
        ) as flow:
            pure_samples, route_samples, accum_samples, e2e_samples, drainage = _time_gpu_loops(
                stream=stream,
                warmups=warmups,
                trials=trials,
                run_route=flow.route,
                run_accum=flow.accumulate,
                upload_h2d=lambda: flow.z.from_numpy(dem),
                download_d2h=lambda: flow.drainage.to_numpy().astype(np.float32, copy=False) * np.float32(rain),
            )
            peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
    finally:
        _release_gpu_memory()

    return BenchmarkResult(
        solver=solver_name,
        shape=dem.shape,
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=drainage,
        device="GPU (CuPy)",
        note=note,
    )


def _run_pyfastflow_sfd(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    return _run_pyfastflow_sfd_variant(
        dem, edge_outlets, rain, warmups, trials,
        solver_name="pyfastflow_sfd",
        accumulation="pointer_jump_push",
        note="[official] PyFastFlow GPU SFD (pointer_jump_push)",
    )


def _run_pyfastflow_sfd_rake(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    return _run_pyfastflow_sfd_variant(
        dem, edge_outlets, rain, warmups, trials,
        solver_name="pyfastflow_sfd_rake",
        accumulation="rake_compress",
        note="[official] PyFastFlow GPU SFD (rake_compress)",
    )


def _run_optimized_fastflow_sfd_rake(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    mod = _load_benchmark_cuda("optimized_sfd_rake.cu")
    if mod is None:
        return BenchmarkResult(
            solver="optimized_fastflow_sfd_rake",
            shape=dem.shape,
            status="skipped",
            note="requires benchmark_solvers/optimized_sfd_rake.cu",
        )

    ny, nx = dem.shape
    n = nx * ny
    tiles = ((nx + 15) // 16, (ny + 15) // 16)
    cells = tiles[0] * tiles[1] * 256
    stride = np.int32(tiles[0] * tiles[1] * 324)
    width = np.int32(nx)
    height = np.int32(ny)
    eo_arg = np.int32(1 if edge_outlets else 0)
    rain_arg = np.float32(rain)

    k_rec = mod.get_function("sfd_receivers")
    k_setup = mod.get_function("packed_tree_setup")
    k_rake = mod.get_function("packed_tree_rake")
    k_rake_g = mod.get_function("packed_tree_rake_guarded")
    k_out = mod.get_function("packed_tree_output")
    k_cont = mod.get_function("packed_tree_continue")

    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()
    peak_vram_mb = float("nan")
    device_name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()

    z_gpu = cp.asarray(dem)
    rec = cp.empty(n, cp.int32)
    metadata = cp.empty(cells, cp.uint32)
    donors = cp.empty(2 * int(stride), cp.int32)
    area = cp.empty(2 * cells, cp.float32)
    drainage = cp.empty((ny, nx), cp.float32)
    status = cp.empty(4, cp.int32)
    host_status = np.frombuffer(cp.cuda.alloc_pinned_memory(status.nbytes), dtype=np.int32, count=4)
    stream = cp.cuda.get_current_stream()

    try:
        def _route() -> None:
            k_rec(tiles, (256,), (z_gpu, rec, width, height, eo_arg))

        def _accum() -> None:
            k_setup(tiles, (256,), (rec, rain_arg, donors, area, metadata, status, width, height))

            planned = max(1, ((n - 1).bit_length() + 1) // 2)
            for iteration in range(planned - 1):
                k_rake(tiles, (256,), (metadata, donors, area, np.int32(iteration), stride))
            k_out(
                tiles, (256,),
                (metadata, donors, area, drainage, status, np.int32(planned - 1), width, height, stride, np.int32(0)),
            )

            resolved = False
            while True:
                stages = min(3, 63 - planned)
                for stage in range(1, stages + 1):
                    iteration = planned + stage - 2
                    k_rake_g(tiles, (256,), (metadata, donors, area, np.int32(iteration), stride, status, np.int32(stage)))
                    k_out(
                        tiles, (256,),
                        (metadata, donors, area, drainage, status, np.int32(iteration + 1), width, height, stride, np.int32(stage)),
                    )
                status.get(stream=stream, out=host_status)
                if any(int(host_status[s]) == 0 for s in range(stages + 1)):
                    resolved = True
                    break
                planned += stages
                if planned == 63:
                    break
                k_cont((1,), (1,), (status,))
            if not resolved:
                raise RuntimeError("Optimized SFD rake did not resolve the receiver forest.")

        pure_samples, route_samples, accum_samples, e2e_samples, out = _time_gpu_loops(
            stream=stream,
            warmups=warmups,
            trials=trials,
            run_route=_route,
            run_accum=_accum,
            upload_h2d=lambda: z_gpu.set(dem, stream=stream),
            download_d2h=lambda: drainage.get(stream=stream),
        )
        peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
        out = out.copy()
    finally:
        del z_gpu, rec, metadata, donors, area, drainage, status, host_status
        _release_gpu_memory()

    return BenchmarkResult(
        solver="optimized_fastflow_sfd_rake",
        shape=dem.shape,
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=out,
        device=device_name,
        note="[ours] Optimized Tile-Packed SFD (rake-compress)",
    )


def benchmark_optimized_sfd(
    dem: np.ndarray,
    *,
    edge_outlets: bool = False,
    rain: float = 1.0,
    warmups: int = 5,
    trials: int = 30,
    verbose: bool = True,
) -> BenchmarkResult:
    """Precisely benchmark our Optimized Tile-Packed SFD (rake-compress) solver."""
    if warmups < 0 or trials < 1:
        raise ValueError("warmups must be >= 0 and trials must be >= 1.")

    dem_f32 = _prepare_dem(dem)
    ny, nx = dem_f32.shape
    result = _run_optimized_fastflow_sfd_rake(dem_f32, edge_outlets, rain, warmups, trials)
    if result.status != "ok":
        raise RuntimeError(f"Optimized SFD benchmark could not run ({result.status}: {result.note})")

    if verbose:
        print(
            f"[optimized_fastflow_sfd_rake] {nx}x{ny} ({nx * ny:,} cells) on {result.device} "
            f"(warmups={warmups}, trials={trials})\n"
            f"  pure (CUDA) : {result.median_ms:8.3f} ms median "
            f"(IQR {result.iqr_ms:.3f}, min {result.min_ms:.3f}, P10-P90 {result.p10_ms:.3f}-{result.p90_ms:.3f} ms) "
            f"| {result.mcells_per_sec:7.1f} Mcells/s\n"
            f"    breakdown : route {result.route_median_ms:7.3f} ms + accum {result.accum_median_ms:7.3f} ms\n"
            f"  end-to-end  : {result.e2e_median_ms:8.3f} ms median "
            f"(IQR {result.e2e_iqr_ms:.3f} ms) | {result.e2e_mcells_per_sec:7.1f} Mcells/s "
            f"| VRAM ~{result.peak_vram_mb:.1f} MB"
        )
    return result


def _run_fastscapelib(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    ny, nx = dem.shape
    if nx > 1024 or ny > 1024:
        return BenchmarkResult("fastscapelib", dem.shape, status="skipped", note="[official] capped at <= 1024x1024")
    import fastscapelib as fs

    status = fs.NodeStatus.FIXED_VALUE if edge_outlets else fs.NodeStatus.CORE
    grid = fs.RasterGrid.from_length([ny, nx], [float(ny), float(nx)], status)
    graph = fs.FlowGraph(grid, [fs.MultiFlowRouter()])
    # Fastscapelib's C++ xtensor binding expects float64; convert once for pure solver timing.
    z = dem.astype(np.float64, copy=False)

    def _route() -> None:
        graph.update_routes(z)

    def _accum() -> np.ndarray:
        return graph.accumulate(float(rain))

    def _once() -> np.ndarray:
        _route()
        return _accum()

    def _e2e() -> np.ndarray:
        z64 = dem.astype(np.float64, copy=False)
        graph.update_routes(z64)
        return graph.accumulate(float(rain)).astype(np.float32, copy=False)

    return _time_cpu_solver(
        "fastscapelib",
        _once,
        dem.shape,
        warmups,
        trials,
        run_e2e=_e2e,
        run_route=_route,
        run_accum=_accum,
        note="[official] Fastscapelib C++ MultiFlowRouter (fp64 API)",
    )


def _run_richdem(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    ny, nx = dem.shape
    if nx > 1024 or ny > 1024:
        return BenchmarkResult("richdem", dem.shape, status="skipped", note="[official] capped at <= 1024x1024")
    import richdem as rd

    # RichDEM C++ templates support float32 natively.
    dem_f32 = np.ascontiguousarray(dem, dtype=np.float32)
    rda = rd.rdarray(dem_f32, no_data=np.float32(-9999.0))
    fn = getattr(rd, "flow_accumulation", rd.FlowAccumulation)

    def _once() -> np.ndarray:
        return np.asarray(fn(rda, method="Freeman", exponent=1.0), dtype=np.float32) * np.float32(rain)

    def _e2e() -> np.ndarray:
        arr = rd.rdarray(np.ascontiguousarray(dem, dtype=np.float32), no_data=np.float32(-9999.0))
        return np.asarray(fn(arr, method="Freeman", exponent=1.0), dtype=np.float32) * np.float32(rain)

    return _time_cpu_solver(
        "richdem",
        _once,
        dem.shape,
        warmups,
        trials,
        run_e2e=_e2e,
        note="[official] RichDEM C++ Freeman MFD (fp32, p=1)",
    )


def _run_dagger(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    ny, nx = dem.shape
    if nx > 1024 or ny > 1024:
        return BenchmarkResult("dagger", dem.shape, status="skipped", note="[official] capped at <= 1024x1024")
    try:
        import dagger as dg
    except ImportError:
        import daggerpy as dg  # type: ignore[no-redef]

    # DAGGER C++ bindings require float64 arrays.
    z = np.ascontiguousarray(dem, dtype=np.float64)
    z_flat = z.ravel()
    conn = dg.D8N(nx, ny, 1.0, 1.0, 0.0, 0.0)
    conn.set_default_boundaries("4edges")
    graph = dg.graph(conn)
    weights_box: list[object] = [None]

    def _route() -> None:
        conn.update_links_from_topo(z_flat)
        graph.compute_graph(z_flat, True, False)
        weights_box[0] = conn.get_link_weights(conn.get_links_gradient(z_flat, 0.0), 1.0)

    def _accum() -> np.ndarray:
        return np.asarray(
            graph.accumulate_constant_downstream_MFD(weights_box[0], float(rain)), dtype=np.float32
        ).reshape(ny, nx)

    def _once() -> np.ndarray:
        _route()
        return _accum()

    def _e2e() -> np.ndarray:
        zf = np.ascontiguousarray(dem, dtype=np.float64).ravel()
        conn.update_links_from_topo(zf)
        graph.compute_graph(zf, True, False)
        w = conn.get_link_weights(conn.get_links_gradient(zf, 0.0), 1.0)
        return np.asarray(
            graph.accumulate_constant_downstream_MFD(w, float(rain)), dtype=np.float32
        ).reshape(ny, nx)

    return _time_cpu_solver(
        "dagger",
        _once,
        dem.shape,
        warmups,
        trials,
        run_e2e=_e2e,
        run_route=_route,
        run_accum=_accum,
        note="[official] DAGGER C++ Linearized MFD DAG (fp64 API)",
    )


def _run_landlab(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    ny, nx = dem.shape
    if nx > 512 or ny > 512:
        return BenchmarkResult(
            solver="landlab",
            shape=dem.shape,
            status="skipped",
            note="[official] capped at <= 512x512",
        )
    from landlab import RasterModelGrid
    from landlab.components import FlowAccumulator

    # Landlab's Cython FlowDirectorMFD operates on float64 grid fields internally.
    grid = RasterModelGrid((ny, nx), xy_spacing=1.0)
    grid.add_field("topographic__elevation", dem.astype(np.float64).ravel(), at="node", clobber=True)
    fa = FlowAccumulator(grid, flow_director="FlowDirectorMFD", diagonals=True)

    def _once() -> np.ndarray:
        fa.run_one_step()
        return grid.at_node["drainage_area"].reshape(ny, nx)

    def _e2e() -> np.ndarray:
        grid.at_node["topographic__elevation"][:] = dem.astype(np.float64).ravel()
        fa.run_one_step()
        return grid.at_node["drainage_area"].reshape(ny, nx).astype(np.float32) * np.float32(rain)

    return _time_cpu_solver(
        "landlab",
        _once,
        dem.shape,
        warmups,
        trials,
        run_e2e=_e2e,
        note="[official] Landlab Cython FlowDirectorMFD (fp64 API)",
    )


def _run_whitebox(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    ny, nx = dem.shape
    if nx > 1024 or ny > 1024:
        return BenchmarkResult("whitebox", dem.shape, status="skipped", note="[official] capped at <= 1024x1024")
    import tempfile
    import whitebox
    from PIL import Image

    wbt = whitebox.WhiteboxTools()
    wbt.set_verbose_mode(False)

    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "dem.tif"
        out_path = Path(tmp) / "acc.tif"
        Image.fromarray(np.ascontiguousarray(dem, dtype=np.float32)).save(in_path)

        samples: list[float] = []
        e2e_samples: list[float] = []
        for i in range(-warmups, trials):
            t0 = perf_counter()
            wbt.fd8_flow_accumulation(str(in_path), str(out_path), out_type="cells", exponent=1.0)
            elapsed_ms = 1000.0 * (perf_counter() - t0)
            if i >= 0:
                samples.append(elapsed_ms)

        out: np.ndarray | None = None
        for i in range(-warmups, trials):
            t0 = perf_counter()
            Image.fromarray(np.ascontiguousarray(dem, dtype=np.float32)).save(in_path)
            wbt.fd8_flow_accumulation(str(in_path), str(out_path), out_type="cells", exponent=1.0)
            out = np.asarray(Image.open(out_path), dtype=np.float32) * np.float32(rain)
            elapsed_ms = 1000.0 * (perf_counter() - t0)
            if i >= 0:
                e2e_samples.append(elapsed_ms)

        if out is None:
            out = np.asarray(Image.open(out_path), dtype=np.float32) * np.float32(rain)

    return BenchmarkResult(
        solver="whitebox",
        shape=dem.shape,
        samples_ms=samples,
        e2e_samples_ms=e2e_samples,
        drainage=out,
        device="CPU",
        note="[official] WhiteboxTools Rust FD8 (fp32, GeoTIFF I/O)",
    )


def _run_cusparse_spsv(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    from cupyx.scipy import sparse as csp
    from cupyx.scipy.sparse.linalg import spsolve_triangular

    ny, nx = dem.shape
    n = nx * ny
    if nx > 4096 or ny > 4096:
        return BenchmarkResult(
            "cusparse_spsv",
            dem.shape,
            status="skipped",
            note="[official] capped at <= 4096x4096",
        )
    stream = cp.cuda.get_current_stream()
    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()
    peak_vram_mb = float("nan")

    # Build MFD incoming weights using our own route kernel, then assemble lower-triangular
    # CSR matrix L = I - W in descending-elevation topological order for cuSPARSE SpSV.
    solver = z_gpu = L = b = x_sorted = drainage = order = None
    try:
        solver = ShiftedGridSolver(nx, ny, edge_outlets=edge_outlets)
        z_gpu = cp.asarray(dem)
        solver.route(z_gpu)
        w = solver.weights  # (n, 8) incoming weights from neighbors

        order = cp.argsort(-z_gpu.ravel()).astype(cp.int32)
        inv_order = cp.empty(n, dtype=cp.int32)
        inv_order[order] = cp.arange(n, dtype=cp.int32)

        offsets = cp.asarray([-nx - 1, -nx, -nx + 1, -1, 1, nx - 1, nx, nx + 1], dtype=cp.int32)
        cells = cp.arange(n, dtype=cp.int32)
        rows_list = [inv_order]
        cols_list = [inv_order]
        vals_list = [cp.ones(n, dtype=cp.float32)]
        for d in range(8):
            wd = w[:, d]
            mask = wd > 0.0
            if bool(cp.any(mask)):
                dst = cells[mask]
                src = dst + offsets[d]
                rows_list.append(inv_order[dst])
                cols_list.append(inv_order[src])
                vals_list.append(-wd[mask])

        L = csp.coo_matrix(
            (cp.concatenate(vals_list), (cp.concatenate(rows_list), cp.concatenate(cols_list))),
            shape=(n, n),
            dtype=cp.float32,
        ).tocsr()
        del w, inv_order, offsets, cells, rows_list, cols_list, vals_list, solver, z_gpu
        solver = z_gpu = None
        _release_gpu_memory()

        b_host = np.full(n, np.float32(rain), dtype=np.float32)
        b = cp.asarray(b_host)
        drainage = cp.empty(n, dtype=cp.float32)
        x_box: list[cp.ndarray | None] = [None]

        def _solve() -> None:
            x_box[0] = spsolve_triangular(L, b, lower=True, unit_diagonal=True)

        def _download() -> np.ndarray:
            drainage[order] = x_box[0]
            return drainage.reshape(ny, nx).get(stream=stream)

        pure_samples, route_samples, accum_samples, e2e_samples, out = _time_gpu_loops(
            stream=stream,
            warmups=warmups,
            trials=trials,
            run_route=None,
            run_accum=_solve,
            upload_h2d=lambda: b.set(b_host, stream=stream),
            download_d2h=_download,
        )
        peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
        out = out.copy()
    finally:
        del solver, z_gpu, L, b, x_sorted, drainage, order
        _release_gpu_memory()

    return BenchmarkResult(
        solver="cusparse_spsv",
        shape=dem.shape,
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=out,
        device="GPU (cuSPARSE)",
        note="[official] NVIDIA cuSPARSE SpSV (solve only, CSR prebuilt)",
    )


_BENCHMARK_SOLVERS_DIR = Path(__file__).with_name("benchmark_solvers")


@lru_cache(maxsize=8)
def _load_benchmark_cuda(filename: str) -> cp.RawModule | None:
    path = _BENCHMARK_SOLVERS_DIR / filename
    if not path.is_file():
        return None
    code = path.read_text(encoding="utf-8")
    return cp.RawModule(code=code, options=("--std=c++14", "--fmad=false"))


def _run_yuenyeung_sptrsv(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    mod = _load_benchmark_cuda("yuenyeung_sptrsv.cu")
    if mod is None:
        return BenchmarkResult(
            solver="yuenyeung_sptrsv",
            shape=dem.shape,
            status="skipped",
            note="requires benchmark_solvers/yuenyeung_sptrsv.cu",
        )

    ny, nx = dem.shape
    n = nx * ny
    chunk = 32
    border = 10  # YuenyeungSpTRSV authors' default fusion threshold
    warps_per_block = 32
    threads = warps_per_block * 32

    k_route = mod.get_function("yy_route")
    k_solve = mod.get_function("yy_solve")

    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()
    peak_vram_mb = float("nan")

    z_gpu = cp.asarray(dem)
    weights = cp.empty((n, 8), cp.float32)
    publication = cp.empty(n, cp.uint32)
    entries = cp.empty(n, cp.int32)
    meta = cp.zeros(2, cp.int32)
    host_meta = np.frombuffer(cp.cuda.alloc_pinned_memory(meta.nbytes), dtype=np.int32, count=2)

    chunks = (n + chunk - 1) // chunk
    chunk_rows_np = np.full(chunks, chunk, np.int32)
    chunk_rows_np[-1] = n - chunk * (chunks - 1)
    chunk_rows = cp.asarray(chunk_rows_np)
    first_rows = cp.arange(0, n, chunk, dtype=cp.int32)
    pad = (-n) % chunk
    route_grid = ((nx + 15) // 16, (ny + 15) // 16)
    stream = cp.cuda.get_current_stream()

    state: dict[str, object] = {"order": None, "warp_num": None, "slots": 0}
    try:
        def _route() -> None:
            meta.fill(0)
            k_route(
                route_grid, (256,),
                (z_gpu, weights, publication, entries, meta[1:2],
                 np.int32(nx), np.int32(ny), np.int32(1 if edge_outlets else 0)),
            )
            order = cp.argsort(-z_gpu.ravel()).astype(cp.int32)
            ordered_entries = entries[order]
            sums = cp.pad(ordered_entries, (0, pad)).reshape(-1, chunk).sum(axis=1)
            warp = sums >= border * chunk_rows
            starts = cp.repeat(warp, chunk)[:n]
            starts[first_rows] = True
            first = cp.flatnonzero(starts).astype(cp.int32)
            state["order"] = order
            state["warp_num"] = cp.concatenate([first, cp.asarray([n], cp.int32)])
            state["slots"] = int(first.size)

        def _accum() -> None:
            slots = int(state["slots"])  # type: ignore[arg-type]
            blocks = ((slots * 32 + threads - 1) // threads,)
            k_solve(
                blocks, (threads,),
                (state["warp_num"], np.int32(slots), state["order"], weights, publication,
                 np.float32(rain), meta[0:1], meta[1:2], np.int32(nx)),
            )
            meta.get(stream=stream, out=host_meta)
            err = int(host_meta[1])
            if err & 4:
                raise RuntimeError("YuenyeungSpTRSV gave up waiting on a donor.")
            if err & 2:
                raise RuntimeError("YuenyeungSpTRSV encountered a nonfinite value.")

        pure_samples, route_samples, accum_samples, e2e_samples, out = _time_gpu_loops(
            stream=stream,
            warmups=warmups,
            trials=trials,
            run_route=_route,
            run_accum=_accum,
            upload_h2d=lambda: z_gpu.set(dem, stream=stream),
            download_d2h=lambda: publication.view(cp.float32).reshape(ny, nx).get(stream=stream),
        )
        peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
        out = out.copy()
    finally:
        state.clear()
        del z_gpu, weights, publication, entries, meta, host_meta, chunk_rows, first_rows
        _release_gpu_memory()

    return BenchmarkResult(
        solver="yuenyeung_sptrsv",
        shape=dem.shape,
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=out,
        device="GPU (CUDA)",
        note="[self-impl] YuenyeungSpTRSV grid port (Zhang/Su et al., TPDS 2021)",
    )


def _run_cuda_kahn(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    mod = _load_benchmark_cuda("cuda_kahn.cu")
    if mod is None:
        return BenchmarkResult(
            solver="cuda_kahn",
            shape=dem.shape,
            status="skipped",
            note="requires benchmark_solvers/cuda_kahn.cu",
        )
    ny, nx = dem.shape
    n = nx * ny
    k_route = mod.get_function("kahn_route")
    k_step = mod.get_function("kahn_step")

    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()
    peak_vram_mb = float("nan")

    z_gpu = cp.asarray(dem)
    weights = cp.empty((n, 8), cp.float32)
    in_deg = cp.empty(n, cp.int32)
    recv_mask = cp.empty(n, cp.uint8)
    acc = cp.empty(n, cp.float32)
    q0 = cp.empty(n, cp.int32)
    q1 = cp.empty(n, cp.int32)
    lens = cp.empty(3, cp.int32)
    host_len = np.frombuffer(cp.cuda.alloc_pinned_memory(4), dtype=np.int32, count=1)
    stream = cp.cuda.get_current_stream()
    capture_stream = cp.cuda.Stream(non_blocking=True)

    route_grid = ((nx + 15) // 16, (ny + 15) // 16)
    sm_count = int(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"])
    solve_grid = (min((n + 255) // 256, max(sm_count * 4, 1)),)
    batch_levels = 24  # multiple of lcm(2, 3) = 6
    graph = None
    try:
        with capture_stream:
            capture_stream.begin_capture()
            cq, nq = q0, q1
            slot = 0
            for _ in range(batch_levels):
                nxt_slot = (slot + 1) % 3
                rst_slot = (slot + 2) % 3
                k_step(
                    solve_grid, (256,),
                    (cq, lens[slot : slot + 1], nq, lens[nxt_slot : nxt_slot + 1],
                     lens[rst_slot : rst_slot + 1],
                     weights, in_deg, recv_mask, acc, np.int32(nx), np.float32(rain)),
                )
                cq, nq = nq, cq
                slot = nxt_slot
            graph = capture_stream.end_capture()

        def _route() -> None:
            lens.fill(0)
            k_route(
                route_grid, (256,),
                (z_gpu, weights, in_deg, recv_mask, q0, lens[0:1],
                 np.int32(nx), np.int32(ny), np.int32(1 if edge_outlets else 0)),
            )

        def _accum() -> None:
            while True:
                graph.launch(stream)  # type: ignore[union-attr]
                lens[0:1].get(stream=stream, out=host_len)
                if int(host_len[0]) == 0:
                    break

        pure_samples, route_samples, accum_samples, e2e_samples, out = _time_gpu_loops(
            stream=stream,
            warmups=warmups,
            trials=trials,
            run_route=_route,
            run_accum=_accum,
            upload_h2d=lambda: z_gpu.set(dem, stream=stream),
            download_d2h=lambda: acc.reshape(ny, nx).get(stream=stream),
        )
        peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
        out = out.copy()
    finally:
        del graph, capture_stream, host_len, z_gpu, weights, in_deg, recv_mask, acc, q0, q1, lens
        _release_gpu_memory()

    return BenchmarkResult(
        solver="cuda_kahn",
        shape=dem.shape,
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=out,
        device="GPU (CUDA)",
        note="[self-impl] GPU Kahn wavefront (halo-route + CUDA Graph)",
    )


def _run_xarray_spatial(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    import xarray as xr
    from xrspatial.hydro import flow_accumulation_mfd, flow_direction_mfd

    ny, nx = dem.shape
    stream = cp.cuda.get_current_stream()

    # Try GPU (CuPy + Numba CUDA) first; prefer float32 if supported, else fall back to float64.
    use_gpu = True
    use_f32 = True
    try:
        probe = xr.DataArray(cp.zeros((4, 4), dtype=cp.float32), dims=["y", "x"])
        flow_accumulation_mfd(flow_direction_mfd(probe))
    except Exception:
        try:
            probe = xr.DataArray(cp.zeros((4, 4), dtype=cp.float64), dims=["y", "x"])
            flow_accumulation_mfd(flow_direction_mfd(probe))
            use_f32 = False
        except Exception:
            use_gpu = False
            try:
                probe = xr.DataArray(np.zeros((4, 4), dtype=np.float32), dims=["y", "x"])
                flow_accumulation_mfd(flow_direction_mfd(probe))
                use_f32 = True
            except Exception:
                use_f32 = False

    if not use_gpu and (nx > 1024 or ny > 1024):
        return BenchmarkResult("xarray_spatial", dem.shape, status="skipped", note="CPU fallback capped at <= 1024x1024")

    prec_label = "fp32" if use_f32 else "fp64"
    np_dtype = np.float32 if use_f32 else np.float64
    cp_dtype = cp.float32 if use_f32 else cp.float64

    if use_gpu:
        _release_gpu_memory()
        free_before = _gpu_free_bytes()
        peak_vram_mb = float("nan")
        da = fdir_box = acc_box = None
        try:
            dem_cast = np.ascontiguousarray(dem, dtype=np_dtype)
            da_gpu = cp.asarray(dem_cast, dtype=cp_dtype)
            da = xr.DataArray(da_gpu, dims=["y", "x"])
            fdir_box = [None]
            acc_box = [None]

            def _route() -> None:
                fdir_box[0] = flow_direction_mfd(da)

            def _accum() -> None:
                acc_box[0] = flow_accumulation_mfd(fdir_box[0])

            pure_samples, route_samples, accum_samples, e2e_samples, out = _time_gpu_loops(
                stream=stream,
                warmups=warmups,
                trials=trials,
                run_route=_route,
                run_accum=_accum,
                upload_h2d=lambda: da_gpu.set(dem_cast, stream=stream),
                download_d2h=lambda: cp.asnumpy(acc_box[0].data).astype(np.float32, copy=False) * np.float32(rain),
            )
            peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
        finally:
            del da, fdir_box, acc_box
            _release_gpu_memory()

        return BenchmarkResult(
            solver="xarray_spatial",
            shape=dem.shape,
            samples_ms=pure_samples,
            gpu_samples_ms=list(pure_samples),
            e2e_samples_ms=e2e_samples,
            route_samples_ms=route_samples,
            accum_samples_ms=accum_samples,
            peak_vram_mb=peak_vram_mb,
            drainage=out,
            device="GPU (Numba CUDA)",
            note=f"[official] xarray-spatial MFD ({prec_label})",
        )

    da = xr.DataArray(np.ascontiguousarray(dem, dtype=np_dtype), dims=["y", "x"])
    fdir_box_cpu: list[object] = [None]

    def _route_cpu() -> None:
        fdir_box_cpu[0] = flow_direction_mfd(da)

    def _accum_cpu() -> np.ndarray:
        acc = flow_accumulation_mfd(fdir_box_cpu[0])
        return np.asarray(acc.data, dtype=np.float32) * np.float32(rain)

    def _once_cpu() -> np.ndarray:
        _route_cpu()
        return _accum_cpu()

    def _e2e_cpu() -> np.ndarray:
        d = xr.DataArray(np.ascontiguousarray(dem, dtype=np_dtype), dims=["y", "x"])
        acc = flow_accumulation_mfd(flow_direction_mfd(d))
        return np.asarray(acc.data, dtype=np.float32) * np.float32(rain)

    res = _time_cpu_solver(
        "xarray_spatial",
        _once_cpu,
        dem.shape,
        warmups,
        trials,
        run_e2e=_e2e_cpu,
        run_route=_route_cpu,
        run_accum=_accum_cpu,
        note=f"[official] xarray-spatial MFD ({prec_label})",
    )
    res.device = "CPU (Numba JIT)"
    return res


def _run_gpu_domain_decomp(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    mod = _load_benchmark_cuda("gpu_domain_decomp.cu")
    if mod is None:
        return BenchmarkResult(
            solver="gpu_domain_decomp",
            shape=dem.shape,
            status="skipped",
            note="requires benchmark_solvers/gpu_domain_decomp.cu",
        )
    ny, nx = dem.shape
    n = nx * ny
    tiles_x = (nx + 31) // 32
    tiles_y = (ny + 31) // 32
    num_tiles = tiles_x * tiles_y

    k_route = mod.get_function("dd_route")
    k_round = mod.get_function("domain_decomp_round")

    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()
    peak_vram_mb = float("nan")

    z_gpu = cp.asarray(dem)
    weights = cp.empty((n, 8), cp.float32)
    in_deg = cp.empty(n, cp.int32)
    recv_mask = cp.empty(n, cp.uint8)
    acc = cp.empty(n, cp.float32)
    tile_stamp = cp.empty(num_tiles, cp.int32)
    w0 = cp.empty(num_tiles, cp.int32)
    w1 = cp.empty(num_tiles, cp.int32)
    lens = cp.empty(3, cp.int32)
    round_ctr = cp.empty(3, cp.int32)
    host_len = np.frombuffer(cp.cuda.alloc_pinned_memory(4), dtype=np.int32, count=1)
    stream = cp.cuda.get_current_stream()
    capture_stream = cp.cuda.Stream(non_blocking=True)

    route_grid = ((nx + 15) // 16, (ny + 15) // 16)
    sm_count = int(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"])
    solve_grid = (min(num_tiles, max(sm_count * 4, 1)),)
    # Multiple of lcm(2, 3) = 6 so (w0, w1) and 3-slot ring return to slot 0 after each graph launch
    batch_rounds = 24
    graph = None
    try:
        with capture_stream:
            capture_stream.begin_capture()
            cw, nw = w0, w1
            slot = 0
            for _ in range(batch_rounds):
                nxt_slot = (slot + 1) % 3
                rst_slot = (slot + 2) % 3
                k_round(
                    solve_grid, (256,),
                    (cw, lens[slot : slot + 1], nw, lens[nxt_slot : nxt_slot + 1],
                     lens[rst_slot : rst_slot + 1], tile_stamp,
                     round_ctr[slot : slot + 1], round_ctr[nxt_slot : nxt_slot + 1],
                     weights, in_deg, recv_mask, acc,
                     np.int32(nx), np.int32(ny), np.int32(tiles_x), np.float32(rain)),
                )
                cw, nw = nw, cw
                slot = nxt_slot
            graph = capture_stream.end_capture()

        def _route() -> None:
            tile_stamp.fill(0)
            lens.fill(0)
            round_ctr[0] = 2
            k_route(
                route_grid, (256,),
                (z_gpu, weights, in_deg, recv_mask, w0, lens[0:1], tile_stamp,
                 np.int32(nx), np.int32(ny), np.int32(tiles_x), np.int32(5),
                 np.int32(1 if edge_outlets else 0)),
            )

        def _accum() -> None:
            while True:
                graph.launch(stream)  # type: ignore[union-attr]
                lens[0:1].get(stream=stream, out=host_len)
                if int(host_len[0]) == 0:
                    break

        pure_samples, route_samples, accum_samples, e2e_samples, out = _time_gpu_loops(
            stream=stream,
            warmups=warmups,
            trials=trials,
            run_route=_route,
            run_accum=_accum,
            upload_h2d=lambda: z_gpu.set(dem, stream=stream),
            download_d2h=lambda: acc.reshape(ny, nx).get(stream=stream),
        )
        peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
        out = out.copy()
    finally:
        del graph, capture_stream, host_len, z_gpu, weights, in_deg, recv_mask, acc, tile_stamp, w0, w1, lens, round_ctr
        _release_gpu_memory()

    return BenchmarkResult(
        solver="gpu_domain_decomp",
        shape=dem.shape,
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=out,
        device="GPU (CUDA)",
        note="[self-impl] Shared-Mem 32x32 Domain Decomp (Gondhalekar et al., PP26; exact rounds)",
    )


def _run_gpu_coarsened_dag(dem: np.ndarray, edge_outlets: bool, rain: float, warmups: int, trials: int) -> BenchmarkResult:
    mod = _load_benchmark_cuda("gpu_coarsened_dag.cu")
    if mod is None:
        return BenchmarkResult(
            solver="gpu_coarsened_dag",
            shape=dem.shape,
            status="skipped",
            note="requires benchmark_solvers/gpu_coarsened_dag.cu",
        )
    ny, nx = dem.shape
    n = nx * ny

    k_route = mod.get_function("gl_route")
    k_coarsen = mod.get_function("coarsen_in_funnels")
    k_step = mod.get_function("growlocal_superstep")

    _release_gpu_memory()
    _wake_gpu_clocks()
    free_before = _gpu_free_bytes()
    peak_vram_mb = float("nan")

    z_gpu = cp.asarray(dem)
    weights = cp.empty((n, 8), cp.float32)
    in_deg = cp.empty(n, cp.int32)
    recv_mask = cp.empty(n, cp.uint8)
    super_in_deg = cp.empty(n, cp.int32)
    funnel_mouth = cp.empty(n, cp.int32)
    funnel_children = cp.empty(n, cp.uint8)
    acc = cp.empty(n, cp.float32)
    w0 = cp.empty(n, cp.int32)
    w1 = cp.empty(n, cp.int32)
    lens = cp.empty(3, cp.int32)
    host_len = np.frombuffer(cp.cuda.alloc_pinned_memory(4), dtype=np.int32, count=1)
    stream = cp.cuda.get_current_stream()
    capture_stream = cp.cuda.Stream(non_blocking=True)

    route_grid = ((nx + 15) // 16, (ny + 15) // 16)
    sm_count = int(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"])
    solve_grid = (min((n + 255) // 256, max(sm_count * 4, 1)),)
    batch_steps = 12  # multiple of lcm(2, 3) = 6
    graph = None
    try:
        with capture_stream:
            capture_stream.begin_capture()
            cw, nw = w0, w1
            slot = 0
            for _ in range(batch_steps):
                nxt_slot = (slot + 1) % 3
                rst_slot = (slot + 2) % 3
                k_step(
                    solve_grid, (256,),
                    (cw, lens[slot : slot + 1], nw, lens[nxt_slot : nxt_slot + 1],
                     lens[rst_slot : rst_slot + 1],
                     weights, super_in_deg, funnel_mouth, funnel_children,
                     recv_mask, acc, np.int32(nx), np.float32(rain)),
                )
                cw, nw = nw, cw
                slot = nxt_slot
            graph = capture_stream.end_capture()

        def _route() -> None:
            lens.fill(0)
            k_route(
                route_grid, (256,),
                (z_gpu, weights, in_deg, recv_mask,
                 np.int32(nx), np.int32(ny), np.int32(1 if edge_outlets else 0)),
            )
            k_coarsen(
                route_grid, (256,),
                (in_deg, recv_mask, super_in_deg, funnel_mouth, funnel_children,
                 w0, lens[0:1], np.int32(nx), np.int32(ny)),
            )

        def _accum() -> None:
            while True:
                graph.launch(stream)  # type: ignore[union-attr]
                lens[0:1].get(stream=stream, out=host_len)
                if int(host_len[0]) == 0:
                    break

        pure_samples, route_samples, accum_samples, e2e_samples, out = _time_gpu_loops(
            stream=stream,
            warmups=warmups,
            trials=trials,
            run_route=_route,
            run_accum=_accum,
            upload_h2d=lambda: z_gpu.set(dem, stream=stream),
            download_d2h=lambda: acc.reshape(ny, nx).get(stream=stream),
        )
        peak_vram_mb = max(0.0, (free_before - _gpu_free_bytes()) / (1024.0 * 1024.0))
        out = out.copy()
    finally:
        del graph, capture_stream, host_len, z_gpu, weights, in_deg, recv_mask, super_in_deg, funnel_mouth, funnel_children, acc, w0, w1, lens
        _release_gpu_memory()

    return BenchmarkResult(
        solver="gpu_coarsened_dag",
        shape=dem.shape,
        samples_ms=pure_samples,
        gpu_samples_ms=list(pure_samples),
        e2e_samples_ms=e2e_samples,
        route_samples_ms=route_samples,
        accum_samples_ms=accum_samples,
        peak_vram_mb=peak_vram_mb,
        drainage=out,
        device="GPU (CUDA)",
        note="[self-impl] In-Funnel Coarsened GrowLocal (Bohnlein et al., IPDPS 2025; GPU port)",
    )


# Register default SOTA comparison solvers (all optional dependencies).
register_solver("gpu_domain_decomp", _run_gpu_domain_decomp, install_hint="requires benchmark_solvers/gpu_domain_decomp.cu")
register_solver("gpu_coarsened_dag", _run_gpu_coarsened_dag, install_hint="requires benchmark_solvers/gpu_coarsened_dag.cu")
register_solver("cuda_kahn", _run_cuda_kahn, install_hint="requires benchmark_solvers/cuda_kahn.cu")
register_solver("yuenyeung_sptrsv", _run_yuenyeung_sptrsv, install_hint="requires benchmark_solvers/yuenyeung_sptrsv.cu")
register_solver("pyfastflow", _run_pyfastflow, install_hint="pip install pyfastflow")
register_solver("pyfastflow_sfd", _run_pyfastflow_sfd, install_hint="pip install pyfastflow")
register_solver("pyfastflow_sfd_rake", _run_pyfastflow_sfd_rake, install_hint="pip install pyfastflow")
register_solver("optimized_fastflow_sfd_rake", _run_optimized_fastflow_sfd_rake, install_hint="requires benchmark_solvers/optimized_sfd_rake.cu")
register_solver("cusparse_spsv", _run_cusparse_spsv, install_hint="included with cupy")
register_solver("xarray_spatial", _run_xarray_spatial, install_hint="pip install xarray-spatial")
register_solver("fastscapelib", _run_fastscapelib, install_hint="conda install -c conda-forge fastscapelib")
register_solver("richdem", _run_richdem, install_hint="pip install richdem")
register_solver("dagger", _run_dagger, install_hint="pip install daggerpy  # https://github.com/bgailleton/dagger")
register_solver("landlab", _run_landlab, install_hint="pip install landlab")
register_solver("whitebox", _run_whitebox, install_hint="pip install whitebox")


def benchmark_all(
    dem: np.ndarray,
    *,
    solvers: list[str] | tuple[str, ...] | None = None,
    edge_outlets: bool = False,
    rain: float = 1.0,
    warmups: int = 5,
    trials: int = 30,
    keep_drainage: bool = True,
) -> list[BenchmarkResult]:
    """Benchmark Shifted Grids against installed state-of-the-art MFD solvers.

    Solvers that are not installed in the current environment are skipped cleanly
    with an install hint so others can opt in to whichever baselines they want.
    """
    dem_f32 = _prepare_dem(dem)
    ny, nx = dem_f32.shape

    _release_gpu_memory()
    results: list[BenchmarkResult] = []
    baseline = benchmark_shifted_grids(
        dem_f32,
        edge_outlets=edge_outlets,
        rain=rain,
        warmups=warmups,
        trials=trials,
        verbose=False,
    )
    results.append(baseline)

    # Reference flow for numerical equivalence comparison (Shifted Grids exact float32 MFD).
    ref_f32 = baseline.drainage.astype(np.float32, copy=False) if baseline.drainage is not None else None
    ref = ref_f32.astype(np.float64) if ref_f32 is not None else None
    if not keep_drainage:
        baseline.drainage = None
    if ref is not None:
        baseline.max_rel_err = 0.0
        baseline.med_rel_err = 0.0
        baseline.max_abs_err = 0.0
        baseline.exact_match_pct = 100.0

    selected = (
        [s for s in SOLVER_REGISTRY.keys() if s != "landlab"]
        if solvers is None
        else [s for s in solvers if s != "shifted_grids"]
    )
    for name in selected:
        entry = SOLVER_REGISTRY.get(name)
        if entry is None:
            results.append(BenchmarkResult(name, (ny, nx), status="unknown", note="not registered"))
            continue
        try:
            res = entry.runner(dem_f32, edge_outlets, rain, warmups, trials)
            if (
                res.status == "ok"
                and ref is not None
                and ref_f32 is not None
                and res.drainage is not None
                and res.drainage.shape == ref.shape
            ):
                # Compare internal cells only (exclude 1-cell border) so border-handling differences don't skew error.
                if ref.shape[0] > 2 and ref.shape[1] > 2:
                    r_in = ref[1:-1, 1:-1]
                    r_f32 = ref_f32[1:-1, 1:-1]
                    o_f32 = res.drainage[1:-1, 1:-1].astype(np.float32, copy=False)
                else:
                    r_in = ref
                    r_f32 = ref_f32
                    o_f32 = res.drainage.astype(np.float32, copy=False)
                o_in = o_f32.astype(np.float64)
                diff = np.abs(o_in - r_in)
                rel = diff / np.maximum(np.abs(r_in), 1.0e-6)
                res.max_rel_err = float(np.max(rel))
                res.med_rel_err = float(np.median(rel))
                res.max_abs_err = float(np.max(diff))
                res.exact_match_pct = float(np.mean(o_f32 == r_f32) * 100.0)
            if not keep_drainage:
                res.drainage = None
            results.append(res)
        except ImportError:
            results.append(
                BenchmarkResult(name, (ny, nx), status="not installed", note=entry.install_hint)
            )
        except Exception as exc:
            results.append(BenchmarkResult(name, (ny, nx), status="error", note=str(exc)))
        finally:
            _release_gpu_memory()

    del ref, ref_f32

    # Print summary table
    print(
        f"\nMFD Flow Accumulation Benchmark — {nx}x{ny} ({nx * ny:,} cells, "
        f"edge_outlets={edge_outlets}, warmups={warmups}, trials={trials})"
    )
    print(
        f"{'Solver':<20} {'Pure(ms)':>9} {'IQR':>7} {'E2E(ms)':>9} {'Route':>8} {'Accum':>8} "
        f"{'Speedup':>8} {'Mcells/s':>9} {'VRAM(MB)':>8} {'MaxRelErr':>10} {'MaxAbsErr':>10} {'Exact%':>7}  {'Status / Notes'}"
    )
    print("-" * 140)
    base_ms = baseline.median_ms
    for r in results:
        if r.status == "ok":
            speedup = f"{r.median_ms / base_ms:7.2f}x" if r.solver != "shifted_grids" else "  1.00x"
            iqr_s = f"{r.iqr_ms:7.3f}" if np.isfinite(r.iqr_ms) else f"{'--':>7}"
            e2e_s = f"{r.e2e_median_ms:9.3f}" if np.isfinite(r.e2e_median_ms) else f"{'--':>9}"
            rt_s = f"{r.route_median_ms:8.3f}" if np.isfinite(r.route_median_ms) else f"{'--':>8}"
            ac_s = f"{r.accum_median_ms:8.3f}" if np.isfinite(r.accum_median_ms) else f"{'--':>8}"
            vram_s = f"{r.peak_vram_mb:8.1f}" if np.isfinite(r.peak_vram_mb) else f"{'--':>8}"
            max_e = f"{r.max_rel_err:10.6f}" if np.isfinite(r.max_rel_err) else f"{'--':>10}"
            abs_e = f"{r.max_abs_err:10.4g}" if np.isfinite(r.max_abs_err) else f"{'--':>10}"
            ex_s = f"{r.exact_match_pct:6.2f}%" if np.isfinite(r.exact_match_pct) else f"{'--':>7}"
            print(
                f"{r.solver:<20} {r.median_ms:9.3f} {iqr_s} {e2e_s} {rt_s} {ac_s} "
                f"{speedup:>8} {r.mcells_per_sec:9.1f} {vram_s} {max_e} {abs_e} {ex_s}  {r.note} ({r.device})"
            )
        else:
            print(
                f"{r.solver:<20} {'--':>9} {'--':>7} {'--':>9} {'--':>8} {'--':>8} "
                f"{'--':>8} {'--':>9} {'--':>8} {'--':>10} {'--':>10} {'--':>7}  "
                f"[{r.status}] {r.note}"
            )

    return results


# ---------------------------------------------------------------------------
# Synthetic Terrain Generator & Minimal CLI
# ---------------------------------------------------------------------------


def make_synthetic_dem(size: int = 2048, seed: int = 42) -> np.ndarray:
    """Generate a deterministic multi-scale synthetic DEM for quick testing."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    dem = (
        100.0 * (1.0 - np.hypot(x - 0.5, y - 0.5))
        + 15.0 * np.sin(6.0 * np.pi * x) * np.cos(6.0 * np.pi * y)
        + 5.0 * np.sin(19.0 * np.pi * x + 0.7) * np.sin(17.0 * np.pi * y)
        + rng.normal(0.0, 0.5, size=(size, size)).astype(np.float32)
    )
    return np.ascontiguousarray(dem, dtype=np.float32)


_DEM_EXTENSIONS = {".npy", ".png", ".tif", ".tiff"}


def _load_dem_file(p: Path) -> np.ndarray:
    if p.suffix.lower() == ".npy":
        return np.load(p, allow_pickle=False)
    from PIL import Image

    arr = np.asarray(Image.open(p))
    return arr[..., 0] if arr.ndim == 3 else arr


def _save_flow_png(acc: np.ndarray, out: Path) -> None:
    """Save flow accumulation as a log-scaled 8-bit grayscale PNG."""
    from PIL import Image

    logged = np.log1p(np.maximum(acc, 0.0))
    hi = float(np.max(logged))
    if hi > 0.0:
        img = np.clip(logged * (255.0 / hi), 0.0, 255.0).astype(np.uint8)
    else:
        img = np.zeros(acc.shape, dtype=np.uint8)
    Image.fromarray(img, mode="L").save(out)


def _resolve_dem_inputs(path: str | None, size: int) -> list[tuple[str, Callable[[], np.ndarray]]]:
    if path is None:
        return [(f"synthetic_{size}x{size}", lambda s=size: make_synthetic_dem(s))]
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in _DEM_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"No DEM files ({', '.join(sorted(_DEM_EXTENSIONS))}) found in {p}")
        return [(f.name, lambda fp=f: _load_dem_file(fp)) for f in files]
    if not p.is_file():
        raise FileNotFoundError(f"DEM file or folder not found: {p}")
    return [(p.name, lambda fp=p: _load_dem_file(fp))]


def write_benchmark_summary(
    all_runs: list[tuple[str, list[BenchmarkResult]]],
    output_path: str | Path = "benchmark_summary.csv",
) -> Path:
    """Aggregate benchmark results across all tested DEMs, print a summary table, and save CSV."""
    by_solver: dict[str, list[tuple[BenchmarkResult, float]]] = {}
    solver_order: list[str] = []

    for _label, results in all_runs:
        base = next((r for r in results if r.solver == "shifted_grids" and r.status == "ok"), None)
        base_ms = base.median_ms if base is not None else float("nan")
        for r in results:
            if r.solver not in by_solver:
                by_solver[r.solver] = []
                solver_order.append(r.solver)
            if r.status == "ok":
                ratio = (r.median_ms / base_ms) if (np.isfinite(base_ms) and base_ms > 0) else float("nan")
                by_solver[r.solver].append((r, ratio))

    rows: list[dict[str, object]] = []
    for name in solver_order:
        entries = by_solver[name]
        if not entries:
            continue
        med_ms_list = [r.median_ms for r, _ in entries]
        iqr_ms_list = [r.iqr_ms for r, _ in entries if np.isfinite(r.iqr_ms)]
        e2e_ms_list = [r.e2e_median_ms for r, _ in entries if np.isfinite(r.e2e_median_ms)]
        e2e_iqr_list = [r.e2e_iqr_ms for r, _ in entries if np.isfinite(r.e2e_iqr_ms)]
        rt_ms_list = [r.route_median_ms for r, _ in entries if np.isfinite(r.route_median_ms)]
        ac_ms_list = [r.accum_median_ms for r, _ in entries if np.isfinite(r.accum_median_ms)]
        tput_list = [r.mcells_per_sec for r, _ in entries]
        e2e_tput_list = [r.e2e_mcells_per_sec for r, _ in entries if np.isfinite(r.e2e_mcells_per_sec)]
        vram_list = [r.peak_vram_mb for r, _ in entries if np.isfinite(r.peak_vram_mb)]
        ratios = [ratio for _, ratio in entries if np.isfinite(ratio) and ratio > 0]
        max_errs = [r.max_rel_err for r, _ in entries if np.isfinite(r.max_rel_err)]
        med_errs = [r.med_rel_err for r, _ in entries if np.isfinite(r.med_rel_err)]
        abs_errs = [r.max_abs_err for r, _ in entries if np.isfinite(r.max_abs_err)]
        exact_pcts = [r.exact_match_pct for r, _ in entries if np.isfinite(r.exact_match_pct)]

        geomean_ratio = float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan")
        median_ratio = float(np.median(ratios)) if ratios else float("nan")

        rows.append({
            "solver": name,
            "dems_tested": len(entries),
            "pure_median_ms": float(np.median(med_ms_list)),
            "pure_iqr_ms": float(np.median(iqr_ms_list)) if iqr_ms_list else float("nan"),
            "pure_min_ms": float(np.min(med_ms_list)),
            "pure_max_ms": float(np.max(med_ms_list)),
            "e2e_median_ms": float(np.median(e2e_ms_list)) if e2e_ms_list else float("nan"),
            "e2e_iqr_ms": float(np.median(e2e_iqr_list)) if e2e_iqr_list else float("nan"),
            "route_median_ms": float(np.median(rt_ms_list)) if rt_ms_list else float("nan"),
            "accum_median_ms": float(np.median(ac_ms_list)) if ac_ms_list else float("nan"),
            "median_mcells_per_sec": float(np.median(tput_list)),
            "e2e_mcells_per_sec": float(np.median(e2e_tput_list)) if e2e_tput_list else float("nan"),
            "peak_vram_mb": float(np.max(vram_list)) if vram_list else float("nan"),
            "geomean_vs_shifted": geomean_ratio,
            "median_vs_shifted": median_ratio,
            "max_rel_err": float(np.max(max_errs)) if max_errs else float("nan"),
            "median_rel_err": float(np.median(med_errs)) if med_errs else float("nan"),
            "max_abs_err": float(np.max(abs_errs)) if abs_errs else float("nan"),
            "exact_match_pct": float(np.min(exact_pcts)) if exact_pcts else float("nan"),
            "notes": entries[0][0].note,
        })

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "solver", "dems_tested",
        "pure_median_ms", "pure_iqr_ms", "pure_min_ms", "pure_max_ms",
        "e2e_median_ms", "e2e_iqr_ms", "route_median_ms", "accum_median_ms",
        "median_mcells_per_sec", "e2e_mcells_per_sec", "peak_vram_mb",
        "geomean_vs_shifted", "median_vs_shifted",
        "max_rel_err", "median_rel_err", "max_abs_err", "exact_match_pct", "notes",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            formatted = {
                k: (f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else ("" if isinstance(v, float) else v))
                for k, v in row.items()
            }
            writer.writerow(formatted)

    print(f"\n=== Aggregate Summary ({len(all_runs)} DEMs) ===")
    print(
        f"{'Solver':<22} {'N':>3} {'Pure(ms)':>9} {'IQR':>7} {'E2E(ms)':>9} "
        f"{'Mcells/s':>9} {'VRAM(MB)':>8} {'GeoMean':>8} {'MaxRelErr':>10} {'Exact%':>7}"
    )
    print("-" * 102)
    for row in rows:
        iqr_s = f"{row['pure_iqr_ms']:7.3f}" if np.isfinite(row["pure_iqr_ms"]) else f"{'--':>7}"
        e2e_s = f"{row['e2e_median_ms']:9.3f}" if np.isfinite(row["e2e_median_ms"]) else f"{'--':>9}"
        vram_s = f"{row['peak_vram_mb']:8.1f}" if np.isfinite(row["peak_vram_mb"]) else f"{'--':>8}"
        gm = f"{row['geomean_vs_shifted']:7.2f}x" if np.isfinite(row["geomean_vs_shifted"]) else f"{'--':>8}"
        me = f"{row['max_rel_err']:10.6f}" if np.isfinite(row["max_rel_err"]) else f"{'--':>10}"
        ex = f"{row['exact_match_pct']:6.2f}%" if np.isfinite(row["exact_match_pct"]) else f"{'--':>7}"
        print(
            f"{row['solver']:<22} {row['dems_tested']:>3} {row['pure_median_ms']:9.3f} "
            f"{iqr_s} {e2e_s} {row['median_mcells_per_sec']:9.1f} "
            f"{vram_s} {gm:>8} {me} {ex}"
        )
    print(f"\nSaved summary CSV to {out.resolve()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Shifted Grids CUDA MFD Flow Accumulation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, help_text in [
        ("run", "Run MFD flow accumulation and save output as .png (or .npy)"),
        ("benchmark", "Benchmark Shifted Grids precisely"),
        ("benchmark-sfd", "Benchmark our Optimized Tile-Packed SFD (rake-compress) solver only"),
        ("benchmark-all", "Benchmark Shifted Grids against installed SOTA solvers"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("dem", nargs="?", default=None, help="Path to a DEM file or folder of DEMs (default: synthetic)")
        p.add_argument("--size", type=int, default=2048, help="Synthetic DEM width/height if no file given")
        p.add_argument("--edge-outlets", action="store_true", help="Treat raster perimeter cells as outlets")
        p.add_argument("--rain", type=float, default=1.0, help="Uniform inflow per cell (default: 1.0)")
        if name == "run":
            p.add_argument("-o", "--output", default="flow_accumulation.png", help="Output .png/.npy path (or folder for batch)")
            p.add_argument(
                "--solver",
                default="shifted_grids",
                choices=["shifted_grids", *SOLVER_REGISTRY.keys()],
                help="Solver to use for flow accumulation (default: shifted_grids)",
            )
        else:
            p.add_argument("--warmups", type=int, default=5, help="Unmeasured warmup iterations before timing (default: 5)")
            p.add_argument("--trials", type=int, default=30, help="Timed iterations per solver (default: 30)")
            p.add_argument("--summary-out", default="benchmark_summary.csv", help="Output CSV path for aggregate summary")

    args = parser.parse_args()
    inputs = _resolve_dem_inputs(args.dem, args.size)
    is_batch = len(inputs) > 1 or (args.dem is not None and Path(args.dem).is_dir())
    all_runs: list[tuple[str, list[BenchmarkResult]]] = []

    for label, load_dem in inputs:
        dem = load_dem()
        if is_batch:
            print(f"\n=== {label} ({dem.shape[1]}x{dem.shape[0]}) ===")
        if args.cmd == "run":
            if args.solver == "shifted_grids":
                acc = accumulate_mfd(dem, edge_outlets=args.edge_outlets, rain=args.rain)
            else:
                entry = SOLVER_REGISTRY[args.solver]
                dem_f32 = _prepare_dem(dem)
                res = entry.runner(dem_f32, args.edge_outlets, args.rain, 0, 1)
                if res.status != "ok" or res.drainage is None:
                    raise RuntimeError(f"Solver '{args.solver}' did not produce output ({res.status}: {res.note})")
                acc = res.drainage
            out = Path(args.output)
            if is_batch:
                out.mkdir(parents=True, exist_ok=True)
                out = out / f"{Path(label).stem}_{args.solver}_flow.png"
            else:
                out.parent.mkdir(parents=True, exist_ok=True)
            if out.suffix.lower() == ".npy":
                np.save(out, acc)
                print(f"Saved {acc.shape} float32 flow accumulation ({args.solver}) to {out.resolve()}")
            else:
                if out.suffix.lower() != ".png":
                    out = out.with_suffix(".png")
                _save_flow_png(acc, out)
                print(f"Saved {acc.shape} log-scaled PNG flow accumulation ({args.solver}) to {out.resolve()}")
            del acc
        elif args.cmd == "benchmark":
            res = benchmark_shifted_grids(
                dem, edge_outlets=args.edge_outlets, rain=args.rain, warmups=args.warmups, trials=args.trials
            )
            res.drainage = None
            all_runs.append((label, [res]))
        elif args.cmd == "benchmark-sfd":
            res = benchmark_optimized_sfd(
                dem, edge_outlets=args.edge_outlets, rain=args.rain, warmups=args.warmups, trials=args.trials
            )
            res.drainage = None
            all_runs.append((label, [res]))
        elif args.cmd == "benchmark-all":
            res_list = benchmark_all(
                dem,
                edge_outlets=args.edge_outlets,
                rain=args.rain,
                warmups=args.warmups,
                trials=args.trials,
                keep_drainage=False,
            )
            all_runs.append((label, res_list))
        del dem
        _release_gpu_memory()

    if all_runs and args.cmd in ("benchmark", "benchmark-sfd", "benchmark-all"):
        write_benchmark_summary(all_runs, args.summary_out)


if __name__ == "__main__":
    main()
