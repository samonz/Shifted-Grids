# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Sam Ollivier

"""Hybrid Shifted Grids — Standalone CUDA Multiple Flow Direction (MFD) Solver.

Public API:
    ShiftedGridSolver(nx, ny, edge_outlets=False)
    accumulate_mfd(dem, edge_outlets=False, rain=1.0)
"""

from __future__ import annotations

import gc
from functools import lru_cache
from pathlib import Path

import cupy as cp
import numpy as np

# ---------------------------------------------------------------------------
# CUDA Module Loading
# ---------------------------------------------------------------------------

_BLOCK = (256,)
_WIDE_CELL_THRESHOLD = 1 << 24  # 16,777,216 cells (4096 x 4096)
_CUDA_SOURCE = Path(__file__).with_name("shifted_grids.cu")


@lru_cache(maxsize=1)
def _load_cuda_module() -> cp.RawModule:
    code = _CUDA_SOURCE.read_text(encoding="utf-8")
    return cp.RawModule(code=code, options=("--std=c++14", "--fmad=false"))


# ---------------------------------------------------------------------------
# Core Solver
# ---------------------------------------------------------------------------


class ShiftedGridSolver:
    """Reusable GPU solver for Hybrid Shifted Grids MFD flow accumulation.

    Automatically selects the compact 24-bit tail queue for rasters up to
    2^24 cells (4K class) and the wide 32-bit tail queue for larger rasters (8K+).
    """

    _MAX_BATCH = 1024

    def __init__(self, nx: int, ny: int, *, edge_outlets: bool = False) -> None:
        if nx < 1 or ny < 1:
            raise ValueError("DEM dimensions must be positive.")

        self.nx = int(nx)
        self.ny = int(ny)
        self.shape = (self.ny, self.nx)
        self.n = self.nx * self.ny
        self.wide = self.n > _WIDE_CELL_THRESHOLD
        self.edge_outlets = np.int32(1 if edge_outlets else 0)

        # Quarter-tile shifts offset coordinates by up to 96 cells (3/4 of a 128x128 tile),
        # so tile counts include that extra reach along both axes.
        tile_bits = 7  # 128 x 128 tiles
        max_tile_shift = 3 << (tile_bits - 2)  # 96
        tiles_x = ((self.nx - 1 + max_tile_shift) >> tile_bits) + 1
        tiles_y = ((self.ny - 1 + max_tile_shift) >> tile_bits) + 1
        self.total_tiles = tiles_x * tiles_y

        self._route_grid = ((self.nx + 15) // 16, (self.ny + 15) // 16)
        self._grid_args = tuple(map(np.int32, (self.nx, self.ny, tiles_x, self.total_tiles)))

        # Device buffers
        self.state = cp.empty(self.n, cp.uint32)
        self.weights = cp.empty((self.n, 8), cp.float32)

        # Pad publication before and after by a 32-float-aligned apron (>= nx + 1)
        # so branchless D8 neighbor reads on top/bottom borders stay in-bounds.
        halo = ((self.nx + 32) // 32) * 32
        self._padded_pub = cp.empty(self.n + 2 * halo, cp.float32)
        self.publication = self._padded_pub[halo:-halo]
        self.drainage = self.publication.reshape(self.shape)

        # Double-buffered tile queues (2 banks x total_tiles x 128^2 entries).
        self.queue = cp.empty(2 * self.total_tiles << (2 * tile_bits), cp.uint32)
        # Metadata layout: 6 header words + 2 waiting-count banks + 3 epoch tile-list slots.
        # Only the header and waiting-count banks need zeroing before each route().
        self.meta = cp.empty(6 + 5 * self.total_tiles, cp.int32)
        self._reset = self.meta[: 6 + 2 * self.total_tiles]
        # Telemetry trace: 4096 epochs x 4 cols + peak_solved + handoff_epoch + per-block tickets.
        self.trace = cp.empty(4096 * 4 + 2 + self.total_tiles, cp.uint32)
        self._stats = cp.empty(3, cp.int32)
        self._snapshot = cp.empty(6, cp.int32)
        self._snapshot_host = np.frombuffer(
            cp.cuda.alloc_pinned_memory(self._snapshot.nbytes),
            dtype=np.int32,
            count=self._snapshot.size,
        )
        self._rain = cp.empty(1, cp.float32)
        self._capture_stream = cp.cuda.Stream(non_blocking=True)
        self._read_ready = cp.cuda.Event(disable_timing=True)
        self._epoch_graphs: dict[int, cp.cuda.Graph] = {}

        # Kernels
        module = _load_cuda_module()
        self._route_kernel = module.get_function("hybrid_route")
        self._epoch_kernel = module.get_function("hybrid_epoch")
        self._tail_kernel = module.get_function("hybrid_tail_wide" if self.wide else "hybrid_tail")
        self._snapshot_kernel = module.get_function("hybrid_snapshot")
        self._common_args = (
            self.state,
            self.weights,
            self.publication,
            self._rain,
            self.queue,
            self.meta,
            self.trace,
        )

    def route(self, z_gpu: cp.ndarray) -> None:
        """Compute MFD weights, dependency masks, and Epoch 0 source queues."""
        if z_gpu.shape != self.shape or z_gpu.dtype != cp.float32 or not z_gpu.flags.c_contiguous:
            raise ValueError("Input DEM must be a C-contiguous float32 CuPy array matching solver shape.")
        self._reset.fill(0)
        self.trace.fill(0)
        self._stats.fill(0)
        self._route_kernel(
            self._route_grid,
            _BLOCK,
            (
                z_gpu,
                self.state,
                self.weights,
                self.publication,
                self.queue,
                self.meta,
                *self._grid_args,
                self.edge_outlets,
            ),
        )

    def _submit_epochs(self, count: int, stream: cp.cuda.Stream) -> None:
        """Launch `count` sequential `hybrid_epoch` kernels via a cached CUDA Graph."""
        graph = self._epoch_graphs.get(count)
        if graph is None:
            capture = self._capture_stream
            with capture:
                capture.begin_capture()
                for _ in range(count):
                    self._epoch_kernel(
                        (self.total_tiles,),
                        _BLOCK,
                        (*self._common_args, *self._grid_args),
                        stream=capture,
                    )
                graph = self._epoch_graphs[count] = capture.end_capture()
        graph.launch(stream)

    def accumulate(self, rain: float = 1.0) -> dict:
        """Drain shifted tile queues and optional global tail until all cells are solved."""
        stream = cp.cuda.get_current_stream()
        self._rain.fill(np.float32(rain))

        batch = (self.nx >> 5) + 32
        submitted_epochs = solved = 0

        while True:
            batch = min(batch, self._MAX_BATCH, self.n - submitted_epochs)
            # Split large batches into short leading graph segments (8, 16, 32, remainder)
            # to reuse cached graphs and start GPU execution quickly.
            sent = 0
            for early in (8, 24, 56):
                if batch > early + 8:
                    self._submit_epochs(early - sent, stream)
                    sent = early
            if batch > sent:
                self._submit_epochs(batch - sent, stream)
            submitted_epochs += batch

            # Probe whether the single-block global tail should take over, then pack
            # status words and issue an async D2H copy to pinned host memory.
            self._tail_kernel(
                (1,),
                _BLOCK,
                (*self._common_args, self._stats, np.int32(submitted_epochs), *self._grid_args),
            )
            self._snapshot_kernel((1,), (32,), (self.meta, self._stats, self._snapshot))
            self._snapshot.get(stream=stream, out=self._snapshot_host, blocking=False)
            self._read_ready.record(stream)

            # Overlap host synchronization latency with a small speculative epoch batch
            # (blocks exit immediately if the solver or tail already completed).
            speculative_epochs = max(0, min(32, self.n - submitted_epochs - 1))
            if speculative_epochs:
                self._submit_epochs(speculative_epochs, stream)
                submitted_epochs += speculative_epochs

            self._read_ready.synchronize()
            done, epochs_used, error, last_epoch_solved, tail_waves, tail_ran = map(
                int, self._snapshot_host
            )
            if error:
                stream.synchronize()
                raise RuntimeError("Shifted Grids encountered a nonfinite height, weight, or accumulation.")
            if done == self.n:
                stream.synchronize()
                return {
                    "epochs": epochs_used,
                    "submitted_epochs": submitted_epochs,
                    "tail_ran": bool(tail_ran),
                    "tail_waves": tail_waves,
                }
            if done == solved or done > self.n or submitted_epochs >= self.n:
                stream.synchronize()
                raise RuntimeError(
                    f"Shifted Grids stalled at {done}/{self.n} cells after {submitted_epochs} epochs."
                )

            solved = done
            # Estimate remaining epochs from the last epoch's throughput (+30% headroom),
            # subtracting the speculative epochs already queued on the stream.
            batch = (
                max(16, int(1.3 * (self.n - solved) / last_epoch_solved) + 16)
                if last_epoch_solved
                else max(16, batch // 2)
            )
            batch = max(0, batch - speculative_epochs)

    def solve(self, z_gpu: cp.ndarray, rain: float = 1.0) -> cp.ndarray:
        """Run routing and accumulation on a GPU DEM and return the GPU drainage view."""
        self.route(z_gpu)
        self.accumulate(rain)
        return self.drainage


def _prepare_dem(dem: np.ndarray) -> np.ndarray:
    """Validate and normalize a 2-D DEM to contiguous float32."""
    arr = np.asarray(dem)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected a nonempty 2-D DEM array; got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("DEM contains NaN or infinite values.")
    # Shift by minimum elevation in source precision to preserve small relief in float32.
    offset = float(np.min(arr))
    out = np.empty(arr.shape, dtype=np.float32)
    np.subtract(arr, offset, out=out, casting="unsafe")
    return np.ascontiguousarray(out)


def accumulate_mfd(
    dem: np.ndarray,
    *,
    edge_outlets: bool = False,
    rain: float = 1.0,
) -> np.ndarray:
    """Compute Multiple Flow Direction (MFD) flow accumulation on the GPU.

    Automatically selects the standard (<= 2^24 cells, 4K class) or wide
    (> 2^24 cells, 8K+) CUDA tail kernel based on raster size.

    Parameters
    ----------
    dem : np.ndarray
        2-D elevation array (any numeric dtype, finite values).
    edge_outlets : bool, default False
        If True, raster perimeter cells act as outlets and do not route flow
        to neighbors. If False, perimeter cells route downhill along the border.
    rain : float, default 1.0
        Uniform inflow added to every cell.

    Returns
    -------
    np.ndarray
        2-D float32 flow accumulation array with the same shape as `dem`.
    """
    if not np.isfinite(rain) or rain <= 0:
        raise ValueError("rain must be a finite positive number.")
    dem_f32 = _prepare_dem(dem)
    ny, nx = dem_f32.shape
    solver = ShiftedGridSolver(nx, ny, edge_outlets=edge_outlets)
    z_gpu = cp.asarray(dem_f32)
    try:
        return solver.solve(z_gpu, rain=rain).get().copy()
    finally:
        del solver, z_gpu
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
