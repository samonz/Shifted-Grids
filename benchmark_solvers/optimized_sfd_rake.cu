// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Sam Ollivier
//
// Optimized Tile-Packed GPU SFD Rake-and-Compress Accumulator
//
// Independent CUDA implementation of GPU single-flow-direction (SFD) flow
// accumulation, heavily inspired by the FastFlow paper (A. Jain, B. Kerbl,
// J. Gain, B. Finley, & G. Cordonnier, "FastFlow: GPU Acceleration of Flow
// and Depression Routing for Landscape Simulation", Computer Graphics Forum /
// Pacific Graphics 2024; building on parallel rake-and-compress tree
// contraction, Miller & Reif, 1985), including its iteration-tagged lazy
// double-buffering scheme. Written from scratch with a 16x16 tile-packed
// memory layout, bit-packed metadata words, zero-atomic shared-memory donor
// compaction, up to 8-hop unary chain contraction per pass, and staged
// early-exit convergence.
//
// Computes D8 steepest-descent SFD receivers and accumulates flow via a
// tile-packed (16x16) immutable rake/compress pass.
//
// Tile-packed layout:
//   Cells are indexed tile-by-tile (16x16, row-major inside each tile), so a
//   tile's donor lists come from its 18x18 neighborhood (at most 324 slots).
//   Metadata word layout:
//     bits  0..3  : donor count for copy A
//     bits  4..7  : donor count for copy B
//     bit   8     : most recently written copy (0 = A, 1 = B)
//     bits  9..14 : iteration in which that copy was written
//     bits 15..23 : cell's offset inside its tile's 324-slot donor block

__constant__ int SFD_DY[8] = {-1, -1, -1,  0,  0,  1,  1,  1};
__constant__ int SFD_DX[8] = {-1,  0,  1, -1,  1, -1,  0,  1};

__device__ __forceinline__ bool sfd_edge(int x, int y, int nx, int ny) {
    return x == 0 || y == 0 || x == nx - 1 || y == ny - 1;
}

__device__ __forceinline__ int sfd_tiled(int x, int y, int tiles_x) {
    return (((y >> 4) * tiles_x + (x >> 4)) << 8) | ((y & 15) << 4) | (x & 15);
}

__device__ __forceinline__ int sfd_donor_block(int cell) {
    return (cell >> 8) * 324;
}

// Halo-cached D8 steepest-descent receiver routing (SFD).
extern "C" __global__ void __launch_bounds__(256) sfd_receivers(
    const float* __restrict__ z, int* __restrict__ rec,
    int nx, int ny, int edge_outlets
) {
    __shared__ float heights[324];
    const int bx = blockIdx.x * 16;
    const int by = blockIdx.y * 16;
    const int lane = threadIdx.x;

    for (int h = lane; h < 324; h += 256) {
        int x = bx + (h % 18) - 1;
        int y = by + (h / 18) - 1;
        heights[h] = (x >= 0 && x < nx && y >= 0 && y < ny)
                   ? z[y * nx + x]
                   : __uint_as_float(0x7F800000u); // +inf
    }
    __syncthreads();

    const int lx = lane & 15;
    const int ly = lane >> 4;
    const int x = bx + lx;
    const int y = by + ly;
    if (x >= nx || y >= ny) return;

    const int i = y * nx + x;
    int target = i;
    if (!(edge_outlets && sfd_edge(x, y, nx, ny))) {
        const int center = (ly + 1) * 18 + (lx + 1);
        const float ch = heights[center];
        const int order[8] = {3, 4, 1, 6, 0, 2, 5, 7};
        float best = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = order[k];
            int nx2 = x + SFD_DX[d];
            int ny2 = y + SFD_DY[d];
            if (nx2 < 0 || nx2 >= nx || ny2 < 0 || ny2 >= ny) continue;
            float drop = ch - heights[center + SFD_DY[d] * 18 + SFD_DX[d]];
            if (drop <= 0.0f) continue;
            float slope = (k < 4) ? drop : (drop * 0.7071067811865475f);
            if (slope > best) {
                best = slope;
                target = i + SFD_DY[d] * nx + SFD_DX[d];
            }
        }
    }
    rec[i] = target;
}

extern "C" __global__ void __launch_bounds__(256) packed_tree_setup(
    const int* __restrict__ rec, float rain,
    int* __restrict__ donors, float* __restrict__ area,
    unsigned int* __restrict__ metadata, int* __restrict__ status,
    int nx, int ny
) {
    __shared__ signed char offsets[324];
    __shared__ unsigned int warp_counts[8];
    const int lane = threadIdx.x;
    const int bx = blockIdx.x * 16;
    const int by = blockIdx.y * 16;

    if (bx == 0 && by == 0 && lane < 4) status[lane] = 0;
    for (int h = lane; h < 324; h += 256) {
        int x = bx + (h % 18) - 1;
        int y = by + (h / 18) - 1;
        signed char direction = -1;
        if (x >= 0 && x < nx && y >= 0 && y < ny) {
            int i = y * nx + x;
            int target = rec[i];
            if (target != i && target >= 0 && target < nx * ny) {
                int delta = target - i;
                int row = (nx < 3) ? (target / nx - y) : (delta < -1 ? -1 : (delta > 1 ? 1 : 0));
                int col = (nx < 3) ? (target % nx - x) : (delta - row * nx);
                if (row >= -1 && row <= 1 && col >= -1 && col <= 1 && x + col >= 0 && x + col < nx) {
                    direction = (signed char)((row + 1) * 3 + col + 1);
                }
            }
        }
        offsets[h] = direction;
    }
    __syncthreads();

    const int lx = lane & 15;
    const int ly = lane >> 4;
    const int x = bx + lx;
    const int y = by + ly;
    int found[8];
    unsigned int count = 0;
    const bool inside = (x < nx && y < ny);
    if (inside) {
        const int order[8] = {3, 4, 1, 6, 0, 2, 5, 7};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = order[j];
            int row = SFD_DY[d];
            int col = SFD_DX[d];
            int h = (ly + 1 + row) * 18 + (lx + 1 + col);
            if (offsets[h] == (1 - row) * 3 + (1 - col)) {
                found[count++] = sfd_tiled(x + col, y + row, gridDim.x);
            }
        }
    }

    unsigned int inclusive = count;
    #pragma unroll
    for (int stride = 1; stride < 32; stride *= 2) {
        unsigned int from = __shfl_up_sync(0xFFFFFFFFu, inclusive, stride);
        if ((lane & 31) >= stride) inclusive += from;
    }
    if ((lane & 31) == 31) warp_counts[lane >> 5] = inclusive;
    __syncthreads();

    const int cell = ((blockIdx.y * gridDim.x + blockIdx.x) << 8) | lane;
    unsigned int place = inclusive - count;
    for (int warp = 0; warp < (lane >> 5); ++warp) place += warp_counts[warp];
    for (unsigned int j = 0; j < count; ++j) {
        donors[sfd_donor_block(cell) + place + j] = found[j];
    }
    metadata[cell] = (place << 15) | count;
    area[cell * 2] = inside ? rain : 0.0f;
}

struct TreeState {
    unsigned int word;
    int bank, count, place;
};

__device__ __forceinline__ TreeState tree_state(unsigned int* metadata, int cell, int iteration) {
    unsigned int word;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(word) : "l"(metadata + cell) : "memory");
    int bank = (word >> 8) & 1;
    if (((word >> 9) & 63) == iteration + 1) bank ^= 1;
    return {word, bank, (int)((word >> (bank * 4)) & 15), (int)((word >> 15) & 511)};
}

__device__ __forceinline__ int first_donor(
    const int* donors, int cell, const TreeState& state, int bank_stride
) {
    return donors[sfd_donor_block(cell) + state.place + state.bank * bank_stride];
}

template <int unary_limit>
__device__ void packed_tree_rake_impl(
    unsigned int* metadata, int* donors, float* area, int iteration, int bank_stride
) {
    const int cell = ((blockIdx.y * gridDim.x + blockIdx.x) << 8) | threadIdx.x;
    TreeState self = tree_state(metadata, cell, iteration);
    int remaining = self.count;
    if (!remaining) return;

    const int read = sfd_donor_block(cell) + self.place + self.bank * bank_stride;
    const int write = sfd_donor_block(cell) + self.place + (1 - self.bank) * bank_stride;
    float total = area[cell * 2 + self.bank];
    bool updated = false;
    int i = 0;

    while (i < remaining) {
        int donor = donors[read + i];
        for (;;) {
            TreeState state = tree_state(metadata, donor, iteration);
            if (state.count <= 1) {
                if (!updated) {
                    for (int j = 0; j < i; ++j) donors[write + j] = donors[read + j];
                    updated = true;
                }
                total += area[donor * 2 + state.bank];
                if (state.count == 0) {
                    --remaining;
                    if (i == remaining) break;
                    donor = donors[read + remaining];
                    continue;
                }
                donor = first_donor(donors, donor, state, bank_stride);
                bool chain_leaf = false;
                for (int u = 1; u < unary_limit; ++u) {
                    TreeState next = tree_state(metadata, donor, iteration);
                    if (next.count == 1) {
                        total += area[donor * 2 + next.bank];
                        donor = first_donor(donors, donor, next, bank_stride);
                    } else if (next.count == 0) {
                        total += area[donor * 2 + next.bank];
                        --remaining;
                        chain_leaf = true;
                        break;
                    } else {
                        break;
                    }
                }
                if (chain_leaf) {
                    if (i == remaining) break;
                    donor = donors[read + remaining];
                    continue;
                }
            }
            if (updated) donors[write + i] = donor;
            ++i;
            break;
        }
    }
    if (!updated) return;

    const int bank = 1 - self.bank;
    area[cell * 2 + bank] = total;
    unsigned int word = self.word & ~((15u << (4 * bank)) | (127u << 8));
    word |= ((unsigned int)remaining << (4 * bank)) | ((unsigned int)bank << 8) | ((unsigned int)(iteration + 1) << 9);
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(metadata + cell), "r"(word) : "memory");
}

extern "C" __global__ void __launch_bounds__(256) packed_tree_rake(
    unsigned int* metadata, int* donors, float* area, int iteration, int bank_stride
) {
    packed_tree_rake_impl<8>(metadata, donors, area, iteration, bank_stride);
}

extern "C" __global__ void __launch_bounds__(256) packed_tree_rake_guarded(
    unsigned int* metadata, int* donors, float* area, int iteration, int bank_stride,
    const int* status, int stage
) {
    __shared__ int open;
    if (threadIdx.x == 0) open = status[stage - 1];
    __syncthreads();
    if (!open) return;
    packed_tree_rake_impl<8>(metadata, donors, area, iteration, bank_stride);
}

extern "C" __global__ void __launch_bounds__(256) packed_tree_output(
    unsigned int* metadata, const int* donors, const float* area, float* drainage,
    int* status, int iteration, int nx, int ny, int bank_stride, int stage
) {
    if (stage) {
        __shared__ int open;
        if (threadIdx.x == 0) open = status[stage - 1];
        __syncthreads();
        if (!open) return;
    }
    const int cell = ((blockIdx.y * gridDim.x + blockIdx.x) << 8) | threadIdx.x;
    const int x = blockIdx.x * 16 + (threadIdx.x & 15);
    const int y = blockIdx.y * 16 + (threadIdx.x >> 4);
    TreeState self = tree_state(metadata, cell, iteration);
    float total = area[2 * cell + self.bank];
    const int read = sfd_donor_block(cell) + self.place + self.bank * bank_stride;
    int remaining = self.count;
    int i = 0;
    bool unresolved = false;

    while (i < remaining) {
        int donor = donors[read + i];
        for (;;) {
            TreeState state = tree_state(metadata, donor, iteration);
            if (state.count <= 1) {
                total += area[2 * donor + state.bank];
                if (state.count == 0) {
                    --remaining;
                    if (i == remaining) break;
                    donor = donors[read + remaining];
                    continue;
                }
            }
            unresolved = true;
            ++i;
            break;
        }
    }
    if (x < nx && y < ny) drainage[y * nx + x] = total;
    if (__syncthreads_or(unresolved) && threadIdx.x == 0) {
        int incomplete;
        asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(incomplete) : "l"(status + stage) : "memory");
        if (!incomplete) atomicExch(status + stage, 1);
    }
}

extern "C" __global__ void packed_tree_continue(int* status) {
    status[0] = 1;
    status[1] = status[2] = status[3] = 0;
}
