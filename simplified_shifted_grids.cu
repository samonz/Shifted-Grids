// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Sam Ollivier
//
// ============================================================================
// Simplified Hybrid Shifted Grids — Multiple Flow Direction (MFD) Accumulation
// ============================================================================
// A clean, readable reference implementation of the Hybrid Shifted Grids
// algorithm (NVRTC / NVCC compatible, zero external headers).
//
// Core concepts demonstrated:
//   1. `simplified_route` : Computes D8 slope-proportional MFD weights, applies
//                           local transitive reduction to prune redundant D8
//                           dependency notifications, and seeds Epoch 0 tile
//                           queues with source cells (no higher neighbors).
//   2. `simplified_epoch` : Runs parallel Kahn wavefronts inside 128x128 tiles.
//                           Each epoch shifts the tile grid by a quarter-tile
//                           (0 -> 96 -> 64 -> 32) so cells stalled on a tile
//                           border move into a tile interior on the next epoch.
//   3. `simplified_tail`  : Gathers the remaining shrinking wavefront from all
//                           active tiles into a single block and finishes the
//                           rest of the DAG without further kernel launches.
//
// Intentionally omitted (present in `shifted_grids.cu` for peak speed):
//   - 20x20 shared-memory height halo in routing
//   - Concurrent Gather/Tell thread specialization & 4-part bit-peeling
//   - Shared-memory ring buffers, spill queues, BLFS batching, ping-pong counters
//   - Inline PTX loads/stores, float4 weight packing, publication apron padding
//   - CUDA Graph per-block epoch tickets and automatic throughput handoff trace
// ============================================================================

using uint32_t = unsigned int;
using uint8_t = unsigned char;

// ============================================================================
// 1. Constants, D8 Geometry & State Helpers
// ============================================================================

constexpr int BLOCK_THREADS = 256;

constexpr int TILE_SIZE = 128;
constexpr int TILE_CELLS = TILE_SIZE * TILE_SIZE; // 16,384

// Maximum local waves a tile runs per epoch before deferring its remaining
// frontier to the next (shifted) epoch.
constexpr int MAX_WAVES_PER_VISIT = 48;

// All 8 donor bits set (binary 11111111) means every required donor has arrived.
constexpr uint32_t ALL_DONORS_READY = 0xFFu;

// Row-major D8 neighbor order around center (skipping self):
//   0: NW (-1,-1)   1: N (0,-1)   2: NE (+1,-1)
//   3: W  (-1, 0)                 4: E  (+1, 0)
//   5: SW (-1,+1)   6: S (0,+1)   7: SE (+1,+1)
__device__ __constant__ int DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
__device__ __constant__ int DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
__device__ __constant__ int OPPOSITE_DIR[8] = {7, 6, 5, 4, 3, 2, 1, 0};
__device__ __constant__ float INV_DIST[8] = {
    0.7071067811865475f, 1.0f, 0.7071067811865475f,
    1.0f,                      1.0f,
    0.7071067811865475f, 1.0f, 0.7071067811865475f};

// All 12 mutually adjacent D8 neighbor pairs around a center cell (used for
// local transitive reduction of redundant dependency edges).
__device__ __constant__ int ADJACENT_PAIRS[12][2] = {
    {0, 1}, {0, 3}, {1, 2}, {1, 3}, {1, 4}, {2, 4},
    {3, 5}, {3, 6}, {4, 6}, {4, 7}, {5, 6}, {6, 7}};

// Quarter-tile shift sequence (repeats every 4 epochs).
// Shifting the tile origin backward by 32 cells each epoch moves cells that
// stalled on a tile boundary into the interior of a tile on the next epoch.
__device__ __constant__ int QUARTER_SHIFTS[4] = {0, 96, 64, 32};

__device__ __forceinline__ int quarter_tile_shift(int epoch)
{
    return QUARTER_SHIFTS[epoch % 4];
}

__device__ __forceinline__ bool in_bounds(int x, int y, int nx, int ny)
{
    return x >= 0 && x < nx && y >= 0 && y < ny;
}

__device__ __forceinline__ bool is_border(int x, int y, int nx, int ny)
{
    return x == 0 || y == 0 || x == nx - 1 || y == ny - 1;
}

// Single-bit mask for D8 direction `dir` (0..7).
__device__ __forceinline__ uint32_t dir_bit(int dir)
{
    return 1u << dir;
}

// Returns true if direction `dir` is set in `mask`.
__device__ __forceinline__ bool has_dir(uint32_t mask, int dir)
{
    return (mask & dir_bit(dir)) != 0;
}

// Per-cell `state[cell]` stores:
//   bits  0..7 : donor arrival flags (1 = arrived or not needed; 0xFF = ready)
//   bits  8..15: cross-tile flags    (one rotating bit per epoch % 8)
__device__ __forceinline__ uint32_t cross_tile_flag(int epoch)
{
    return 1u << (8 + (epoch % 8));
}

// Returns true if `arrived_bit` was the FINAL missing donor bit in `prev_state`.
__device__ __forceinline__ bool was_final_missing_donor(uint32_t prev_state, uint32_t arrived_bit)
{
    uint32_t prev_arrived = prev_state & ALL_DONORS_READY;
    bool already_arrived = (prev_arrived & arrived_bit) != 0;
    bool all_arrived_now = (prev_arrived | arrived_bit) == ALL_DONORS_READY;
    return !already_arrived && all_arrived_now;
}

// ============================================================================
// 2. Shifted Grid Indexing & Tile Queue Helpers
// ============================================================================

// Double-buffered tile queues: bank = epoch % 2 (0 or 1).
// Each tile owns a flat 16,384-element slice (one slot per cell in a 128x128 tile),
// so a tile's local FIFO can never overflow during a visit.
__device__ __forceinline__ int *tile_queue_ptr(int *queue, int bank, int tile, int total_tiles)
{
    return queue + (bank * total_tiles + tile) * TILE_CELLS;
}

// `tile_counts` has 2 banks (epoch % 2), each of length `total_tiles`.
__device__ __forceinline__ int *tile_counts_bank(int *tile_counts, int bank, int total_tiles)
{
    return tile_counts + bank * total_tiles;
}

// `active_tiles` has 2 banks (epoch % 2), each of length `total_tiles`.
__device__ __forceinline__ int *active_tiles_bank(int *active_tiles, int bank, int total_tiles)
{
    return active_tiles + bank * total_tiles;
}

// Enqueues a ready cell `(x, y)` into the shifted tile responsible for `epoch`.
__device__ void enqueue_for_epoch(
    int x, int y, int epoch,
    int *queue, int *tile_counts, int *active_tiles, int *active_tile_counts,
    int nx, int tiles_x, int total_tiles)
{
    int shift = quarter_tile_shift(epoch);
    int tile_x = (x + shift) / TILE_SIZE;
    int tile_y = (y + shift) / TILE_SIZE;
    int tile = tile_y * tiles_x + tile_x;
    int bank = epoch % 2;

    int slot = atomicAdd(&tile_counts_bank(tile_counts, bank, total_tiles)[tile], 1);
    tile_queue_ptr(queue, bank, tile, total_tiles)[slot] = y * nx + x;

    // First cell pushed into this tile registers the tile in the epoch's active list.
    if (slot == 0)
    {
        int list_idx = atomicAdd(&active_tile_counts[bank], 1);
        active_tiles_bank(active_tiles, bank, total_tiles)[list_idx] = tile;
    }
}

// Sums incoming flow from all 8 neighbors and writes the cell's final drainage.
__device__ void gather_cell_flow(
    int cell_idx, const float *weights, float *drainage, float rain, int nx, int ny)
{
    int x = cell_idx % nx;
    int y = cell_idx / nx;
    float total = rain;

    for (int d = 0; d < 8; ++d)
    {
        float w = weights[cell_idx * 8 + d];
        if (w > 0.0f)
        {
            int nbr_x = x + DX[d];
            int nbr_y = y + DY[d];
            total += drainage[nbr_y * nx + nbr_x] * w;
        }
    }
    drainage[cell_idx] = total;
}

// ============================================================================
// 3. Kernel 1: MFD Routing, Pruning & Source Seeding (`simplified_route`)
// ============================================================================
// `receiver_mask[cell]`: pruned 8-bit mask of downhill neighbors to notify.
// `weights[cell * 8 + d]`: fraction of neighbor `d`'s flow draining into `cell`.

extern "C" __global__ void simplified_route(
    const float *z,
    uint32_t *state,
    uint8_t *receiver_mask,
    float *weights,
    int *queue,
    int *tile_counts,
    int *active_tiles,
    int *active_tile_counts,
    int nx, int ny, int tiles_x, int total_tiles, int edge_outlets)
{
    int cell_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_idx >= nx * ny)
        return;

    int x = cell_idx % nx;
    int y = cell_idx / nx;
    float h = z[cell_idx];
    bool can_send = !(edge_outlets && is_border(x, y, nx, ny));

    uint32_t donor_mask = 0;
    uint32_t recv_mask = 0;
    float nbr_h[8];

    for (int d = 0; d < 8; ++d)
    {
        int ox = x + DX[d];
        int oy = y + DY[d];
        float w = 0.0f;
        nbr_h[d] = 0.0f;

        if (in_bounds(ox, oy, nx, ny))
        {
            float oh = z[oy * nx + ox];
            nbr_h[d] = oh;

            // Outgoing edge: center drains to lower neighbor `d`
            if (can_send && h > oh)
            {
                recv_mask |= dir_bit(d);
            }

            // Incoming edge: higher neighbor `d` drains to center
            bool donor_can_send = !(edge_outlets && is_border(ox, oy, nx, ny));
            if (donor_can_send && oh > h)
            {
                donor_mask |= dir_bit(d);

                // Compute neighbor's total outgoing slope to normalize its MFD weight
                float donor_slope_sum = 0.0f;
                for (int k = 0; k < 8; ++k)
                {
                    int kx = ox + DX[k];
                    int ky = oy + DY[k];
                    if (in_bounds(kx, ky, nx, ny))
                    {
                        float kh = z[ky * nx + kx];
                        if (oh > kh)
                            donor_slope_sum += (oh - kh) * INV_DIST[k];
                    }
                }
                w = ((oh - h) * INV_DIST[OPPOSITE_DIR[d]]) / donor_slope_sum;
            }
        }
        weights[cell_idx * 8 + d] = w;
    }

    // Local transitive reduction (dependency pruning):
    // If two mutually adjacent neighbors A and B both drain into center C with
    // h(A) > h(B), then A already drains into B — so B cannot finish before A.
    //   - Donor case    (A > B > C): C only needs to wait for B (prune A from wait_mask).
    //   - Receiver case (C > A > B): A will notify B, so C only notifies A (prune B from tell_mask).
    // All 8 incoming weights remain intact; only redundant atomic wake-ups are removed.
    uint32_t wait_mask = donor_mask;
    uint32_t tell_mask = recv_mask;
    for (int k = 0; k < 12; ++k)
    {
        int a = ADJACENT_PAIRS[k][0];
        int b = ADJACENT_PAIRS[k][1];

        bool both_donors = has_dir(donor_mask, a) && has_dir(donor_mask, b);
        bool both_receivers = has_dir(recv_mask, a) && has_dir(recv_mask, b);
        if (!both_donors && !both_receivers)
            continue;
        if (nbr_h[a] == nbr_h[b])
            continue;

        int upper = (nbr_h[a] > nbr_h[b]) ? a : b;
        int lower = (upper == a) ? b : a;

        // If `upper` is a border outlet, it does not drain into `lower`, so don't prune.
        if (edge_outlets && is_border(x + DX[upper], y + DY[upper], nx, ny))
            continue;

        if (both_donors)
            wait_mask &= ~dir_bit(upper);
        if (both_receivers)
            tell_mask &= ~dir_bit(lower);
    }

    // Absent or pruned donors start pre-set to 1 so ALL_DONORS_READY means "all required donors arrived".
    state[cell_idx] = ALL_DONORS_READY & ~wait_mask;
    receiver_mask[cell_idx] = (uint8_t)tell_mask;

    // Source cells (no incoming donors) are immediately ready for Epoch 0.
    if (donor_mask == 0)
    {
        enqueue_for_epoch(
            x, y, 0, queue, tile_counts, active_tiles, active_tile_counts,
            nx, tiles_x, total_tiles);
    }
}

// ============================================================================
// 4. Kernel 2: Shifted-Tile Epoch Execution (`simplified_epoch`)
// ============================================================================
// Launch with one block per active tile in `active_tile_counts[epoch % 2]`.
// Each block drains its 128x128 shifted tile in synchronous Kahn waves:
//   Wave loop:
//     1. Gather: every thread sums incoming flow for its assigned wave cells.
//     2. __syncthreads(): ensures all `drainage` writes in this wave are complete.
//     3. Tell: notify each solved cell's downhill neighbors via `atomicOr`.
//        - If a neighbor becomes ready inside this tile (and no donor crossed in
//          from another tile during this epoch), append it to this tile's FIFO
//          for the next wave.
//        - Otherwise, defer it to `epoch + 1` (shifted tile grid).

extern "C" __global__ void simplified_epoch(
    uint32_t *state,
    const uint8_t *receiver_mask,
    const float *weights,
    float *drainage,
    int *queue,
    int *tile_counts,
    int *active_tiles,
    int *active_tile_counts,
    int *solved_cells,
    float rain,
    int epoch,
    int nx, int ny, int tiles_x, int total_tiles)
{
    __shared__ int s_tile;
    __shared__ int s_tail;

    int tid = threadIdx.x;
    int bank = epoch % 2;

    if (tid == 0)
    {
        int num_active = active_tile_counts[bank];
        if ((int)blockIdx.x < num_active)
        {
            s_tile = active_tiles_bank(active_tiles, bank, total_tiles)[blockIdx.x];
            s_tail = atomicExch(&tile_counts_bank(tile_counts, bank, total_tiles)[s_tile], 0);
        }
        else
        {
            s_tile = -1;
            s_tail = 0;
        }
    }
    __syncthreads();

    if (s_tail == 0)
        return;

    int tile = s_tile;
    int shift = quarter_tile_shift(epoch);
    int origin_x = (tile % tiles_x) * TILE_SIZE - shift;
    int origin_y = (tile / tiles_x) * TILE_SIZE - shift;
    int *tile_fifo = tile_queue_ptr(queue, bank, tile, total_tiles);

    uint32_t epoch_flag = cross_tile_flag(epoch);
    int head = 0;
    int waves = 0;

    while (head < s_tail)
    {
        // If this tile reaches the wave cap, hand off its remaining local frontier
        // to the next (shifted) epoch so long chains don't stall the grid.
        if (waves >= MAX_WAVES_PER_VISIT)
        {
            for (int i = head + tid; i < s_tail; i += BLOCK_THREADS)
            {
                int cell_idx = tile_fifo[i];
                enqueue_for_epoch(
                    cell_idx % nx, cell_idx / nx, epoch + 1,
                    queue, tile_counts, active_tiles, active_tile_counts,
                    nx, tiles_x, total_tiles);
            }
            break;
        }

        int wave_end = s_tail;
        ++waves;

        // Phase 1 (Gather): compute final drainage for every cell in [head, wave_end)
        for (int i = head + tid; i < wave_end; i += BLOCK_THREADS)
        {
            gather_cell_flow(tile_fifo[i], weights, drainage, rain, nx, ny);
        }
        __syncthreads();

        // Phase 2 (Tell): notify downhill receivers of every cell in [head, wave_end)
        for (int i = head + tid; i < wave_end; i += BLOCK_THREADS)
        {
            int cell_idx = tile_fifo[i];
            int cx = cell_idx % nx;
            int cy = cell_idx / nx;
            uint32_t rmask = receiver_mask[cell_idx];

            for (int d = 0; d < 8; ++d)
            {
                if (!has_dir(rmask, d))
                    continue;

                int gx = cx + DX[d];
                int gy = cy + DY[d];
                int local_x = gx - origin_x;
                int local_y = gy - origin_y;
                bool crosses_tile = (local_x < 0 || local_x >= TILE_SIZE ||
                                     local_y < 0 || local_y >= TILE_SIZE);

                // Our direction as seen from the neighbor (e.g., if neighbor is SE, we are its NW donor).
                int from_dir = OPPOSITE_DIR[d];
                uint32_t arrived_bit = dir_bit(from_dir);
                uint32_t flags = crosses_tile ? epoch_flag : 0u;

                uint32_t prev_state = atomicOr(&state[gy * nx + gx], arrived_bit | flags);
                if (!was_final_missing_donor(prev_state, arrived_bit))
                    continue;

                // Cross-tile safety: if this or any earlier donor crossed a tile
                // boundary during `epoch`, defer to `epoch + 1` so all cross-block
                // writes to `drainage` are visible after the kernel boundary.
                bool crossed_this_epoch = crosses_tile || ((prev_state & epoch_flag) != 0);
                if (crossed_this_epoch)
                {
                    enqueue_for_epoch(
                        gx, gy, epoch + 1,
                        queue, tile_counts, active_tiles, active_tile_counts,
                        nx, tiles_x, total_tiles);
                }
                else
                {
                    int slot = atomicAdd(&s_tail, 1);
                    tile_fifo[slot] = gy * nx + gx;
                }
            }
        }
        __syncthreads();

        head = wave_end;
    }

    if (tid == 0)
    {
        atomicAdd(solved_cells, head);
    }
}

// ============================================================================
// 5. Kernel 3: Single-Block Global Kahn Tail (`simplified_tail`)
// ============================================================================
// Launch with 1 block (`<<<1, BLOCK_THREADS>>>`) once the number of active tiles
// has shrunk (the long-tail regime). Gathers all remaining ready cells from the
// active tiles into one flat FIFO (reusing the inactive epoch queue bank) and
// runs global Kahn waves until the entire DAG is solved.

extern "C" __global__ void simplified_tail(
    uint32_t *state,
    const uint8_t *receiver_mask,
    const float *weights,
    float *drainage,
    int *queue,
    int *tile_counts,
    int *active_tiles,
    int *active_tile_counts,
    int *solved_cells,
    float rain,
    int epoch,
    int nx, int ny, int tiles_x, int total_tiles)
{
    __shared__ int s_tail;

    int tid = threadIdx.x;
    int bank = epoch % 2;
    int other_bank = 1 - bank;
    // Reuse the inactive epoch bank as one contiguous global FIFO.
    int *global_fifo = tile_queue_ptr(queue, other_bank, 0, total_tiles);

    if (tid == 0)
        s_tail = 0;
    __syncthreads();

    // Step A: Flatten all active tile queues into `global_fifo[0 .. s_tail)`
    int num_active = active_tile_counts[bank];
    for (int t = 0; t < num_active; ++t)
    {
        int tile = active_tiles_bank(active_tiles, bank, total_tiles)[t];
        int *src = tile_queue_ptr(queue, bank, tile, total_tiles);
        int count = tile_counts_bank(tile_counts, bank, total_tiles)[tile];

        int base = s_tail;
        for (int i = tid; i < count; i += BLOCK_THREADS)
        {
            global_fifo[base + i] = src[i];
        }
        __syncthreads();
        if (tid == 0)
        {
            s_tail = base + count;
            tile_counts_bank(tile_counts, bank, total_tiles)[tile] = 0;
        }
        __syncthreads();
    }

    if (tid == 0)
        active_tile_counts[bank] = 0;
    __syncthreads();

    // Step B: Run global Kahn waves until the queue is empty
    int head = 0;
    while (head < s_tail)
    {
        int wave_end = s_tail;

        // Phase 1 (Gather)
        for (int i = head + tid; i < wave_end; i += BLOCK_THREADS)
        {
            gather_cell_flow(global_fifo[i], weights, drainage, rain, nx, ny);
        }
        __syncthreads();

        // Phase 2 (Tell)
        for (int i = head + tid; i < wave_end; i += BLOCK_THREADS)
        {
            int cell_idx = global_fifo[i];
            int cx = cell_idx % nx;
            int cy = cell_idx / nx;
            uint32_t rmask = receiver_mask[cell_idx];

            for (int d = 0; d < 8; ++d)
            {
                if (!has_dir(rmask, d))
                    continue;

                int nbr_idx = (cy + DY[d]) * nx + (cx + DX[d]);
                int from_dir = OPPOSITE_DIR[d];
                uint32_t arrived_bit = dir_bit(from_dir);

                uint32_t prev_state = atomicOr(&state[nbr_idx], arrived_bit);
                if (was_final_missing_donor(prev_state, arrived_bit))
                {
                    int slot = atomicAdd(&s_tail, 1);
                    global_fifo[slot] = nbr_idx;
                }
            }
        }
        __syncthreads();

        head = wave_end;
    }

    if (tid == 0)
    {
        atomicAdd(solved_cells, head);
    }
}
