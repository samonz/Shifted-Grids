// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (c) 2026 Sam Ollivier
//
// ============================================================================
// Hybrid Shifted Grids — Multiple Flow Direction (MFD) Flow Accumulation
// ============================================================================
// Standalone CUDA implementation (NVRTC / NVCC compatible, no external headers).
//
// Algorithm Overview:
//   Solves exact D8 slope-proportional MFD flow accumulation (a DAG solve over
//   elevation-ordered grid cells) without global topological sorting:
//     - Phase 1 (`hybrid_route`): Builds incoming MFD weights and applies local
//       transitive reduction on adjacent D8 neighbor pairs to prune redundant
//       synchronization edges while keeping all 8 flow weights intact.
//     - Phase 2 (`hybrid_epoch`): Runs lock-free Kahn wavefronts inside 128x128
//       tiles using shared-memory ring buffers. Each epoch shifts the tile grid
//       by a quarter-tile (0 -> 96 -> 64 -> 32) so cells stalled on tile borders
//       move into tile interiors on the next epoch. Within every wave, gather
//       threads and receiver-notification threads execute concurrently.
//     - Phase 3 (`hybrid_tail` / `hybrid_tail_wide`): Once the wavefront thins
//       into long river channels (low active tile count and <25% peak epoch
//       throughput), hands off to a single-block global Kahn solver to finish
//       the remaining DAG without further grid-level kernel launch overhead.
//
// Kernels:
//   1. hybrid_route     : Computes D8 MFD weights, transitive-reduced dependency
//                         masks, and seeds Epoch 0 tile queues with source cells.
//   2. hybrid_epoch     : Processes active 128x128 shifted tiles in parallel waves
//                         using shared-memory ring buffers and quarter-tile shifts.
//   3. hybrid_tail      : Single-block global Kahn tail for <= 2^24 cells (<= 4K).
//   4. hybrid_tail_wide : Single-block global Kahn tail for >  2^24 cells (8K+).
//   5. hybrid_snapshot  : Packs solver progress/stats for asynchronous host readback.
// ============================================================================

using uint32_t = unsigned int;
using uint8_t = unsigned char;

// ============================================================================
// 1. Configuration Constants & Buffer Layout Indices
// ============================================================================

constexpr int BLOCK_THREADS = 256;
constexpr int GATHER_THREADS = 64;
constexpr int TELL_THREADS = BLOCK_THREADS - GATHER_THREADS; // 192

constexpr int TILE_BITS = 7;
constexpr int TILE_SIZE = 1 << TILE_BITS; // 128
constexpr int TILE_MASK = TILE_SIZE - 1;  // 127

constexpr int EPOCH_RING_SIZE = 256;
constexpr int MAX_WAVES_PER_VISIT = 48;

// Breadth-Limited Frontier Splitting (BLFS): when a tile/tail wave has a medium
// number of ready cells (between BLFS_BATCH_CAP and BLFS_THRESHOLD), cap the
// wave to BLFS_BATCH_CAP so child writes stay inside the shared-memory ring
// buffer instead of spilling to global memory.
constexpr int BLFS_BATCH_CAP = TELL_THREADS / 4; // 48
constexpr int BLFS_THRESHOLD = 96;

constexpr uint32_t PENDING_BITS = 0xBF800000u; // -1.0f sentinel for unsolved cells
constexpr float PENDING_VAL = -1.0f;
constexpr uint32_t INF_HEIGHT_BITS = 0x7F800000u; // +inf sentinel outside raster bounds
constexpr int ERROR_FLAG_NONFINITE = 2;

// `meta` buffer layout (6 + 5 * total_tiles int32 words):
//   [0..2]                                           : active tile count per (epoch % 3) ring slot
//   [3]   META_SOLVED_CELLS                          : total solved cells across all epochs + tail
//   [4]   META_EPOCHS_USED                           : highest (epoch + 1) executed by hybrid_epoch
//   [5]   META_ERROR_FLAGS                           : bitmask (ERROR_FLAG_NONFINITE on NaN/overflow)
//   [6 .. 6 + 2*total_tiles - 1]                     : tile_waiting_counts (2 banks: epoch & 1)
//   [6 + 2*total_tiles .. 6 + 5*total_tiles - 1]     : epoch_tile_list     (3 slots: epoch % 3)
constexpr int META_HEADER_WORDS = 6;
enum MetaHeader
{
    META_SOLVED_CELLS = 3,
    META_EPOCHS_USED = 4,
    META_ERROR_FLAGS = 5
};

// `trace` buffer layout (MAX_TRACE_EPOCHS * TRACE_STRIDE + 2 + total_tiles uint32 words):
//   [0 .. MAX_TRACE_EPOCHS*4 - 1] : per-epoch telemetry (4 columns per epoch)
//   [TRACE_PEAK_SOLVED]           : max cells solved in any prior epoch
//   [TRACE_HANDOFF_EPOCH]         : (handoff_epoch + 1) once tail handoff triggers, else 0
//   [TRACE_BLOCK_TICKETS + b]     : per-block monotonic epoch counter for CUDA Graph launches
constexpr int MAX_TRACE_EPOCHS = 4096;
constexpr int TRACE_STRIDE = 4;
enum TraceColumn
{
    TRACE_SOLVED = 0,
    TRACE_MAX_WAVES = 1,
    TRACE_MAX_GATHERS = 2,
    TRACE_MAX_TELLS = 3
};
constexpr int TRACE_PEAK_SOLVED = MAX_TRACE_EPOCHS * TRACE_STRIDE;
constexpr int TRACE_HANDOFF_EPOCH = TRACE_PEAK_SOLVED + 1;
constexpr int TRACE_BLOCK_TICKETS = TRACE_PEAK_SOLVED + 2;

constexpr int MAX_TAIL_TILES = 1024;
constexpr int TAIL_RING_SIZE = 1024;
constexpr uint32_t TAIL_CELL_MASK = 0x00FFFFFFu;

enum StatIndex
{
    STAT_LAST_EPOCH_SOLVED = 0,
    STAT_TAIL_WAVES = 1,
    STAT_TAIL_RAN = 2
};

// ============================================================================
// 2. Neighbor Geometry & Transitive Shortcut Pairs
// ============================================================================

// Adjacent neighbor pairs around a cell (packed as (b << 4) | a):
//   {0,1}, {0,3}, {1,2}, {1,3}, {1,4}, {2,4},
//   {3,5}, {3,6}, {4,6}, {4,7}, {5,6}, {6,7}
__device__ __constant__ int ADJACENT_PAIRS[12] = {
    0x10, 0x30, 0x21, 0x31, 0x41, 0x42, 0x53, 0x63, 0x64, 0x74, 0x65, 0x76};

// Row-major D8 neighbor order around center (skipping self):
//   0: NW (-1,-1)   1: N (0,-1)   2: NE (+1,-1)
//   3: W  (-1, 0)                 4: E  (+1, 0)
//   5: SW (-1,+1)   6: S (0,+1)   7: SE (+1,+1)
// Each 2-bit field stores (offset + 1) in {0, 1, 2}:
//   0x9224u -> dx+1 = [0,1,2, 0,2, 0,1,2]  => dx = [-1,0,+1, -1,+1, -1,0,+1]
//   0xA940u -> dy+1 = [0,0,0, 1,1, 2,2,2]  => dy = [-1,-1,-1, 0,0, +1,+1,+1]
__device__ __forceinline__ int2 neighbor_offset(int dir)
{
    int shift = 2 * dir;
    int dx = (int)((0x9224u >> shift) & 3u) - 1;
    int dy = (int)((0xA940u >> shift) & 3u) - 1;
    return make_int2(dx, dy);
}

// 0xA5u = 0b10100101: bits 0 (NW), 2 (NE), 5 (SW), 7 (SE) are diagonal directions.
__device__ __forceinline__ bool is_diagonal(int dir)
{
    return ((0xA5u >> dir) & 1u) != 0;
}

__device__ __forceinline__ int opposite_dir(int dir)
{
    return 7 - dir;
}

__device__ __forceinline__ bool is_raster_border(int x, int y, int nx, int ny)
{
    return x == 0 || y == 0 || x == nx - 1 || y == ny - 1;
}

__device__ __forceinline__ float edge_slope(float higher, float lower, int dir)
{
    float drop = higher - lower;
    return is_diagonal(dir) ? drop * 0.7071067811865475f : drop;
}

// ============================================================================
// 3. Bit-Packing Helpers (State Word & Queue Entries)
// ============================================================================

// `state[cell]` 32-bit layout:
//   bits  0..7 : arrived_donors  (1 = arrived or not a donor; 0xFF = ready)
//   bits  8..15: all_donors      (full mask of incoming flow directions)
//   bits 16..23: tell_receivers  (pruned mask of outgoing directions to notify)
//   bits 24..31: epoch_flags     (bit (24 + epoch%8) marks cross-tile push)
__device__ __forceinline__ uint32_t pack_cell_state(
    uint32_t arrived_donors, uint32_t all_donors, uint32_t tell_receivers)
{
    return (tell_receivers << 16) | (all_donors << 8) | arrived_donors;
}

// `queue` entry 32-bit layout (for tiled epochs):
//   bits  0..7 : local_x within shifted 128x128 tile
//   bits  8..15: local_y within shifted 128x128 tile
//   bits 16..23: all_donors mask
//   bits 24..31: tell_receivers mask
__device__ __forceinline__ uint32_t pack_tile_entry(
    int local_x, int local_y, uint32_t donor_and_tell_masks)
{
    return (donor_and_tell_masks << 16) | ((uint32_t)local_y << 8) | (uint32_t)local_x;
}

// ============================================================================
// 4. Grid Indexing & Low-Level Memory Helpers
// ============================================================================

struct GridInfo
{
    int nx;
    int ny;
    int tiles_x;
    int total_tiles;
};

__device__ __forceinline__ int tile_queue_offset(int bank, int tile, const GridInfo &g)
{
    return (bank * g.total_tiles + tile) << (2 * TILE_BITS);
}

__device__ __forceinline__ int *tile_waiting_counts(int *meta, int bank, const GridInfo &g)
{
    return meta + META_HEADER_WORDS + bank * g.total_tiles;
}

__device__ __forceinline__ int *epoch_tile_list(int *meta, int ring_slot, const GridInfo &g)
{
    return meta + META_HEADER_WORDS + (2 + ring_slot) * g.total_tiles;
}

// Quarter-tile shift sequence: Epoch 0 -> 0, Epoch 1 -> 96, Epoch 2 -> 64, Epoch 3 -> 32.
// Shifting the tile origin backward by 32 cells (TILE_SIZE / 4) each epoch moves
// wavefronts that stalled on a tile boundary at x = 128k into tile interiors
// (32 cells from the border on the next epoch), letting local shared-memory waves
// sweep across former boundaries without extra global barriers.
__device__ __forceinline__ int quarter_tile_shift(int epoch)
{
    int phase = (4 - (epoch & 3)) & 3;
    return phase * (TILE_SIZE / 4);
}

// PTX memory helpers preserve exact hardware semantics on benign data races:
// a non-donor may write its publication concurrently while a neighbor reads it;
// since its weight is 0.0f and both pending/final values are finite, the product is 0.
__device__ __forceinline__ uint32_t load_relaxed(const uint32_t *ptr)
{
    uint32_t val;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ float load_publication_weak(const uint32_t *base, int idx)
{
    uint32_t bits;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(bits) : "l"(base + idx) : "memory");
    return __uint_as_float(bits);
}

__device__ __forceinline__ void store_publication_weak(uint32_t *base, int idx, float val)
{
    uint32_t bits = __float_as_uint(val);
    asm volatile("st.global.u32 [%0], %1;" ::"l"(base + idx), "r"(bits) : "memory");
}

// Enqueues a ready cell into the shifted tile responsible for `epoch`.
__device__ void enqueue_for_epoch(
    int x, int y, uint32_t donor_and_tell_masks, int epoch,
    uint32_t *queue, int *meta, const GridInfo &g)
{
    int shift = quarter_tile_shift(epoch);
    int shifted_x = x + shift;
    int shifted_y = y + shift;

    int tile = (shifted_y >> TILE_BITS) * g.tiles_x + (shifted_x >> TILE_BITS);
    int bank = epoch & 1;

    int slot = atomicAdd(tile_waiting_counts(meta, bank, g) + tile, 1);
    queue[tile_queue_offset(bank, tile, g) + slot] =
        pack_tile_entry(shifted_x & TILE_MASK, shifted_y & TILE_MASK, donor_and_tell_masks);

    // First cell pushed into this tile registers the tile in the epoch's active list.
    if (slot == 0)
    {
        int list_idx = atomicAdd(meta + (epoch % 3), 1);
        epoch_tile_list(meta, epoch % 3, g)[list_idx] = tile;
    }
}

// ============================================================================
// 5. Kernel 1: Routing & Weight Calculation (`hybrid_route`)
// ============================================================================

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS) hybrid_route(
    const float *z, uint32_t *state, float4 *weights, float *publication,
    uint32_t *queue, int *meta, int nx, int ny, int tiles_x, int total_tiles, int edge_outlets)
{
    // Each 16x16 thread block loads a 20x20 height halo so 18x18 inner cells can
    // compute their outgoing slope sums, allowing our 16x16 core cells to compute
    // exact incoming weights from any neighbor.
    __shared__ float halo_z[20 * 20];
    __shared__ float out_slope_sum[18 * 18];
    __shared__ int block_source_count;
    __shared__ int tile_source_offset;

    const GridInfo g{nx, ny, tiles_x, total_tiles};
    const int block_x0 = blockIdx.x * 16;
    const int block_y0 = blockIdx.y * 16;
    const int tid = threadIdx.x;

    if (tid == 0)
        block_source_count = 0;

    // Step A: Load 20x20 height patch into shared memory (+INF outside raster)
    for (int i = tid; i < 400; i += BLOCK_THREADS)
    {
        int gx = block_x0 + (i % 20) - 2;
        int gy = block_y0 + (i / 20) - 2;
        bool in_bounds = (gx >= 0 && gx < nx && gy >= 0 && gy < ny);
        halo_z[i] = in_bounds ? z[gy * nx + gx] : __uint_as_float(INF_HEIGHT_BITS);
    }
    __syncthreads();

    // Step B: Compute outgoing slope sums for the 18x18 inner region
    for (int i = tid; i < 324; i += BLOCK_THREADS)
    {
        int hx = (i % 18) + 1;
        int hy = (i / 18) + 1;
        int gx = block_x0 + hx - 2;
        int gy = block_y0 + hy - 2;
        float center_h = halo_z[hy * 20 + hx];

        bool can_drain = isfinite(center_h) && !(edge_outlets && is_raster_border(gx, gy, nx, ny));
        float sum_slope = 0.0f;

#pragma unroll
        for (int d = 0; d < 8; ++d)
        {
            int2 off = neighbor_offset(d);
            float nbr_h = halo_z[(hy + off.y) * 20 + (hx + off.x)];
            if (can_drain && center_h > nbr_h)
                sum_slope += edge_slope(center_h, nbr_h, d);
        }
        out_slope_sum[i] = sum_slope;
    }
    __syncthreads();

    // Step C: Compute incoming weights, build dependency masks, and identify sources
    const int lx = tid & 15;
    const int ly = tid >> 4;
    const int x = block_x0 + lx;
    const int y = block_y0 + ly;

    bool is_source = false;
    uint32_t source_entry = 0;
    int local_source_slot = 0;

    if (x < nx && y < ny)
    {
        const int cell_idx = y * nx + x;
        const int h_idx = (ly + 2) * 20 + (lx + 2);
        const int slope_idx = (ly + 1) * 18 + (lx + 1);

        const float h = halo_z[h_idx];
        if (!isfinite(h) || !isfinite(out_slope_sum[slope_idx]))
        {
            atomicOr(meta + META_ERROR_FLAGS, ERROR_FLAG_NONFINITE);
        }

        const bool can_send = !(edge_outlets && is_raster_border(x, y, nx, ny));
        float nbr_h[8];
        float in_weights[8];
        uint32_t donor_mask = 0;
        uint32_t receiver_mask = 0;

#pragma unroll
        for (int d = 0; d < 8; ++d)
        {
            int2 off = neighbor_offset(d);
            float other_h = halo_z[(ly + 2 + off.y) * 20 + (lx + 2 + off.x)];
            nbr_h[d] = other_h;
            in_weights[d] = 0.0f;

            if (isfinite(other_h))
            {
                if (can_send && h > other_h)
                {
                    receiver_mask |= (1u << d);
                }
                bool donor_can_send = !(edge_outlets && is_raster_border(x + off.x, y + off.y, nx, ny));
                if (donor_can_send && other_h > h)
                {
                    donor_mask |= (1u << d);
                    int donor_slope_idx = (ly + 1 + off.y) * 18 + (lx + 1 + off.x);
                    in_weights[d] = edge_slope(other_h, h, opposite_dir(d)) / out_slope_sum[donor_slope_idx];
                }
            }
        }

        weights[2 * cell_idx] = make_float4(in_weights[0], in_weights[1], in_weights[2], in_weights[3]);
        weights[2 * cell_idx + 1] = make_float4(in_weights[4], in_weights[5], in_weights[6], in_weights[7]);

        // Transitive reduction of the local D8 dependency DAG:
        // Consider two mutually adjacent neighbors A and B of center cell C, with h(A) > h(B):
        //   - Donor case (A > B > C): A drains into B, so B cannot complete until A has
        //     already published its flow. C only needs to wait for B (prune A from wait_mask).
        //   - Receiver case (C > A > B): A drains into B, so A will notify B after C notifies A.
        //     C does not need to notify B directly (prune B from tell_mask).
        // This cuts atomic notification traffic while keeping all 8 incoming weights intact.
        // Note: if `edge_outlets` is enabled and `upper` sits on the raster border, `upper`
        // does not drain into `lower`, so the shortcut edge does not exist and is not pruned.
        uint32_t wait_mask = donor_mask;
        uint32_t tell_mask = receiver_mask;
        for (int k = 0; k < 12; ++k)
        {
            int pair = ADJACENT_PAIRS[k];
            int a = pair & 15;
            int b = pair >> 4;
            uint32_t pair_bits = (1u << a) | (1u << b);

            if ((donor_mask & pair_bits) != pair_bits && (receiver_mask & pair_bits) != pair_bits)
                continue;
            if (nbr_h[a] == nbr_h[b])
                continue;

            int upper = (nbr_h[a] > nbr_h[b]) ? a : b;
            int lower = (upper == a) ? b : a;
            int2 upper_off = neighbor_offset(upper);

            if (edge_outlets && is_raster_border(x + upper_off.x, y + upper_off.y, nx, ny))
                continue;
            if ((donor_mask & pair_bits) == pair_bits)
                wait_mask &= ~(1u << upper);
            if ((receiver_mask & pair_bits) == pair_bits)
                tell_mask &= ~(1u << lower);
        }

        // Absent or pruned donors start pre-set to 1 so 0xFF means "all donors done".
        uint32_t initial_arrived = 0xFFu ^ wait_mask;
        state[cell_idx] = pack_cell_state(initial_arrived, donor_mask, tell_mask);
        reinterpret_cast<uint32_t *>(publication)[cell_idx] = PENDING_BITS;

        // Fill (nx + 1) apron floats before and after the publication array so out-of-bounds
        // neighbor reads on the top/bottom map edges always read valid -1.0f values.
        if (cell_idx <= nx)
        {
            publication[cell_idx - nx - 1] = PENDING_VAL;
            publication[nx * ny + cell_idx] = PENDING_VAL;
            if (ny == 1 && cell_idx == 0)
            {
                publication[-1] = PENDING_VAL;
                publication[2 * nx] = PENDING_VAL;
            }
        }

        if (donor_mask == 0)
        {
            uint32_t masks = (tell_mask << 8) | donor_mask;
            source_entry = pack_tile_entry(x & TILE_MASK, y & TILE_MASK, masks);
            local_source_slot = atomicAdd(&block_source_count, 1);
            is_source = true;
        }
    }
    __syncthreads();

    // Step D: Write this 16x16 block's source cells to Epoch 0's tile queue
    int tile = (block_y0 >> TILE_BITS) * tiles_x + (block_x0 >> TILE_BITS);
    if (tid == 0)
    {
        int base = 0;
        if (block_source_count > 0)
        {
            base = atomicAdd(tile_waiting_counts(meta, 0, g) + tile, block_source_count);
            if (base == 0)
            {
                epoch_tile_list(meta, 0, g)[atomicAdd(meta, 1)] = tile;
            }
        }
        tile_source_offset = base;
    }
    __syncthreads();

    if (is_source)
    {
        queue[tile_queue_offset(0, tile, g) + tile_source_offset + local_source_slot] = source_entry;
    }
}

// ============================================================================
// 6. Throughput Handoff Heuristic & Flow Gather
// ============================================================================

__device__ __forceinline__ int calc_gather_passes(int cells)
{
    return (cells + GATHER_THREADS - 1) / GATHER_THREADS;
}

__device__ __forceinline__ int calc_tell_passes(int cells)
{
    return (4 * cells + TELL_THREADS - 1) / TELL_THREADS;
}

// Analytical handoff cost model: estimates whether finishing the shrinking wavefront
// in a single-block global Kahn loop (`hybrid_tail`) beats another multi-block epoch.
// Compares the previous epoch's critical-path pass cost (launch/barrier overhead `9u`
// plus the slowest block's gather/tell passes) against the estimated passes a single
// block would need for the same `solved` cells across `waves`, and also requires that
// epoch throughput has dropped below 25% of peak (confirming we are in the long tail).
__device__ bool should_switch_to_tail(int epoch, const uint32_t *trace)
{
    if (epoch == 0)
        return false;
    if (epoch > MAX_TRACE_EPOCHS)
        return true;

    const uint32_t *prev = trace + (epoch - 1) * TRACE_STRIDE;
    uint32_t solved = prev[TRACE_SOLVED];
    uint32_t waves = prev[TRACE_MAX_WAVES];
    if (waves == 0)
        return false;

    uint32_t peak = max(load_relaxed(trace + TRACE_PEAK_SOLVED), solved);
    uint32_t single_block_passes = max(1u, (solved + BLFS_BATCH_CAP * waves - 1) / (BLFS_BATCH_CAP * waves));
    // 9u accounts for fixed per-epoch kernel launch and grid-barrier overhead (in pass units).
    uint32_t multi_block_passes = 9u + max(prev[TRACE_MAX_GATHERS], prev[TRACE_MAX_TELLS]);

    return (multi_block_passes > waves * single_block_passes) && (4u * solved < peak);
}

__device__ bool check_epoch_handoff(int epoch, const int *meta, uint32_t *trace)
{
    int active_tiles = meta[epoch % 3];
    if (epoch >= 2 && active_tiles <= MAX_TAIL_TILES && should_switch_to_tail(epoch, trace))
    {
        if (blockIdx.x == 0)
            atomicExch(trace + TRACE_HANDOFF_EPOCH, epoch + 1);
        return true;
    }
    if (blockIdx.x == 0 && epoch > 0 && epoch <= MAX_TRACE_EPOCHS)
    {
        atomicMax(trace + TRACE_PEAK_SOLVED, trace[(epoch - 1) * TRACE_STRIDE + TRACE_SOLVED]);
    }
    return false;
}

// Sums incoming flow from all 8 neighbors and writes the cell's final drainage.
// Intentionally branchless: all 10 global loads (2 float4 weights + 8 neighbor
// publications) are issued unconditionally in a single basic block so the GPU
// overlaps them in flight with full ILP. Neighbor publications are L1/L2-hot
// from prior waves in the same tile, whereas gating loads on `all_donors` (or
// `w[d] != 0`) introduces hard branches around the inline-PTX loads, breaks ILP,
// and slows down latency-bound worst-case DEMs by ~15-24%. Non-donor weights
// are 0.0f so their products contribute 0.0f cleanly.
__device__ __forceinline__ void gather_cell_flow(
    int cell_idx, const float4 *weights, float *publication, float rain, int *meta, int nx)
{
    float4 w_lo = weights[2 * cell_idx];
    float4 w_hi = weights[2 * cell_idx + 1];
    float w[8] = {w_lo.x, w_lo.y, w_lo.z, w_lo.w, w_hi.x, w_hi.y, w_hi.z, w_hi.w};

    auto *pub_bits = reinterpret_cast<uint32_t *>(publication);
    float nbr_flow[8];

#pragma unroll
    for (int d = 0; d < 8; ++d)
    {
        int2 off = neighbor_offset(d);
        nbr_flow[d] = load_publication_weak(pub_bits, cell_idx + off.y * nx + off.x);
    }

    float total = rain;
#pragma unroll
    for (int d = 0; d < 8; ++d)
    {
        total += nbr_flow[d] * w[d];
    }

    // Guard against both NaN (!(NaN < x) is true) and near-FLT_MAX overflow.
    if (!(total < 3.0e38f))
    {
        atomicOr(meta + META_ERROR_FLAGS, ERROR_FLAG_NONFINITE);
    }
    store_publication_weak(pub_bits, cell_idx, total);
}

// Fans out a cell's 8-bit `tell_mask` (one bit per D8 neighbor direction 0..7)
// across 4 parallel tasks (`part` in {0, 1, 2, 3}) so up to 4 tell threads can
// notify a single cell's receivers concurrently:
//   - `bits &= (bits - 1u)` clears the lowest set bit.
//   - `__ffs(bits) - 1` returns the 0-based D8 direction of the lowest set bit.
//   - Parts 0, 1, 2 skip 0, 1, 2 set bits and notify the 1st, 2nd, 3rd receiver.
//   - Part 3 skips 3 set bits and notifies the 4th through 8th receivers (rare
//     after transitive reduction, which prunes most adjacent receiver pairs).
template <typename NotifyDirFn>
__device__ __forceinline__ void dispatch_tell_partition(
    uint32_t tell_mask, int part, NotifyDirFn notify_dir)
{
    uint32_t bits = tell_mask;
    if (part > 0)
        bits &= (bits - 1u);
    if (part > 1)
        bits &= (bits - 1u);
    if (part > 2)
        bits &= (bits - 1u);
    if (!bits)
        return;

    notify_dir(__ffs(bits) - 1);
    if (part == 3)
    {
        for (bits &= (bits - 1u); bits; bits &= (bits - 1u))
        {
            notify_dir(__ffs(bits) - 1);
        }
    }
}

// ============================================================================
// 7. Kernel 2: Tiled Epoch Execution (`hybrid_epoch`)
// ============================================================================

struct TileVisit
{
    uint32_t *state;
    const float4 *weights;
    float *publication;
    uint32_t *queue;
    int *meta;
    uint32_t *ring;
    int *wave_counter;
    int counter_bias;
    GridInfo g;
    float rain;
    int epoch;
    int origin_x;
    int origin_y;
    int initial_queue_offset;
    int spill_queue_offset;

    // Ring/spill storage invariant:
    //   Slots written during a wave with `write_ring_base = head` go to `ring` if
    //   `slot < write_ring_base + EPOCH_RING_SIZE`, else they spill to `queue[spill_queue_offset + slot]`.
    //   Because a BLFS-capped wave can leave unconsumed entries from the previous wave
    //   alongside newly written entries from the current wave, `split_pos` separates the
    //   two ranges: slots < split_pos were written under `prev_ring_base`, while
    //   slots >= split_pos were written under `ring_base`.
    __device__ __forceinline__ uint32_t read_ring_or_spill(int pos, int ring_base) const
    {
        return (pos < ring_base + EPOCH_RING_SIZE)
                   ? ring[pos & (EPOCH_RING_SIZE - 1)]
                   : queue[spill_queue_offset + pos];
    }

    __device__ __forceinline__ uint32_t read_queued(
        int pos, int ring_base, int split_pos, int prev_ring_base) const
    {
        return read_ring_or_spill(pos, (pos < split_pos) ? prev_ring_base : ring_base);
    }

    __device__ __forceinline__ void notify_receiver(uint32_t entry, int dir, int write_ring_base) const
    {
        int2 off = neighbor_offset(dir);
        int local_x = (int)(entry & 0xFFu) + off.x;
        int local_y = (int)((entry >> 8) & 0xFFu) + off.y;

        bool crosses_tile = ((uint32_t)local_x > TILE_MASK) || ((uint32_t)local_y > TILE_MASK);
        int gx = origin_x + local_x;
        int gy = origin_y + local_y;

        // Cross-tile synchronization invariant:
        // If this notification crosses out of the current 128x128 tile, we set `epoch_flag`
        // (bit 24 + epoch%8) atomically alongside `donor_bit`. Even if a *later* donor of
        // the same receiver runs inside the receiver's own tile during this same epoch,
        // it will see `prev_state & epoch_flag` set and defer the receiver to `epoch + 1`.
        // That guarantees the receiver only gathers after the grid barrier following this
        // epoch, so cross-block writes to `publication` are always visible without fences.
        // 0x80u >> dir == 1u << opposite_dir(dir) == 1u << (7 - dir)
        uint32_t donor_bit = 0x80u >> dir;
        uint32_t epoch_flag = 1u << (24 + (epoch & 7));
        uint32_t prev_state = atomicOr(state + gy * g.nx + gx, donor_bit | (crosses_tile ? epoch_flag : 0u));

        // Check if this was the final missing donor
        if ((prev_state & 0xFFu) != (0xFFu ^ donor_bit))
            return;

        uint32_t masks = (prev_state >> 8) & 0xFFFFu;
        if (crosses_tile || (prev_state & epoch_flag))
        {
            enqueue_for_epoch(gx, gy, masks, epoch + 1, queue, meta, g);
            return;
        }

        // Convert monotonic ping-pong counter into global wave-queue slot index
        int slot = atomicAdd(wave_counter, 1) + counter_bias;
        uint32_t ready_entry = pack_tile_entry(local_x, local_y, masks);
        if (slot < write_ring_base + EPOCH_RING_SIZE)
        {
            ring[slot & (EPOCH_RING_SIZE - 1)] = ready_entry;
        }
        else
        {
            queue[spill_queue_offset + slot] = ready_entry;
        }
    }

    // Dispatches this tile entry's pruned outgoing directions for partition `part` (0..3).
    __device__ __forceinline__ void notify_partition(uint32_t entry, int part, int write_ring_base) const
    {
        dispatch_tell_partition(entry >> 24, part, [&](int dir) {
            notify_receiver(entry, dir, write_ring_base);
        });
    }

    // Executes one wave with concurrent gather and tell (no intra-wave barrier):
    //   - Threads 0..63   (`GATHER_THREADS`) sum donor flow and write `publication[cell]`.
    //   - Threads 64..255 (`TELL_THREADS`)   notify each cell's receivers in parallel.
    // Why this is race-free: any receiver unlocked by a tell thread is either pushed into
    // this block's ring/spill queue (not read until after `__syncthreads()` at the start
    // of the next wave, once all gather writes are complete) or deferred to `epoch + 1`
    // across a kernel boundary.
    __device__ void run_wave(
        int count, bool from_ring, int head, int ring_base, int write_ring_base,
        int split_pos = 0, int prev_ring_base = 0) const
    {
        int tid = threadIdx.x;
        if (tid < GATHER_THREADS)
        {
            for (int i = tid; i < count; i += GATHER_THREADS)
            {
                uint32_t entry = from_ring
                                     ? read_queued(head + i, ring_base, split_pos, prev_ring_base)
                                     : queue[initial_queue_offset + i];
                int gx = origin_x + (int)(entry & 0xFFu);
                int gy = origin_y + (int)((entry >> 8) & 0xFFu);
                gather_cell_flow(gy * g.nx + gx, weights, publication, rain, meta, g.nx);
            }
        }
        else
        {
            for (int task = tid - GATHER_THREADS; task < count * 4; task += TELL_THREADS)
            {
                int i = task >> 2;
                int part = task & 3;
                uint32_t entry = from_ring
                                     ? read_queued(head + i, ring_base, split_pos, prev_ring_base)
                                     : queue[initial_queue_offset + i];
                notify_partition(entry, part, write_ring_base);
            }
        }
    }
};

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS) hybrid_epoch(
    uint32_t *state, const float4 *weights, float *publication,
    const float *rain, uint32_t *queue, int *meta, uint32_t *trace,
    int nx, int ny, int tiles_x, int total_tiles)
{
    __shared__ uint32_t ring[EPOCH_RING_SIZE];
    __shared__ int wave_counters[2];
    __shared__ int tile_id;
    __shared__ int initial_count;
    __shared__ int current_epoch;

    const GridInfo g{nx, ny, tiles_x, total_tiles};
    const int tid = threadIdx.x;

    // CUDA Graph compatibility: the host replays cached graphs of `hybrid_epoch` with
    // identical arguments (no `epoch` parameter). Each block therefore tracks its own
    // monotonic epoch ticket in `trace[TRACE_BLOCK_TICKETS + blockIdx.x]` and exits
    // immediately if the solver has already finished or handed off to the tail kernel.
    // Thread 0 claims the block's epoch ticket and checks if this block has a tile to process
    if (tid == 0)
    {
        bool already_done = load_relaxed(trace + TRACE_HANDOFF_EPOCH) != 0 ||
                            load_relaxed(reinterpret_cast<uint32_t *>(meta + META_SOLVED_CELLS)) == (uint32_t)(nx * ny);

        int epoch = 0;
        if (!already_done)
        {
            uint32_t *ticket = trace + TRACE_BLOCK_TICKETS + blockIdx.x;
            epoch = *ticket;
            *ticket = epoch + 1;
            current_epoch = epoch;
            already_done = check_epoch_handoff(epoch, meta, trace);
        }

        initial_count = 0;
        if (!already_done)
        {
            if (blockIdx.x == 0)
            {
                meta[(epoch + 2) % 3] = 0; // Clear tile count for two epochs ahead
            }
            if ((int)blockIdx.x < meta[epoch % 3])
            {
                tile_id = epoch_tile_list(meta, epoch % 3, g)[blockIdx.x];
                initial_count = atomicExch(tile_waiting_counts(meta, epoch & 1, g) + tile_id, 0);
            }
            wave_counters[0] = 0;
            wave_counters[1] = 0;
        }
    }
    __syncthreads();

    const int first_wave_cells = initial_count;
    if (first_wave_cells == 0)
        return;

    const int epoch = current_epoch;
    const int tile = tile_id;
    const int shift = quarter_tile_shift(epoch);

    TileVisit visit;
    visit.state = state;
    visit.weights = weights;
    visit.publication = publication;
    visit.queue = queue;
    visit.meta = meta;
    visit.ring = ring;
    visit.wave_counter = wave_counters;
    visit.counter_bias = 0;
    visit.g = g;
    visit.rain = *rain;
    visit.epoch = epoch;
    visit.origin_x = ((tile % tiles_x) << TILE_BITS) - shift;
    visit.origin_y = ((tile / tiles_x) << TILE_BITS) - shift;
    visit.initial_queue_offset = tile_queue_offset(epoch & 1, tile, g);
    visit.spill_queue_offset = visit.initial_queue_offset + first_wave_cells;

    // Wave 1 consumes the initial cells queued into this tile from previous epochs
    visit.run_wave(first_wave_cells, false, 0, 0, 0);

    int head = 0, tail = 0;
    int ring_base = 0, prev_ring_base = 0, split_pos = 0;
    int waves = 1;
    int gathers = calc_gather_passes(first_wave_cells);
    int tells = calc_tell_passes(first_wave_cells);

    // Ping-pong between two monotonic counters so only one __syncthreads() is needed per wave.
    // `counter_bias = tail - last_seen[active_counter]` maps each atomicAdd delta onto [tail, ...).
    int active_counter = 0;
    int last_seen[2] = {0, 0};

    for (;;)
    {
        __syncthreads();

        int count = wave_counters[active_counter];
        tail += count - last_seen[active_counter];
        last_seen[active_counter] = count;
        active_counter ^= 1;

        if (head >= tail)
            break;

        // Defer remaining wavefront to the next epoch if this tile hits the wave cap
        if (waves >= MAX_WAVES_PER_VISIT)
        {
            for (int i = head + tid; i < tail; i += BLOCK_THREADS)
            {
                uint32_t entry = visit.read_queued(i, ring_base, split_pos, prev_ring_base);
                int gx = visit.origin_x + (int)(entry & 0xFFu);
                int gy = visit.origin_y + (int)((entry >> 8) & 0xFFu);
                enqueue_for_epoch(gx, gy, entry >> 16, epoch + 1, queue, meta, g);
            }
            break;
        }

        ++waves;
        int queued = tail - head;
        int batch = (queued > BLFS_BATCH_CAP && queued <= BLFS_THRESHOLD) ? BLFS_BATCH_CAP : queued;

        gathers += calc_gather_passes(batch);
        tells += calc_tell_passes(batch);

        visit.wave_counter = &wave_counters[active_counter];
        visit.counter_bias = tail - last_seen[active_counter];
        // Passing `head` as `write_ring_base` anchors newly produced children to the
        // oldest still-live slot so ring writes cannot overwrite unread entries in [head, tail).
        visit.run_wave(batch, true, head, ring_base, head, split_pos, prev_ring_base);

        prev_ring_base = ring_base;
        split_pos = tail;
        ring_base = head;
        head += batch;
    }

    if (tid == 0)
    {
        atomicAdd(meta + META_SOLVED_CELLS, first_wave_cells + head);
        atomicMax(meta + META_EPOCHS_USED, epoch + 1);
        if (epoch < MAX_TRACE_EPOCHS)
        {
            uint32_t *row = trace + epoch * TRACE_STRIDE;
            atomicAdd(row + TRACE_SOLVED, first_wave_cells + head);
            atomicMax(row + TRACE_MAX_WAVES, waves);
            atomicMax(row + TRACE_MAX_GATHERS, gathers);
            atomicMax(row + TRACE_MAX_TELLS, tells);
        }
    }
}

// ============================================================================
// 8. Kernels 3 & 4: Single-Block Global Tail (`hybrid_tail` / `hybrid_tail_wide`)
// ============================================================================

// Dual-mode global FIFO for the single-block tail solver:
//   - Compact (`WIDE_RASTER == false`, <= 2^24 cells / <= 4K): packs the 24-bit cell index
//     and 8-bit `tell_mask` into a single 32-bit word (`cell_idx | (tell_mask << 24)`).
//   - Wide (`WIDE_RASTER == true`, > 2^24 cells / 8K+): uses all 32 bits for `cell_idx`
//     and stores `tell_mask` in a parallel shared-memory byte array (reloading it from
//     `state[cell_idx]` if an entry spilled out of the shared ring into global memory).
template <bool WIDE_RASTER>
struct GlobalTailQueue
{
    uint32_t *ring;
    uint8_t *ring_tell_masks; // Used only when WIDE_RASTER is true (> 2^24 cells)
    uint32_t *spill;
    uint32_t *state;

    __device__ __forceinline__ void push(int slot, uint32_t cell_idx, uint32_t tell_mask, int ring_base) const
    {
        uint32_t packed = WIDE_RASTER ? cell_idx : (cell_idx | (tell_mask << 24));
        if (slot < ring_base + TAIL_RING_SIZE)
        {
            int r_idx = slot & (TAIL_RING_SIZE - 1);
            ring[r_idx] = packed;
            if (WIDE_RASTER)
                ring_tell_masks[r_idx] = (uint8_t)tell_mask;
        }
        else
        {
            spill[slot] = packed;
        }
    }

    __device__ __forceinline__ uint32_t read_entry(int slot, int ring_base) const
    {
        return (slot < ring_base + TAIL_RING_SIZE)
                   ? ring[slot & (TAIL_RING_SIZE - 1)]
                   : spill[slot];
    }

    __device__ __forceinline__ uint32_t extract_cell(uint32_t entry) const
    {
        return WIDE_RASTER ? entry : (entry & TAIL_CELL_MASK);
    }

    __device__ __forceinline__ uint32_t extract_tell_mask(int slot, int ring_base, uint32_t entry) const
    {
        if (!WIDE_RASTER)
            return entry >> 24;
        if (slot < ring_base + TAIL_RING_SIZE)
            return ring_tell_masks[slot & (TAIL_RING_SIZE - 1)];
        return (load_relaxed(state + entry) >> 16) & 0xFFu;
    }

    __device__ __forceinline__ void notify(
        int cell_idx, int dir, int nx, int write_ring_base, int *wave_counter, int counter_bias) const
    {
        int2 off = neighbor_offset(dir);
        int nbr_idx = cell_idx + off.y * nx + off.x;
        // 0x80u >> dir == 1u << opposite_dir(dir) == 1u << (7 - dir)
        uint32_t donor_bit = 0x80u >> dir;

        uint32_t prev_state = atomicOr(state + nbr_idx, donor_bit);
        if ((prev_state & 0xFFu) == (0xFFu ^ donor_bit))
        {
            int slot = atomicAdd(wave_counter, 1) + counter_bias;
            push(slot, (uint32_t)nbr_idx, (prev_state >> 16) & 0xFFu, write_ring_base);
        }
    }
};

template <bool WIDE_RASTER>
__device__ __forceinline__ void run_tail(
    uint32_t *state, const float4 *weights, float *publication,
    const float *rain, uint32_t *queue, int *meta, uint32_t *trace, int *stats,
    int batch_epoch, int nx, int ny, int tiles_x, int total_tiles)
{
    __shared__ uint32_t ring[TAIL_RING_SIZE];
    __shared__ uint8_t ring_tell_masks[WIDE_RASTER ? TAIL_RING_SIZE : 1];
    __shared__ int tile_ids[MAX_TAIL_TILES];
    __shared__ int tile_offsets[MAX_TAIL_TILES];
    __shared__ int handoff_epoch;
    __shared__ int num_listed_tiles;
    __shared__ int wave_counters[2];

    const GridInfo g{nx, ny, tiles_x, total_tiles};
    const int tid = threadIdx.x;

    // Step A: Decide whether the tail should take over now
    if (tid == 0)
    {
        int fired = trace[TRACE_HANDOFF_EPOCH];
        handoff_epoch = fired ? (fired - 1) : batch_epoch;

        int available_tiles = meta[handoff_epoch % 3];
        bool should_take = (meta[META_SOLVED_CELLS] < nx * ny) &&
                           (available_tiles > 0) &&
                           (available_tiles <= MAX_TAIL_TILES) &&
                           (stats[STAT_TAIL_RAN] == 0);

        if (!fired)
        {
            if (handoff_epoch > 0 && handoff_epoch <= MAX_TRACE_EPOCHS)
            {
                stats[STAT_LAST_EPOCH_SOLVED] = trace[(handoff_epoch - 1) * TRACE_STRIDE + TRACE_SOLVED];
            }
            should_take = should_take && should_switch_to_tail(handoff_epoch, trace);
        }

        num_listed_tiles = should_take ? available_tiles : 0;
        if (should_take)
        {
            meta[handoff_epoch % 3] = 0; // Claim the epoch list so subsequent epoch blocks exit immediately
        }
    }
    __syncthreads();

    const int listed_tiles = num_listed_tiles;
    if (listed_tiles == 0)
        return;

    // Step B: Gather all waiting cells from all active tiles into one flat global queue
    for (int i = tid; i < listed_tiles; i += BLOCK_THREADS)
    {
        int tile = epoch_tile_list(meta, handoff_epoch % 3, g)[i];
        tile_ids[i] = tile;
        tile_offsets[i] = atomicExch(tile_waiting_counts(meta, handoff_epoch & 1, g) + tile, 0);
    }
    __syncthreads();

    if (tid == 0)
    {
        int total_waiting = 0;
        for (int i = 0; i < listed_tiles; ++i)
        {
            int count = tile_offsets[i];
            tile_offsets[i] = total_waiting;
            total_waiting += count;
        }
        wave_counters[0] = total_waiting;
        wave_counters[1] = 0;
    }
    __syncthreads();

    // Reuse the inactive epoch queue bank as spill space for the global tail FIFO
    const GlobalTailQueue<WIDE_RASTER> fifo{
        ring, ring_tell_masks, queue + tile_queue_offset((handoff_epoch & 1) ^ 1, 0, g), state};

    const int initial_cells = wave_counters[0];
    const int shift = quarter_tile_shift(handoff_epoch);

    for (int slot = tid; slot < initial_cells; slot += BLOCK_THREADS)
    {
        // Binary search to find which tile owns `slot`
        int lo = 0, hi = listed_tiles;
        while (hi - lo > 1)
        {
            int mid = (lo + hi) >> 1;
            if (tile_offsets[mid] <= slot)
                lo = mid;
            else
                hi = mid;
        }
        int tile = tile_ids[lo];
        uint32_t entry = queue[tile_queue_offset(handoff_epoch & 1, tile, g) + (slot - tile_offsets[lo])];

        int gx = ((tile % tiles_x) << TILE_BITS) - shift + (int)(entry & 0xFFu);
        int gy = ((tile / tiles_x) << TILE_BITS) - shift + (int)((entry >> 8) & 0xFFu);
        fifo.push(slot, (uint32_t)(gy * nx + gx), entry >> 24, 0);
    }

    // Step C: Run global Kahn waves until the entire graph finishes
    const float rain_val = *rain;
    int head = 0, tail = 0;
    int ring_base = 0, prev_ring_base = 0, split_pos = 0;
    int waves = 0;
    int active_counter = 0;
    int last_seen[2] = {0, 0};

    for (;;)
    {
        __syncthreads();

        int count = wave_counters[active_counter];
        tail += count - last_seen[active_counter];
        last_seen[active_counter] = count;
        active_counter ^= 1;

        if (head >= tail)
            break;

        ++waves;
        int queued = tail - head;
        int batch = (queued > BLFS_BATCH_CAP && queued <= BLFS_THRESHOLD) ? BLFS_BATCH_CAP : queued;

        int *next_counter = &wave_counters[active_counter];
        int counter_bias = tail - last_seen[active_counter];

        if (tid < GATHER_THREADS)
        {
            for (int slot = head + tid; slot < head + batch; slot += GATHER_THREADS)
            {
                int entry_ring_base = (slot < split_pos) ? prev_ring_base : ring_base;
                int cell_idx = (int)fifo.extract_cell(fifo.read_entry(slot, entry_ring_base));
                gather_cell_flow(cell_idx, weights, publication, rain_val, meta, nx);
            }
        }
        else
        {
            for (int task = tid - GATHER_THREADS; task < 4 * batch; task += TELL_THREADS)
            {
                int slot = head + (task >> 2);
                int part = task & 3;
                int entry_ring_base = (slot < split_pos) ? prev_ring_base : ring_base;

                uint32_t entry = fifo.read_entry(slot, entry_ring_base);
                uint32_t tell_mask = fifo.extract_tell_mask(slot, entry_ring_base, entry);
                int cell_idx = (int)fifo.extract_cell(entry);
                dispatch_tell_partition(tell_mask, part, [&](int dir) {
                    fifo.notify(cell_idx, dir, nx, head, next_counter, counter_bias);
                });
            }
        }

        prev_ring_base = ring_base;
        ring_base = head;
        split_pos = tail;
        head += batch;
    }

    if (tid == 0)
    {
        meta[META_SOLVED_CELLS] += head;
        stats[STAT_TAIL_RAN] = 1;
        stats[STAT_TAIL_WAVES] = waves;
    }
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS) hybrid_tail(
    uint32_t *state, const float4 *weights, float *publication,
    const float *rain, uint32_t *queue, int *meta, uint32_t *trace, int *stats,
    int batch_epoch, int nx, int ny, int tiles_x, int total_tiles)
{
    run_tail<false>(state, weights, publication, rain, queue, meta, trace, stats, batch_epoch, nx, ny, tiles_x, total_tiles);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS) hybrid_tail_wide(
    uint32_t *state, const float4 *weights, float *publication,
    const float *rain, uint32_t *queue, int *meta, uint32_t *trace, int *stats,
    int batch_epoch, int nx, int ny, int tiles_x, int total_tiles)
{
    run_tail<true>(state, weights, publication, rain, queue, meta, trace, stats, batch_epoch, nx, ny, tiles_x, total_tiles);
}

// ============================================================================
// 9. Kernel 5: Host Readback Snapshot (`hybrid_snapshot`)
// ============================================================================

// Packs 6 int32 status words into a single contiguous buffer for async D2H copy:
//   [0] META_SOLVED_CELLS      [3] STAT_LAST_EPOCH_SOLVED
//   [1] META_EPOCHS_USED       [4] STAT_TAIL_WAVES
//   [2] META_ERROR_FLAGS       [5] STAT_TAIL_RAN
extern "C" __global__ void hybrid_snapshot(const int *meta, const int *stats, int *snapshot)
{
    int tid = threadIdx.x;
    if (tid < 3)
    {
        snapshot[tid] = meta[META_SOLVED_CELLS + tid];
        snapshot[tid + 3] = stats[tid];
    }
}
