// Benchmark baseline port for reproducible comparison only.
//
// YuenyeungSpTRSV Grid Port for MFD Flow Accumulation
// Adapted from: F. Zhang, J. Su, W. Liu, B. He, R. Wu, X. Du, R. Wang,
// "YuenyeungSpTRSV: A Thread-Level and Warp-Level Fusion Synchronization-Free
// Sparse Triangular Solve", IEEE TPDS 2021 (reference repo: JiyaSu/YuenyeungSpTRSV,
// MIT License).
//
// MFD accumulation is a unit lower-triangular solve, (I - W) a = rain, once
// cells are ordered strictly donors-first (descending elevation). Following
// YuenyeungSpTRSV's thread-level / warp-level fusion design: rows are cut into
// 32-row chunks; chunks whose mean row length (donors + diagonal) reaches the
// fusion threshold are warp-level (1 warp per row), while shorter chunks are
// thread-level (1 lane per row). Warps dynamically claim slots in order via an
// atomic counter and poll donor publications synchronization-free.

using uint32_t = unsigned int;

#define YY_PENDING 0xBF800000u
#define YY_SPIN_LIMIT (1 << 24)

__constant__ int YY_DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
__constant__ int YY_DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

__device__ __forceinline__ bool yy_border(int x, int y, int nx, int ny) {
    return x == 0 || y == 0 || x == nx - 1 || y == ny - 1;
}
__device__ __forceinline__ float yy_slope(float hi, float lo, int d) {
    float drop = hi - lo;
    return ((0xA5u >> d) & 1u) ? drop * 0.7071067811865475f : drop;
}

// Halo-cached D8 MFD routing: computes incoming weights, row lengths (donors+1),
// and initializes every cell's publication word to YY_PENDING (-1.0f).
extern "C" __global__ void __launch_bounds__(256) yy_route(
    const float* __restrict__ z,
    float4* __restrict__ weights,
    uint32_t* __restrict__ publication,
    int* __restrict__ entries,
    int* __restrict__ error,
    int nx, int ny, int edge_outlets
) {
    __shared__ float halo_z[20 * 20];
    __shared__ float out_slope_sum[18 * 18];

    const int bx0 = blockIdx.x * 16;
    const int by0 = blockIdx.y * 16;
    const int tid = threadIdx.x;

    for (int i = tid; i < 400; i += 256) {
        int gx = bx0 + (i % 20) - 2;
        int gy = by0 + (i / 20) - 2;
        halo_z[i] = (gx >= 0 && gx < nx && gy >= 0 && gy < ny)
                  ? z[gy * nx + gx]
                  : __uint_as_float(0x7F800000u);
    }
    __syncthreads();

    for (int i = tid; i < 324; i += 256) {
        int hx = (i % 18) + 1;
        int hy = (i / 18) + 1;
        int gx = bx0 + hx - 2;
        int gy = by0 + hy - 2;
        float ch = halo_z[hy * 20 + hx];
        bool can_drain = isfinite(ch) && !(edge_outlets && yy_border(gx, gy, nx, ny));
        float sum_s = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float nh = halo_z[(hy + YY_DY[d]) * 20 + (hx + YY_DX[d])];
            if (can_drain && ch > nh) sum_s += yy_slope(ch, nh, d);
        }
        out_slope_sum[i] = sum_s;
    }
    __syncthreads();

    const int lx = tid & 15;
    const int ly = tid >> 4;
    const int x = bx0 + lx;
    const int y = by0 + ly;

    if (x < nx && y < ny) {
        const int idx = y * nx + x;
        const float h = halo_z[(ly + 2) * 20 + (lx + 2)];
        if (!isfinite(h) || !isfinite(out_slope_sum[(ly + 1) * 18 + (lx + 1)])) {
            atomicOr(error, 2);
        }
        float w[8];
        int donors = 0;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float oh = halo_z[(ly + 2 + YY_DY[d]) * 20 + (lx + 2 + YY_DX[d])];
            w[d] = 0.0f;
            if (isfinite(oh) && !(edge_outlets && yy_border(x + YY_DX[d], y + YY_DY[d], nx, ny)) && oh > h) {
                float sum_s = out_slope_sum[(ly + 1 + YY_DY[d]) * 18 + (lx + 1 + YY_DX[d])];
                w[d] = yy_slope(oh, h, 7 - d) / sum_s;
                ++donors;
            }
        }
        weights[2 * idx] = make_float4(w[0], w[1], w[2], w[3]);
        weights[2 * idx + 1] = make_float4(w[4], w[5], w[6], w[7]);
        entries[idx] = donors + 1;
        publication[idx] = YY_PENDING;
    }
}

__device__ __forceinline__ bool yy_poll(
    const volatile uint32_t* publication, int cell, float& value, int* error
) {
    uint32_t bits;
    int spins = 0;
    while ((bits = publication[cell]) == YY_PENDING) {
        if (++spins > YY_SPIN_LIMIT) {
            atomicOr(error, 4);
            return false;
        }
    }
    value = __uint_as_float(bits);
    return true;
}

// Single-launch fused solve: 32 warps/block (1024 threads), 1 warp per slot.
extern "C" __global__ void __launch_bounds__(1024) yy_solve(
    const int* __restrict__ warp_num, int slots,
    const int* __restrict__ order,
    const float* __restrict__ weights,
    uint32_t* __restrict__ publication_words,
    float rain, int* __restrict__ extractor, int* __restrict__ error, int nx
) {
    const uint32_t all = 0xFFFFFFFFu;
    volatile uint32_t* publication = publication_words;
    const int lane = threadIdx.x & 31;

    int slot = 0;
    if (lane == 0) slot = atomicAdd(extractor, 1);
    slot = __shfl_sync(all, slot, 0);
    if (slot >= slots) return;

    const int start = warp_num[slot];
    const int end = warp_num[slot + 1];

    if (end - start > 1) {
        // Thread-level path (CapelliniSpTRSV): 1 lane per row
        int row = start + lane;
        if (row >= end) return;
        int id = order[row];
        const float* w = weights + 8 * id;
        float sum = rain;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float weight = w[d];
            if (weight == 0.0f) continue;
            float value;
            if (!yy_poll(publication, id + YY_DY[d] * nx + YY_DX[d], value, error)) return;
            sum += value * weight;
        }
        if (!(sum < 3.0e38f)) atomicOr(error, 2);
        __threadfence();
        publication[id] = __float_as_uint(sum);
        return;
    }

    // Warp-level path: 1 warp per row, lane d polls donor in direction d
    const int id = order[start];
    float value = 0.0f;
    float weight = 0.0f;
    bool ok = true;
    if (lane < 8) {
        weight = weights[8 * id + lane];
        if (weight != 0.0f) {
            ok = yy_poll(publication, id + YY_DY[lane] * nx + YY_DX[lane], value, error);
        }
    }
    bool gave_up = __any_sync(all, !ok);
    float sum = rain;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        float v = __shfl_sync(all, value, d);
        float wd = __shfl_sync(all, weight, d);
        if (wd != 0.0f) sum += v * wd;
    }
    if (lane == 0 && !gave_up) {
        if (!(sum < 3.0e38f)) atomicOr(error, 2);
        __threadfence();
        publication[id] = __float_as_uint(sum);
    }
}
