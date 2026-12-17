// Benchmark baseline port for reproducible comparison only.
//
// Fine-Grained Domain Decomposition MFD Baseline
// Adapted from: A. Gondhalekar, K. Haugen, T. Gibson, W.-c. Feng,
// "Mapping Sparse Triangular Solves to GPUs via Fine-grained Domain
// Decomposition", arXiv:2508.04917 / SIAM PP 2026.
//
// Each non-overlapping 32x32 subdomain fits entirely in GPU shared memory
// (s_acc[34x34] + s_deg[32x32] + s_init_deg[32x32] + s_q[1024] = 11.8 KB).
// All intra-subdomain gathers, writes, and dependency updates are sync-free
// in shared memory; inter-subdomain dependencies resolve across compacted
// CUDA Graph rounds.

using uint32_t = unsigned int;
using uint16_t = unsigned short;
using uint8_t = unsigned char;

__constant__ int DD_DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
__constant__ int DD_DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

__device__ __forceinline__ bool dd_border(int x, int y, int nx, int ny) {
    return x == 0 || y == 0 || x == nx - 1 || y == ny - 1;
}
__device__ __forceinline__ float dd_slope(float hi, float lo, int d) {
    float drop = hi - lo;
    return ((0xA5u >> d) & 1u) ? drop * 0.7071067811865475f : drop;
}

__device__ __forceinline__ int dd_load_acquire_s32(const int* ptr) {
#if __CUDA_ARCH__ >= 700
    int val;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
#else
    return *reinterpret_cast<const volatile int*>(ptr);
#endif
}

__device__ __forceinline__ float dd_load_cg_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ int dd_atomic_sub_acq_rel(int* ptr, int delta) {
#if __CUDA_ARCH__ >= 700
    int old;
    int neg = -delta;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(old) : "l"(ptr), "r"(neg) : "memory");
    return old;
#else
    __threadfence();
    return atomicSub(ptr, delta);
#endif
}

__device__ __forceinline__ int dd_warp_alloc(int* counter) {
    unsigned int active = __activemask();
    int leader = __ffs(active) - 1;
    int lane = threadIdx.x & 31;
    int rank = __popc(active & ((1u << lane) - 1u));
    int base = 0;
    if (lane == leader) {
        base = atomicAdd(counter, __popc(active));
    }
    return __shfl_sync(active, base, leader) + rank;
}

extern "C" __global__ void __launch_bounds__(256) dd_route(
    const float* __restrict__ z, float4* __restrict__ weights,
    int* __restrict__ in_deg, uint8_t* __restrict__ recv_mask,
    int* __restrict__ work_out, int* __restrict__ work_out_len,
    int* __restrict__ tile_stamp,
    int nx, int ny, int tiles_x, int tile_shift, int edge_outlets
) {
    __shared__ float halo_z[20 * 20];
    __shared__ float out_slope_sum[18 * 18];
    __shared__ int s_has_source;

    const int bx0 = blockIdx.x * 16;
    const int by0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    if (tid == 0) s_has_source = 0;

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
        bool can_drain = isfinite(ch) && !(edge_outlets && dd_border(gx, gy, nx, ny));
        float sum_s = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float nh = halo_z[(hy + DD_DY[d]) * 20 + (hx + DD_DX[d])];
            if (can_drain && ch > nh) sum_s += dd_slope(ch, nh, d);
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
        const bool can_send = !(edge_outlets && dd_border(x, y, nx, ny));
        float w[8];
        int deg = 0;
        uint8_t rmask = 0;

        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float oh = halo_z[(ly + 2 + DD_DY[d]) * 20 + (lx + 2 + DD_DX[d])];
            w[d] = 0.0f;
            if (isfinite(oh)) {
                if (can_send && h > oh) rmask |= (uint8_t)(1u << d);
                bool d_can = !(edge_outlets && dd_border(x + DD_DX[d], y + DD_DY[d], nx, ny));
                if (d_can && oh > h) {
                    ++deg;
                    float sum_s = out_slope_sum[(ly + 1 + DD_DY[d]) * 18 + (lx + 1 + DD_DX[d])];
                    w[d] = dd_slope(oh, h, 7 - d) / sum_s;
                }
            }
        }
        weights[2 * idx] = make_float4(w[0], w[1], w[2], w[3]);
        weights[2 * idx + 1] = make_float4(w[4], w[5], w[6], w[7]);
        in_deg[idx] = deg;
        recv_mask[idx] = rmask;
        if (deg == 0) s_has_source = 1;
    }
    __syncthreads();

    if (tid == 0 && s_has_source) {
        int tile = (by0 >> tile_shift) * tiles_x + (bx0 >> tile_shift);
        if (atomicExch(tile_stamp + tile, 1) != 1) {
            work_out[atomicAdd(work_out_len, 1)] = tile;
        }
    }
}

constexpr int DD_SHIFT   = 5;
constexpr int DD_TILE    = 1 << DD_SHIFT; // 32
constexpr int DD_MASK    = DD_TILE - 1;
constexpr int DD_HALO    = DD_TILE + 2;   // 34
constexpr int DD_CELLS   = DD_TILE * DD_TILE; // 1024
constexpr int DD_THREADS = 256;

extern "C" __global__ void __launch_bounds__(DD_THREADS) domain_decomp_round(
    const int* __restrict__ work_in, const int* __restrict__ work_in_len_ptr,
    int* __restrict__ work_out, int* __restrict__ work_out_len,
    int* __restrict__ work_reset_len,
    int* __restrict__ tile_stamp,
    const int* __restrict__ round_in_ptr, int* __restrict__ round_out_ptr,
    const float4* __restrict__ weights, int* __restrict__ in_deg,
    const uint8_t* __restrict__ recv_mask, float* __restrict__ acc,
    int nx, int ny, int tiles_x, float rain
) {
    const int lane = threadIdx.x;
    const int round_id = *round_in_ptr;
    if (blockIdx.x == 0 && lane == 0) {
        *work_reset_len = 0;
        *round_out_ptr = round_id + 1;
    }
    const int work_len = *work_in_len_ptr;
    if (work_len == 0) return;

    __shared__ float s_acc[DD_HALO * DD_HALO];      //  4,624 B
    __shared__ int s_deg[DD_CELLS];                 //  4,096 B
    __shared__ signed char s_init_deg[DD_CELLS];    //  1,024 B
    __shared__ uint16_t s_q[DD_CELLS];              //  2,048 B
    __shared__ int s_head;
    __shared__ int s_tail;

    for (int wi = blockIdx.x; wi < work_len; wi += gridDim.x) {
        const int tile = work_in[wi];
        const int tx = tile % tiles_x;
        const int ty = tile / tiles_x;
        const int x0 = tx << DD_SHIFT;
        const int y0 = ty << DD_SHIFT;

        if (lane == 0) { s_head = 0; s_tail = 0; }
        __syncthreads();

        // Phase A1: Acquire-load subdomain in_deg into shared memory & seed ready queue
        for (int i = lane; i < DD_CELLS; i += DD_THREADS) {
            int lx = i & DD_MASK;
            int ly = i >> DD_SHIFT;
            int gx = x0 + lx;
            int gy = y0 + ly;
            if (gx < nx && gy < ny) {
                int d = dd_load_acquire_s32(in_deg + gy * nx + gx);
                s_init_deg[i] = (signed char)d;
                if (d == 0) {
                    s_deg[i] = -2; // sentinel: solved in THIS round
                    int pos = dd_warp_alloc(&s_tail);
                    s_q[pos] = (uint16_t)i;
                } else {
                    s_deg[i] = d;
                }
            } else {
                s_init_deg[i] = -1;
                s_deg[i] = -1;
            }
        }
        __syncthreads();
        if (s_tail == 0) continue;

        // Phase A2: Load (34x34) subdomain vector + 1-cell halo from L2 into s_acc
        for (int i = lane; i < DD_HALO * DD_HALO; i += DD_THREADS) {
            int hx = i % DD_HALO;
            int hy = i / DD_HALO;
            int gx = x0 + hx - 1;
            int gy = y0 + hy - 1;
            s_acc[i] = (gx >= 0 && gx < nx && gy >= 0 && gy < ny)
                     ? dd_load_cg_f32(acc + gy * nx + gx)
                     : 0.0f;
        }
        __syncthreads();

        // Phase B: Pure shared-memory intra-subdomain DAG wavefront solve
        while (s_head < s_tail) {
            int w_start = s_head;
            int w_end = s_tail;
            __syncthreads();
            if (lane == 0) s_head = w_end;
            __syncthreads();

            for (int k = w_start + lane; k < w_end; k += DD_THREADS) {
                int loc = (int)s_q[k];
                int lx = loc & DD_MASK;
                int ly = loc >> DD_SHIFT;
                int gx = x0 + lx;
                int gy = y0 + ly;
                int idx = gy * nx + gx;

                float4 w0 = __ldg(weights + 2 * idx);
                float4 w1 = __ldg(weights + 2 * idx + 1);
                float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                int h_center = (ly + 1) * DD_HALO + (lx + 1);
                float total = rain;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    if (w[d] > 0.0f) {
                        total += s_acc[h_center + DD_DY[d] * DD_HALO + DD_DX[d]] * w[d];
                    }
                }
                s_acc[h_center] = total;

                unsigned int rmask = (unsigned int)__ldg(recv_mask + idx);
                while (rmask) {
                    int d = __ffs(rmask) - 1;
                    rmask &= (rmask - 1u);
                    int nlx = lx + DD_DX[d];
                    int nly = ly + DD_DY[d];
                    if ((unsigned int)nlx < (unsigned int)DD_TILE &&
                        (unsigned int)nly < (unsigned int)DD_TILE) {
                        int nloc = (nly << DD_SHIFT) | nlx;
                        if (atomicSub(&s_deg[nloc], 1) == 1) {
                            s_deg[nloc] = -2;
                            int pos = atomicAdd(&s_tail, 1);
                            s_q[pos] = (uint16_t)nloc;
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Phase C1: Write newly solved cells to global memory
        const int total_solved = s_tail;
        for (int k = lane; k < total_solved; k += DD_THREADS) {
            int loc = (int)s_q[k];
            int lx = loc & DD_MASK;
            int ly = loc >> DD_SHIFT;
            int idx = (y0 + ly) * nx + (x0 + lx);
            acc[idx] = s_acc[(ly + 1) * DD_HALO + (lx + 1)];
            in_deg[idx] = -1;
        }
        __threadfence();
        __syncthreads();

        // Phase C2: Notify external receivers of newly solved border cells
        for (int k = lane; k < total_solved; k += DD_THREADS) {
            int loc = (int)s_q[k];
            int lx = loc & DD_MASK;
            int ly = loc >> DD_SHIFT;
            if (lx == 0 || lx == DD_MASK || ly == 0 || ly == DD_MASK) {
                int gx = x0 + lx;
                int gy = y0 + ly;
                int idx = gy * nx + gx;
                unsigned int rmask = (unsigned int)__ldg(recv_mask + idx);
                while (rmask) {
                    int d = __ffs(rmask) - 1;
                    rmask &= (rmask - 1u);
                    int nlx = lx + DD_DX[d];
                    int nly = ly + DD_DY[d];
                    if ((unsigned int)nlx >= (unsigned int)DD_TILE ||
                        (unsigned int)nly >= (unsigned int)DD_TILE) {
                        int nbr = idx + DD_DY[d] * nx + DD_DX[d];
                        if (dd_atomic_sub_acq_rel(in_deg + nbr, 1) == 1) {
                            int ntile = ((gy + DD_DY[d]) >> DD_SHIFT) * tiles_x +
                                        ((gx + DD_DX[d]) >> DD_SHIFT);
                            if (atomicExch(tile_stamp + ntile, round_id) != round_id) {
                                work_out[atomicAdd(work_out_len, 1)] = ntile;
                            }
                        }
                    }
                }
            }
        }

        // Phase C3: Commit intra-subdomain dependency deltas for still-unsolved cells
        for (int i = lane; i < DD_CELLS; i += DD_THREADS) {
            int init_d = (int)s_init_deg[i];
            int cur_d = s_deg[i];
            if (init_d > 0 && cur_d > 0 && cur_d < init_d) {
                int delta = init_d - cur_d;
                int idx = (y0 + (i >> DD_SHIFT)) * nx + (x0 + (i & DD_MASK));
                if (dd_atomic_sub_acq_rel(in_deg + idx, delta) == delta) {
                    if (atomicExch(tile_stamp + tile, round_id) != round_id) {
                        work_out[atomicAdd(work_out_len, 1)] = tile;
                    }
                }
            }
        }
        __syncthreads();
    }
}
