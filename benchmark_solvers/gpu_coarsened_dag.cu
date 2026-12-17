// Benchmark baseline port for reproducible comparison only.
//
// Acyclicity-Preserving In-Funnel Coarsening + GrowLocal Scheduler (GPU Port)
// Adapted from: T. Böhnlein, P. A. Papp, R. S. Steiner, C. K. Matzoros,
// A.-J. N. Yzelman, "Efficient Parallel Scheduling for Sparse Triangular
// Solvers", arXiv:2503.05408 / IPDPS 2025.
//
// Stage 1 (`coarsen_in_funnels`):
//   Implements Definition 4.4 / Algorithm 4.1 (In-funnel coarsening): every
//   vertex v with out-degree 1 whose unique receiver m has out-degree != 1 is
//   contracted into m's in-funnel supernode U(m). Because only the mouth m has
//   outgoing edges leaving U(m), the coarsened graph is strictly acyclic and
//   every supernode executes once.
//
// Stage 2 (`growlocal_superstep`):
//   Implements GrowLocal BSP supersteps (Section 3): each thread block acts as
//   a processor that claims a batch of ready supernodes and grows locally by
//   immediately executing core-exclusive newly unlocked child supernodes up to
//   superstep budget `GL_MAX_WAVES` without hitting a global barrier.

using uint32_t = unsigned int;
using uint8_t = unsigned char;

__constant__ int GL_DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
__constant__ int GL_DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

__device__ __forceinline__ bool gl_border(int x, int y, int nx, int ny) {
    return x == 0 || y == 0 || x == nx - 1 || y == ny - 1;
}
__device__ __forceinline__ float gl_slope(float hi, float lo, int d) {
    float drop = hi - lo;
    return ((0xA5u >> d) & 1u) ? drop * 0.7071067811865475f : drop;
}

__device__ __forceinline__ float gl_load_cg_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ int gl_atomic_sub_acq_rel(int* ptr, int delta) {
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

__device__ __forceinline__ int gl_warp_alloc(int* counter) {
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

extern "C" __global__ void __launch_bounds__(256) gl_route(
    const float* __restrict__ z, float4* __restrict__ weights,
    int* __restrict__ in_deg, uint8_t* __restrict__ recv_mask,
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
        bool can_drain = isfinite(ch) && !(edge_outlets && gl_border(gx, gy, nx, ny));
        float sum_s = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float nh = halo_z[(hy + GL_DY[d]) * 20 + (hx + GL_DX[d])];
            if (can_drain && ch > nh) sum_s += gl_slope(ch, nh, d);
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
        const bool can_send = !(edge_outlets && gl_border(x, y, nx, ny));
        float w[8];
        int deg = 0;
        uint8_t rmask = 0;

        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float oh = halo_z[(ly + 2 + GL_DY[d]) * 20 + (lx + 2 + GL_DX[d])];
            w[d] = 0.0f;
            if (isfinite(oh)) {
                if (can_send && h > oh) rmask |= (uint8_t)(1u << d);
                bool d_can = !(edge_outlets && gl_border(x + GL_DX[d], y + GL_DY[d], nx, ny));
                if (d_can && oh > h) {
                    ++deg;
                    float sum_s = out_slope_sum[(ly + 1 + GL_DY[d]) * 18 + (lx + 1 + GL_DX[d])];
                    w[d] = gl_slope(oh, h, 7 - d) / sum_s;
                }
            }
        }
        weights[2 * idx] = make_float4(w[0], w[1], w[2], w[3]);
        weights[2 * idx + 1] = make_float4(w[4], w[5], w[6], w[7]);
        in_deg[idx] = deg;
        recv_mask[idx] = rmask;
    }
}

extern "C" __global__ void __launch_bounds__(256) coarsen_in_funnels(
    const int* __restrict__ in_deg,
    const uint8_t* __restrict__ recv_mask,
    int* __restrict__ super_in_deg,
    int* __restrict__ funnel_mouth,
    uint8_t* __restrict__ funnel_children,
    int* __restrict__ work_out,
    int* __restrict__ work_out_len,
    int nx, int ny
) {
    __shared__ uint8_t s_rmask[18 * 18];
    __shared__ int s_indeg[18 * 18];
    __shared__ int s_buf[256];
    __shared__ int s_cnt;
    __shared__ int s_base;

    const int bx0 = blockIdx.x * 16;
    const int by0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    if (tid == 0) s_cnt = 0;

    for (int i = tid; i < 324; i += 256) {
        int gx = bx0 + (i % 18) - 1;
        int gy = by0 + (i / 18) - 1;
        if (gx >= 0 && gx < nx && gy >= 0 && gy < ny) {
            int gidx = gy * nx + gx;
            s_rmask[i] = recv_mask[gidx];
            s_indeg[i] = in_deg[gidx];
        } else {
            s_rmask[i] = 0;
            s_indeg[i] = 0;
        }
    }
    __syncthreads();

    const int lx = tid & 15;
    const int ly = tid >> 4;
    const int x = bx0 + lx;
    const int y = by0 + ly;

    if (x < nx && y < ny) {
        const int idx = y * nx + x;
        const int h_center = (ly + 1) * 18 + (lx + 1);
        unsigned int rmask = (unsigned int)s_rmask[h_center];
        int out_deg = __popc(rmask);

        if (out_deg == 1) {
            int d = __ffs(rmask) - 1;
            unsigned int m_rm = (unsigned int)s_rmask[h_center + GL_DY[d] * 18 + GL_DX[d]];
            if (__popc(m_rm) != 1) {
                funnel_mouth[idx] = idx + GL_DY[d] * nx + GL_DX[d];
                funnel_children[idx] = 0;
                super_in_deg[idx] = -1; // non-mouth member of U(m)
            } else {
                funnel_mouth[idx] = idx;
                funnel_children[idx] = 0;
                int s_deg = s_indeg[h_center];
                super_in_deg[idx] = s_deg;
                if (s_deg == 0) {
                    s_buf[gl_warp_alloc(&s_cnt)] = idx;
                }
            }
        } else {
            funnel_mouth[idx] = idx;
            uint8_t children = 0;
            int s_deg = s_indeg[h_center];
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                int h_nbr = h_center + GL_DY[d] * 18 + GL_DX[d];
                unsigned int nrm = (unsigned int)s_rmask[h_nbr];
                if (__popc(nrm) == 1 && (nrm & (1u << (7 - d)))) {
                    children |= (uint8_t)(1u << d);
                    s_deg += s_indeg[h_nbr] - 1;
                }
            }
            funnel_children[idx] = children;
            super_in_deg[idx] = s_deg;
            if (s_deg == 0) {
                s_buf[gl_warp_alloc(&s_cnt)] = idx;
            }
        }
    }
    __syncthreads();

    int cnt = s_cnt;
    if (tid == 0 && cnt > 0) {
        s_base = atomicAdd(work_out_len, cnt);
    }
    __syncthreads();
    if (tid < cnt) {
        work_out[s_base + tid] = s_buf[tid];
    }
}

constexpr int GL_THREADS   = 256;
constexpr int GL_Q_CAP     = 512;
constexpr int GL_MAX_WAVES = 16; // GrowLocal per-superstep local growth budget (alpha)

extern "C" __global__ void __launch_bounds__(GL_THREADS) growlocal_superstep(
    const int* __restrict__ work_in, const int* __restrict__ work_in_len_ptr,
    int* __restrict__ work_out, int* __restrict__ work_out_len,
    int* __restrict__ work_reset_len,
    const float4* __restrict__ weights,
    int* __restrict__ super_in_deg,
    const int* __restrict__ funnel_mouth,
    const uint8_t* __restrict__ funnel_children,
    const uint8_t* __restrict__ recv_mask,
    float* __restrict__ acc,
    int nx, float rain
) {
    const int lane = threadIdx.x;
    if (blockIdx.x == 0 && lane == 0) {
        *work_reset_len = 0;
    }
    const int work_len = *work_in_len_ptr;
    if (work_len == 0) return;

    __shared__ int s_q[2][GL_Q_CAP];
    __shared__ int s_cnt[2];

    const int num_chunks = (work_len + GL_THREADS - 1) / GL_THREADS;
    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int base = chunk * GL_THREADS;
        int init_cnt = work_len - base;
        if (init_cnt > GL_THREADS) init_cnt = GL_THREADS;

        if (lane < init_cnt) {
            s_q[0][lane] = work_in[base + lane];
        }
        if (lane == 0) {
            s_cnt[0] = init_cnt;
            s_cnt[1] = 0;
        }
        __syncthreads();

        int cur = 0;
        for (int wave = 0; wave < GL_MAX_WAVES; ++wave) {
            int count = s_cnt[cur];
            if (count == 0) break;
            int nxt = cur ^ 1;
            if (lane == 0) s_cnt[nxt] = 0;
            __syncthreads();

            const bool can_grow_local = (wave + 1 < GL_MAX_WAVES);

            for (int k = lane; k < count; k += GL_THREADS) {
                int m = s_q[cur][k];

                // 1. Solve all contracted in-funnel children of mouth m first,
                //    caching their outputs in registers for mouth m's gather.
                unsigned int cmask_orig = (unsigned int)__ldg(funnel_children + m);
                float child_val[8];
                if (cmask_orig) {
                    unsigned int cmask = cmask_orig;
                    while (cmask) {
                        int cd = __ffs(cmask) - 1;
                        cmask &= (cmask - 1u);
                        int c = m + GL_DY[cd] * nx + GL_DX[cd];
                        float4 cw0 = __ldg(weights + 2 * c);
                        float4 cw1 = __ldg(weights + 2 * c + 1);
                        float cw[8] = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
                        float ctot = rain;
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            if (cw[d] > 0.0f) {
                                ctot += gl_load_cg_f32(acc + c + GL_DY[d] * nx + GL_DX[d]) * cw[d];
                            }
                        }
                        acc[c] = ctot;
                        child_val[cd] = ctot;
                    }
                }

                // 2. Solve the supernode mouth m (reading contracted children from registers)
                float4 w0 = __ldg(weights + 2 * m);
                float4 w1 = __ldg(weights + 2 * m + 1);
                float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                float total = rain;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    if (w[d] > 0.0f) {
                        float v = ((cmask_orig >> d) & 1u)
                                ? child_val[d]
                                : gl_load_cg_f32(acc + m + GL_DY[d] * nx + GL_DX[d]);
                        total += v * w[d];
                    }
                }
                acc[m] = total;

                // 3. Notify outgoing supernodes of mouth m (only m has cut edges)
                unsigned int rmask = (unsigned int)__ldg(recv_mask + m);
                while (rmask) {
                    int d = __ffs(rmask) - 1;
                    rmask &= (rmask - 1u);
                    int r = m + GL_DY[d] * nx + GL_DX[d];
                    int rm = __ldg(funnel_mouth + r);
                    if (gl_atomic_sub_acq_rel(super_in_deg + rm, 1) == 1) {
                        bool pushed_local = false;
                        if (can_grow_local) {
                            int pos = atomicAdd(&s_cnt[nxt], 1);
                            if (pos < GL_Q_CAP) {
                                s_q[nxt][pos] = rm;
                                pushed_local = true;
                            }
                        }
                        if (!pushed_local) {
                            work_out[atomicAdd(work_out_len, 1)] = rm;
                        }
                    }
                }
            }
            __syncthreads();
            if (lane == 0 && s_cnt[nxt] > GL_Q_CAP) s_cnt[nxt] = GL_Q_CAP;
            __syncthreads();
            cur = nxt;
        }
        __syncthreads();
    }
}
