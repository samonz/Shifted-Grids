// Benchmark baseline implementation for reproducible comparison only.
//
// GPU Kahn Wavefront MFD Baseline (Kahn 1962)
// Halo-cached D8 MFD routing + level-synchronous topological wavefront solve
// designed for CUDA Graph batching with on-device frontier length tracking.

using uint32_t = unsigned int;

__constant__ int K_DX[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
__constant__ int K_DY[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

__device__ __forceinline__ bool k_border(int x, int y, int nx, int ny) {
    return x == 0 || y == 0 || x == nx - 1 || y == ny - 1;
}
__device__ __forceinline__ float k_slope(float hi, float lo, int d) {
    float drop = hi - lo;
    return ((0xA5u >> d) & 1u) ? drop * 0.7071067811865475f : drop;
}

extern "C" __global__ void __launch_bounds__(256) kahn_route(
    const float* __restrict__ z, float4* __restrict__ weights,
    int* __restrict__ in_deg, unsigned char* __restrict__ recv_mask,
    int* __restrict__ frontier, int* __restrict__ f_count,
    int nx, int ny, int edge_outlets
) {
    __shared__ float halo_z[20 * 20];
    __shared__ float out_slope_sum[18 * 18];
    __shared__ int blk_cnt;
    __shared__ int blk_base;

    const int bx0 = blockIdx.x * 16;
    const int by0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    if (tid == 0) blk_cnt = 0;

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
        bool can_drain = isfinite(ch) && !(edge_outlets && k_border(gx, gy, nx, ny));
        float sum_s = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float nh = halo_z[(hy + K_DY[d]) * 20 + (hx + K_DX[d])];
            if (can_drain && ch > nh) sum_s += k_slope(ch, nh, d);
        }
        out_slope_sum[i] = sum_s;
    }
    __syncthreads();

    const int lx = tid & 15;
    const int ly = tid >> 4;
    const int x = bx0 + lx;
    const int y = by0 + ly;
    bool is_src = false;
    int local_slot = 0;
    int idx = 0;

    if (x < nx && y < ny) {
        idx = y * nx + x;
        float h = halo_z[(ly + 2) * 20 + (lx + 2)];
        bool can_send = !(edge_outlets && k_border(x, y, nx, ny));
        float w[8];
        int deg = 0;
        unsigned char rmask = 0;

        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float oh = halo_z[(ly + 2 + K_DY[d]) * 20 + (lx + 2 + K_DX[d])];
            w[d] = 0.0f;
            if (isfinite(oh)) {
                if (can_send && h > oh) rmask |= (unsigned char)(1u << d);
                bool d_can = !(edge_outlets && k_border(x + K_DX[d], y + K_DY[d], nx, ny));
                if (d_can && oh > h) {
                    ++deg;
                    float sum_s = out_slope_sum[(ly + 1 + K_DY[d]) * 18 + (lx + 1 + K_DX[d])];
                    w[d] = k_slope(oh, h, 7 - d) / sum_s;
                }
            }
        }
        weights[2 * idx] = make_float4(w[0], w[1], w[2], w[3]);
        weights[2 * idx + 1] = make_float4(w[4], w[5], w[6], w[7]);
        in_deg[idx] = deg;
        recv_mask[idx] = rmask;
        if (deg == 0) {
            is_src = true;
            local_slot = atomicAdd(&blk_cnt, 1);
        }
    }
    __syncthreads();
    if (tid == 0 && blk_cnt > 0) blk_base = atomicAdd(f_count, blk_cnt);
    __syncthreads();
    if (is_src) frontier[blk_base + local_slot] = idx;
}

extern "C" __global__ void __launch_bounds__(256) kahn_step(
    const int* __restrict__ cur_q, const int* __restrict__ cur_len_ptr,
    int* __restrict__ next_q, int* __restrict__ next_len,
    int* __restrict__ reset_len,
    const float4* __restrict__ weights, int* __restrict__ in_deg,
    const unsigned char* __restrict__ recv_mask, float* __restrict__ acc,
    int nx, float rain
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *reset_len = 0;
    }
    const int cur_len = *cur_len_ptr;
    if (cur_len == 0) return;

    __shared__ int s_buf[512];
    __shared__ int s_cnt;
    __shared__ int s_base;

    const int stride = gridDim.x * blockDim.x;
    for (int base = blockIdx.x * blockDim.x; base < cur_len; base += stride) {
        if (threadIdx.x == 0) s_cnt = 0;
        __syncthreads();

        int tid = base + threadIdx.x;
        if (tid < cur_len) {
            int idx = cur_q[tid];
            float4 w0 = __ldg(weights + 2 * idx);
            float4 w1 = __ldg(weights + 2 * idx + 1);
            float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float total = rain;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                if (w[d] > 0.0f) total += acc[idx + K_DY[d] * nx + K_DX[d]] * w[d];
            }
            acc[idx] = total;

            unsigned int rmask = (unsigned int)__ldg(recv_mask + idx);
            while (rmask) {
                int d = __ffs(rmask) - 1;
                rmask &= (rmask - 1u);
                int nbr = idx + K_DY[d] * nx + K_DX[d];
                if (atomicSub(in_deg + nbr, 1) == 1) {
                    int slot = atomicAdd(&s_cnt, 1);
                    if (slot < 512) s_buf[slot] = nbr;
                    else next_q[atomicAdd(next_len, 1)] = nbr;
                }
            }
        }
        __syncthreads();
        int flush = min(s_cnt, 512);
        if (threadIdx.x == 0 && flush > 0) s_base = atomicAdd(next_len, flush);
        __syncthreads();
        for (int i = threadIdx.x; i < flush; i += blockDim.x) {
            next_q[s_base + i] = s_buf[i];
        }
        __syncthreads();
    }
}
