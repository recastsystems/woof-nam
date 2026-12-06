// SPDX-License-Identifier: Apache-2.0
// Move the outer and inner axes of a C-contiguous SW optics buffer.
// Each block handles a 32 x 32 tile at a single radiation level.
extern "C" __global__ void rrtm_sw_transpose(
    const unsigned int* __restrict__ input, unsigned int* __restrict__ output,
    int columns, int levels, int planes)
{
    __shared__ unsigned int tile[32][33];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int plane_base = blockIdx.x * 32;
    const int column_base = blockIdx.y * 32;
    const int level = blockIdx.z;

    #pragma unroll
    for (int row = y; row < 32; row += 8) {
        int col = column_base + row;
        int plane = plane_base + x;
        if (col < columns && plane < planes)
            tile[row][x] = input[((size_t)col * levels + level) * planes + plane];
    }
    __syncthreads();

    #pragma unroll
    for (int row = y; row < 32; row += 8) {
        int plane = plane_base + row;
        int col = column_base + x;
        if (plane < planes && col < columns)
            output[((size_t)plane * levels + level) * columns + col] = tile[x][row];
    }
}
#ifdef NAMGPU_FAST_KERNELS
extern "C" __global__ void rrtm_sw_layer_major_fused(
    const int nc, const int nlay, const int cstart, const int* __restrict__ sw_nday,
    const float* __restrict__ in_f0, const float* __restrict__ in_f1, const float* __restrict__ in_f2,
    const float* __restrict__ in_f3, const float* __restrict__ in_f4, const float* __restrict__ in_f5,
    const float* __restrict__ in_f6, const float* __restrict__ in_f7, const float* __restrict__ in_f8,
    const int* __restrict__ in_i0, const int* __restrict__ in_i1, const int* __restrict__ in_i2,
    const int* __restrict__ in_i3, const int* __restrict__ in_i4,
    const float* __restrict__ in_colamt, const int* __restrict__ in_laytrop,
    float* __restrict__ out_f0, float* __restrict__ out_f1, float* __restrict__ out_f2,
    float* __restrict__ out_f3, float* __restrict__ out_f4, float* __restrict__ out_f5,
    float* __restrict__ out_f6, float* __restrict__ out_f7, float* __restrict__ out_f8,
    int* __restrict__ out_i0, int* __restrict__ out_i1, int* __restrict__ out_i2,
    int* __restrict__ out_i3, int* __restrict__ out_i4,
    float* __restrict__ out_colamt, int* __restrict__ out_laytrop)
{
    const int nday = sw_nday[0];
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (t >= nc || k >= nlay) return;
    const bool live = (cstart + t) < nday;
    const size_t src = (size_t)t * (size_t)nlay + (size_t)k;
    const size_t dst = (size_t)k * (size_t)nc + (size_t)t;

    out_f0[dst] = in_f0[src]; out_f1[dst] = in_f1[src]; out_f2[dst] = in_f2[src];
    out_f3[dst] = in_f3[src]; out_f4[dst] = in_f4[src]; out_f5[dst] = in_f5[src];
    out_f6[dst] = in_f6[src]; out_f7[dst] = in_f7[src]; out_f8[dst] = in_f8[src];

    out_i0[dst] = live ? in_i0[src] : 1;
    out_i1[dst] = live ? in_i1[src] : 1;
    out_i2[dst] = live ? in_i2[src] : 1;
    out_i3[dst] = live ? in_i3[src] : 1;
    out_i4[dst] = live ? in_i4[src] : 1;

    const size_t ncnl = (size_t)nlay * (size_t)nc;
    const size_t csrc = src * 6;
    #pragma unroll
    for (int g = 0; g < 6; ++g) {
        out_colamt[(size_t)g * ncnl + dst] = in_colamt[csrc + g];
    }
    if (k == 0) {
        out_laytrop[t] = live ? in_laytrop[t] : nlay;
    }
}

// Coalesced shared-memory tiled transpose for ONLY the 4 run_chunk bands (16:0..5, 19:26..33, 20:34..43, 22:54..55).
// Uses 32x33 shared tile: blockIdx.x = 0 (26 planes fit in ONE 32-wide tile), blockIdx.y = col tile, blockIdx.z = k.
// even better, read contiguous p in [0..5], [26..43], [54..55] (26 planes -> 32 threads read 26 planes of 1 col).
__constant__ int SW_CHUNK_PLANES[26] = {
    0,1,2,3,4,5,
    26,27,28,29,30,31,32,33,
    34,35,36,37,38,39,40,41,42,43,
    54,55
};

extern "C" __global__ void rrtm_sw_scatter_chunk_bands(
    const float* __restrict__ ch_tg, const float* __restrict__ ch_tr,
    float* __restrict__ pm_tg, float* __restrict__ pm_tr,
    const int nc, const int nlay)
{
    __shared__ float tg_tile[32][33];
    __shared__ float tr_tile[32][33];
    const int k = blockIdx.z;
    const int t0 = blockIdx.y * 32;
    const int idx26 = threadIdx.x;
    if (k >= nlay) return;

    if (idx26 < 26) {
        const int p = SW_CHUNK_PLANES[idx26];
        for (int dy = threadIdx.y; dy < 32; dy += blockDim.y) {
            const int t = t0 + dy;
            if (t < nc) {
                const size_t src = ((size_t)t * (size_t)nlay + (size_t)k) * 112 + (size_t)p;
                tg_tile[dy][idx26] = ch_tg[src];
                tr_tile[dy][idx26] = ch_tr[src];
            }
        }
    }
    __syncthreads();

    const int t = t0 + threadIdx.x;
    if (t < nc) {
        for (int dp = threadIdx.y; dp < 26; dp += blockDim.y) {
            const int p = SW_CHUNK_PLANES[dp];
            const size_t dst = ((size_t)p * (size_t)nlay + (size_t)k) * (size_t)nc + (size_t)t;
            pm_tg[dst] = tg_tile[threadIdx.x][dp];
            pm_tr[dst] = tr_tile[threadIdx.x][dp];
        }
    }
}

// Coalesced 32x16 shared-memory tiled transpose for 4 flux arrays: [14, nlp1, nc] -> [nc, nlp1, 14].
// Grid: (1, (nc+31)//32, nlp1), Block: (32, 8, 1)
extern "C" __global__ void rrtm_sw_untranspose_flux4(
    const float* __restrict__ i0, const float* __restrict__ i1,
    const float* __restrict__ i2, const float* __restrict__ i3,
    float* __restrict__ o0, float* __restrict__ o1,
    float* __restrict__ o2, float* __restrict__ o3,
    const int nc, const int nlp1, const int nplanes)
{
    __shared__ float s0[14][33];
    __shared__ float s1[14][33];
    __shared__ float s2[14][33];
    __shared__ float s3[14][33];
    const int k = blockIdx.z;
    const int t0 = blockIdx.y * 32;
    if (k >= nlp1) return;

    // Coalesced reads along t (threadIdx.x = 0..31)
    const int t_in = t0 + threadIdx.x;
    if (t_in < nc) {
        for (int p = threadIdx.y; p < nplanes; p += blockDim.y) {
            const size_t src = ((size_t)p * (size_t)nlp1 + (size_t)k) * (size_t)nc + (size_t)t_in;
            s0[p][threadIdx.x] = i0[src];
            s1[p][threadIdx.x] = i1[src];
            s2[p][threadIdx.x] = i2[src];
            s3[p][threadIdx.x] = i3[src];
        }
    }
    __syncthreads();

    // Coalesced writes along p (threadIdx.x = 0..13)
    const int p_out = threadIdx.x;
    if (p_out < nplanes) {
        for (int dy = threadIdx.y; dy < 32; dy += blockDim.y) {
            const int t_out = t0 + dy;
            if (t_out < nc) {
                const size_t dst = ((size_t)t_out * (size_t)nlp1 + (size_t)k) * (size_t)nplanes + (size_t)p_out;
                o0[dst] = s0[p_out][dy];
                o1[dst] = s1[p_out][dy];
                o2[dst] = s2[p_out][dy];
                o3[dst] = s3[p_out][dy];
            }
        }
    }
}
#endif  // NAMGPU_FAST_KERNELS
