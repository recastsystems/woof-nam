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
