// Regional advection: enumerate the N/S strips first, then the W/E strips
// of the middle rows. The original per-kernel predicates select the H or V points.
#pragma once

__device__ __forceinline__ bool adv_boundary_point(int im, int jm, int lnsad, int &i, int &j)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = lnsad + 2;
    if (blockDim.y != 1 || gridDim.y != 1 || width <= 0 || 2 * width >= min(im, jm)) {
        i = x;
        j = blockIdx.y * blockDim.y + threadIdx.y;
        return i < im && j < jm;
    }

    const int horizontal_cells = 2 * width * im;
    if (x < horizontal_cells) {
        i = x % im;
        j = x / im;
        if (j >= width) j += jm - 2 * width;
    } else {
        const int offset = x - horizontal_cells;
        i = offset % (2 * width);
        j = width + offset / (2 * width);
        if (j >= jm - width) return false;
        if (i >= width) i += im - 2 * width;
    }
    return true;
}
