// trig32.cuh -- sinf, cosf and tanf without 64-bit instructions, for the kernels of the forecast loop.
//
// NOTICE: original WOOF-NAM code. The compiler's own carry a branch for arguments above 105,615 that
// reduces them in binary64. No angle here comes near that, so the branch never runs, but it is in the compiled kernel.
// These take the argument to within half a turn's half with a two-part pi, then call sinpif/cospif, which have no such
// branch. Against binary64 sine and cosine for arguments up to 1000 the error is under 2e-7 (tests/test_all32_gpu.py).
// Include it after nmmb_common.cuh inside #ifdef NAMGPU_ALL32: it renames the three functions for the rest of the file.
#pragma once

__device__ __forceinline__ float nam32_reduce(const float x, int* odd)      // x - q * pi, in units of pi
{
    const float q = rintf(x * 0.318309886f);
    float t = fmaf(-q, 3.14159274f, x);
    t = fmaf(-q, -8.74227766e-8f, t);
    *odd = (int)q & 1;
    return t * 0.318309886f;
}

__device__ __forceinline__ float nam32_sinf(const float x)
{
    int odd;
    const float s = sinpif(nam32_reduce(x, &odd));
    return odd ? -s : s;
}

__device__ __forceinline__ float nam32_cosf(const float x)
{
    int odd;
    const float c = cospif(nam32_reduce(x, &odd));
    return odd ? -c : c;
}

__device__ __forceinline__ float nam32_tanf(const float x)
{
    int odd;
    const float r = nam32_reduce(x, &odd);
    return sinpif(r) / cospif(r);
}

#define sinf nam32_sinf
#define cosf nam32_cosf
#define tanf nam32_tanf
