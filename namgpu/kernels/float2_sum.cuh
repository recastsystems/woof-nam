// float2_sum.cuh -- long sums in binary32: a running sum held as two floats, x the rounded sum and y what the rounding
// lost (about 48 bits together). Used where a binary32 sum over the whole domain would drift: the tracer mass sums of
// MONO (dyn_mono_fix.cu, dyn_mono_global_sum.cu).
//
// NOTICE: original WOOF-NAM code. The error-free addition is Knuth's (The Art of Computer Programming, vol. 2, 4.2.2);
// the sum of two such pairs follows Joldes, Muller and Popescu (ACM TOMS 44, 2017, algorithm 6: at most 3 units of
// 2^-48, relative). Additions only, so the compiler's fused multiply-add changes nothing here.
#pragma once

__device__ __forceinline__ float2 f2_two_sum(const float a, const float b)
{
    const float s = a + b;
    const float bb = s - a;
    return make_float2(s, (a - (s - bb)) + (b - bb));
}

__device__ __forceinline__ float2 f2_quick(const float a, const float b)      // |a| >= |b|, or a = 0
{
    const float s = a + b;
    return make_float2(s, b - (s - a));
}

__device__ __forceinline__ float2 f2_add(const float2 a, const float2 b)
{
    const float2 s = f2_two_sum(a.x, b.x);
    const float2 t = f2_two_sum(a.y, b.y);
    const float2 v = f2_quick(s.x, s.y + t.x);
    return f2_quick(v.x, t.y + v.y);
}

__device__ __forceinline__ float2 f2_mul(const float a, const float b)        // a * b exactly
{
    const float p = a * b;
    return make_float2(p, fmaf(a, b, -p));
}

__device__ __forceinline__ float2 f2_shfl_down(const float2 a, const int off)
{
    return make_float2(__shfl_down_sync(0xffffffffu, a.x, off), __shfl_down_sync(0xffffffffu, a.y, off));
}

// n / d, rounded to one float after one correction step
__device__ __forceinline__ float f2_ratio(const float2 n, const float2 d)
{
    const float q = n.x / d.x;
    const float r = fmaf(-q, d.x, n.x) + (n.y - q * d.y);
    return q + r / d.x;
}
