// suite_column_bridge.cu -- the arithmetic between the two halves of a suite call (namgpu/physics/suite_column.py).
//
// Each kernel does in one launch what the module's array statements do in many, and gives the same words: every product
// and sum rounds on its own (__fmul_rn, __fadd_rn), whatever the module's options say about contraction, and a NaN stays
// one (tests/test_suite_bridge_gpu.py compares them, special values included).
#include "nmmb_common.cuh"

// x += dt * r for the three fields every suite forces.
extern "C" __global__ void suite_add3(
    float* __restrict__ a, const float* __restrict__ ra, float* __restrict__ b, const float* __restrict__ rb,
    float* __restrict__ c, const float* __restrict__ rc, const float dt, const long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] = __fadd_rn(a[i], __fmul_rn(dt, ra[i]));
    b[i] = __fadd_rn(b[i], __fmul_rn(dt, rb[i]));
    c[i] = __fadd_rn(c[i], __fmul_rn(dt, rc[i]));
}

// x = max(x + dt * r, 0) for every species; a species without a rate (null) is only kept from going below zero.
extern "C" __global__ void suite_species(
    const unsigned long long* __restrict__ X, const unsigned long long* __restrict__ R, const int ns, const float dt,
    const long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int s = 0; s < ns; ++s) {
        float* x = (float*)X[s];
        const float* r = (const float*)R[s];
        float v = x[i];
        if (r) v = __fadd_rn(v, __fmul_rn(dt, r[i]));
        x[i] = isnan(v) ? v : fmaxf(v, 0.0f);
    }
}

// CW, F_ICE, F_RAIN (top-down) from the five masses (bottom-up).
extern "C" __global__ void suite_condensate(
    const float* __restrict__ qc, const float* __restrict__ qr, const float* __restrict__ qi, const float* __restrict__ qs,
    const float* __restrict__ qg, float* __restrict__ cw, float* __restrict__ f_ice, float* __restrict__ f_rain,
    const int nz, const int nc, const int first, const int width)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);      // nz nc is below 2^31 for every tile a card holds
    if (i >= nz * width) return;
    const int k = i / width;
    const int col = first + (i - k * width);
    if (col >= nc) return;
    const int o = (nz - 1 - k) * nc + col;
    const float eps = 1.0e-12f;
    const float liq = __fadd_rn(qc[i], qr[i]);
    const float ice = __fadd_rn(__fadd_rn(qi[i], qs[i]), qg[i]);
    const float all = __fadd_rn(liq, ice);
    cw[o] = all;
    f_ice[o] = all > eps ? __fdiv_rn(ice, all) : 0.0f;
    f_rain[o] = liq > eps ? __fdiv_rn(qr[i], liq) : 0.0f;
}
