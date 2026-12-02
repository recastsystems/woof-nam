// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family advection.
// Derived from the forward kernels in namgpu/kernels/ (dyn_adv1_bndry_t.cu, dyn_adv1_bndry_uv.cu, dyn_adv1_coriolis.cu, dyn_adv1_horiz_t.cu, dyn_adv1_horiz_uv.cu, dyn_adv1_vert_t.cu, dyn_adv1_vert_uv.cu, dyn_adv2_bndry.cu, dyn_adv2_horiz.cu, dyn_adv2_q2_mid.cu, dyn_adv2_vert.cu, dyn_cdwdt_boundary_smooth.cu, dyn_cdwdt_diffusion.cu, dyn_cdwdt_extmode.cu, dyn_cdwdt_filter.cu, dyn_cdwdt_horiz_adv.cu, dyn_cdwdt_local_deriv.cu, dyn_cdwdt_vert_adv.cu, dyn_cdzdt_advect_z.cu, dyn_cdzdt_extmode.cu, dyn_cdzdt_nonhydro.cu, dyn_mono_fix.cu, dyn_mono_global_sum.cu, dyn_mono_q2_back.cu, dyn_vsound.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// deterministic FP64 reduction & stencil-gather utilities
// for the advection adjoint kernels (no atomicAdd, bitwise repeatable).
#pragma once
#include "nmmb_common.cuh"

// Slot index for 3x3 horizontal stencil: di, dj in {-1, 0, +1} -> slot in [0, 8]
#define SLOT3X3(di, dj) (((dj) + 1) * 3 + ((di) + 1))

// Deterministic 3D -> 1D [LM] reduction (accumulates into out[l0])
extern "C" __global__ void a2_reduce_3d_to_l(
    const int IM, const int JM, const int LM,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    const int l0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (l0 >= LM) return;
    double acc = 0.0;
    const size_t lo = (size_t)l0 * JM * IM;
    for (int j0 = 0; j0 < JM; ++j0) {
        const size_t jo = lo + (size_t)j0 * IM;
        for (int i0 = 0; i0 < IM; ++i0) {
            acc += buf[jo + i0];
        }
    }
    out[l0] += acc;
}

// Deterministic 3D -> 1D [JM] reduction (accumulates into out[j0])
extern "C" __global__ void a2_reduce_3d_to_j(
    const int IM, const int JM, const int LM,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    const int j0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (j0 >= JM) return;
    double acc = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const size_t base = ((size_t)l0 * JM + j0) * IM;
        for (int i0 = 0; i0 < IM; ++i0) {
            acc += buf[base + i0];
        }
    }
    out[j0] += acc;
}

// Deterministic 3D -> 2D [JM, IM] reduction (accumulates into out[j0, i0])
extern "C" __global__ void a2_reduce_3d_to_ij(
    const int IM, const int JM, const int LM,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= IM || j0 >= JM) return;
    double acc = 0.0;
    const size_t c2 = IDX2(i0, j0, IM);
    const size_t stride = (size_t)JM * IM;
    for (int l0 = 0; l0 < LM; ++l0) {
        acc += buf[(size_t)l0 * stride + c2];
    }
    out[c2] += acc;
}

// Deterministic 3D -> scalar reduction (accumulates into out[out_idx])
extern "C" __global__ void a2_reduce_3d_to_scalar(
    const int IM, const int JM, const int LM,
    const double* __restrict__ buf,
    double* __restrict__ out,
    const int out_idx)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    double acc = 0.0;
    const size_t n = (size_t)LM * JM * IM;
    for (size_t k = 0; k < n; ++k) {
        acc += buf[k];
    }
    out[out_idx] += acc;
}

// Deterministic 3x3 stencil gather for 3D field [LM, JM, IM]
// buf has shape [9, LM, JM, IM]; slot = (dj+1)*3 + (di+1) holds contribution from (src_i, src_j) to (src_i+di, src_j+dj).
extern "C" __global__ void a2_gather_3x3_3d(
    const int IM, const int JM, const int LM,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t plane = (size_t)LM * JM * IM;
    double acc = 0.0;
    for (int dj = -1; dj <= 1; ++dj) {
        const int sj = j0 - dj;
        if (sj < 0 || sj >= JM) continue;
        for (int di = -1; di <= 1; ++di) {
            const int si = i0 - di;
            if (si < 0 || si >= IM) continue;
            const int slot = SLOT3X3(di, dj);
            acc += buf[(size_t)slot * plane + IDX3(si, sj, l0, IM, JM)];
        }
    }
    out[IDX3(i0, j0, l0, IM, JM)] += acc;
}

// Deterministic 2-slot gather for 3D field [LM, JM, IM] with offsets (di0, dj0) and (di1, dj1)
extern "C" __global__ void a2_gather_2slot_3d(
    const int IM, const int JM, const int LM,
    const int di0, const int dj0, const int di1, const int dj1,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t plane = (size_t)LM * JM * IM;
    double acc = 0.0;
    {
        const int si = i0 - di0, sj = j0 - dj0;
        if (si >= 0 && si < IM && sj >= 0 && sj < JM) {
            acc += buf[IDX3(si, sj, l0, IM, JM)];
        }
    }
    {
        const int si = i0 - di1, sj = j0 - dj1;
        if (si >= 0 && si < IM && sj >= 0 && sj < JM) {
            acc += buf[plane + IDX3(si, sj, l0, IM, JM)];
        }
    }
    out[IDX3(i0, j0, l0, IM, JM)] += acc;
}

// Deterministic 2x2 minus-stencil gather (di in {-1, 0}, dj in {-1, 0}) for uniform weight buffer [LM, JM, IM]
// Each source (si, sj) contributes the SAME value buf[l0, sj, si] to (si-1, sj-1), (si, sj-1), (si-1, sj), (si, sj).
extern "C" __global__ void a2_gather_2x2m_uniform_3d(
    const int IM, const int JM, const int LM,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    double acc = 0.0;
    for (int dj = -1; dj <= 0; ++dj) {
        const int sj = j0 - dj;
        if (sj < 0 || sj >= JM) continue;
        for (int di = -1; di <= 0; ++di) {
            const int si = i0 - di;
            if (si < 0 || si >= IM) continue;
            acc += buf[IDX3(si, sj, l0, IM, JM)];
        }
    }
    out[IDX3(i0, j0, l0, IM, JM)] += acc;
}

// Deterministic 2x2 plus-stencil gather (di in {0, +1}, dj in {0, +1}) for uniform weight buffer [LM_buf, JM, IM]
extern "C" __global__ void a2_gather_2x2p_uniform_3d(
    const int IM, const int JM, const int LM_buf,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM_buf) return;
    double acc = 0.0;
    for (int dj = 0; dj <= 1; ++dj) {
        const int sj = j0 - dj;
        if (sj < 0 || sj >= JM) continue;
        for (int di = 0; di <= 1; ++di) {
            const int si = i0 - di;
            if (si < 0 || si >= IM) continue;
            acc += buf[IDX3(si, sj, l0, IM, JM)];
        }
    }
    out[IDX3(i0, j0, l0, IM, JM)] += acc;
}

// Deterministic 2x2 plus-stencil gather for 2D uniform weight buffer [JM, IM]
extern "C" __global__ void a2_gather_2x2p_uniform_2d(
    const int IM, const int JM,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= IM || j0 >= JM) return;
    double acc = 0.0;
    for (int dj = 0; dj <= 1; ++dj) {
        const int sj = j0 - dj;
        if (sj < 0 || sj >= JM) continue;
        for (int di = 0; di <= 1; ++di) {
            const int si = i0 - di;
            if (si < 0 || si >= IM) continue;
            acc += buf[IDX2(si, sj, IM)];
        }
    }
    out[IDX2(i0, j0, IM)] += acc;
}

// Deterministic 5-point stencil gather (center weight wb, 4 cardinal neighbors weight wa) for 2D [JM, IM]
extern "C" __global__ void a2_gather_5pt_2d(
    const int IM, const int JM,
    const double wa, const double wb,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= IM || j0 >= JM) return;
    double acc = buf[IDX2(i0, j0, IM)] * wb;
    if (j0 + 1 < JM) acc += buf[IDX2(i0, j0 + 1, IM)] * wa;
    if (i0 + 1 < IM) acc += buf[IDX2(i0 + 1, j0, IM)] * wa;
    if (i0 - 1 >= 0) acc += buf[IDX2(i0 - 1, j0, IM)] * wa;
    if (j0 - 1 >= 0) acc += buf[IDX2(i0, j0 - 1, IM)] * wa;
    out[IDX2(i0, j0, IM)] += acc;
}

// Deterministic 5-point stencil gather (center weight wb, 4 cardinal neighbors weight wa) for 3D [LM_buf, JM, IM]
extern "C" __global__ void a2_gather_5pt_3d(
    const int IM, const int JM, const int LM_buf,
    const double wa, const double wb,
    const double* __restrict__ buf,
    double* __restrict__ out)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM_buf) return;
    double acc = buf[IDX3(i0, j0, l0, IM, JM)] * wb;
    if (j0 + 1 < JM) acc += buf[IDX3(i0, j0 + 1, l0, IM, JM)] * wa;
    if (i0 + 1 < IM) acc += buf[IDX3(i0 + 1, j0, l0, IM, JM)] * wa;
    if (i0 - 1 >= 0) acc += buf[IDX3(i0 - 1, j0, l0, IM, JM)] * wa;
    if (j0 - 1 >= 0) acc += buf[IDX3(i0, j0 - 1, l0, IM, JM)] * wa;
    out[IDX3(i0, j0, l0, IM, JM)] += acc;
}
