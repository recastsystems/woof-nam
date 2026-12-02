// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family dynamics.
// Derived from the forward kernels in namgpu/kernels/ (bnd_bocoh_blend.cu, bnd_read_bc.cu, bnd_bocoh_update.cu, bnd_bocov_blend.cu, bnd_bocov_update.cu, drv_h_to_v_tend.cu, drv_rdtemp.cu, drv_timing_receipt.cu, drv_tqadjust.cu, drv_update_water.cu, dyn_ddamp_extmode.cu, dyn_dht.cu, dyn_hdiff_apply.cu, dyn_hdiff_coef.cu, dyn_pdtsdt.cu, dyn_pgforce_divcor.cu, dyn_pgforce_geopot.cu, dyn_pgforce_pgf.cu, dyn_pgforce_uvupdate.cu, dyn_updates.cu, dyn_updatet.cu, dyn_updateuv.cu, dyn_vtoa.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics and boundary code), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// FP64-accumulating reverse-mode CUDA adjoint kernels for:
//   - bocoh_strip_2d, bocoh_strip_3d
//   - bnd_bocoh_blend_strip, bnd_bocoh_blend_corners, bnd_bocoh_blend_pint_edges
//   - bocov_sn_3d, bocov_we_3d, bocov_blend_side
// no atomicAdd -> bitwise repeatable.

#include "nmmb_common.cuh"

// =============================================================================
// 4 & 5. bocoh_strip_2d & bocoh_strip_3d adjoints
// =============================================================================
extern "C" __global__ void bocoh_strip_2d_adj(
    const int nvar, const int ni, const int nj,
    const unsigned long long* __restrict__ adj_tbl, const float dt)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int nv = blockIdx.z;
    if (nv >= nvar || i0 >= ni || j0 >= nj) return;
    double* ap = (double*)(size_t)adj_tbl[nv];
    if (!ap) return;
    const size_t plane = (size_t)nj * (size_t)ni;
    const size_t c = (size_t)j0 * (size_t)ni + (size_t)i0;
    ap[plane + c] += ap[c] * (double)dt;
}

extern "C" __global__ void bocoh_strip_3d_adj(
    const int nvar, const int ni, const int nj, const int lm,
    const unsigned long long* __restrict__ adj_tbl, const float dt)
{
    POINT_IJL
    if (i0 >= ni || j0 >= nj || l0 >= lm) return;
    const size_t plane = (size_t)nj * (size_t)ni;
    const size_t s = (size_t)lm * plane;
    const size_t c = (size_t)l0 * plane + (size_t)j0 * (size_t)ni + (size_t)i0;
    for (int nv = 0; nv < nvar; ++nv) {
        double* ap = (double*)(size_t)adj_tbl[nv];
        if (!ap) continue;
        ap[s + c] += ap[c] * (double)dt;
    }
}

// =============================================================================
// 6. bnd_bocoh_blend_strip adjoint (handles all 4 sides & shapes generically)
// =============================================================================
__device__ __forceinline__ float ad_bocoh_wh(int k, int lnsh) {
    return 1.0f - (0.9f / (float)(lnsh - 1)) * (float)(k - 1);
}

__device__ __forceinline__ bool bocoh_strip_map(
    int side, int im, int jm, int lnsh, int JOFF, int JMG,
    int b, int a, int* i0_o, int* j0_o, int* k_o,
    size_t* bi2_o, size_t* bi3_base_o, size_t* lstride_o)
{
    const bool sn = (side == 0 || side == 1);
    const int nb = sn ? im : jm;
    if (b >= nb || a >= lnsh) return false;
    const int jb = a + 1;
    const int bb = b + 1;
    int i1 = 0, j1 = 0, k = 0;
    bool ok = false;
    if (side == 0) {
        j1 = jb; i1 = bb; k = jb;
        ok = (i1 >= jb) && (i1 <= im + 1 - jb);
    } else if (side == 1) {
        j1 = jb + jm - lnsh; i1 = bb; k = lnsh + 1 - jb;
        ok = (i1 >= 1 - jb + lnsh) && (i1 <= im + jb - lnsh);
    } else if (side == 2) {
        i1 = jb; j1 = bb; k = jb;
        ok = (j1 + JOFF >= 1 + jb) && (j1 + JOFF <= JMG - jb);
    } else {
        i1 = im - lnsh + jb; j1 = bb; k = lnsh + 1 - jb;
        ok = (j1 + JOFF >= 2 + lnsh - jb) && (j1 + JOFF <= JMG - lnsh - 1 + jb);
    }
    if (!ok) return false;
    const int i0 = i1 - 1, j0 = j1 - 1;
    *i0_o = i0; *j0_o = j0; *k_o = k;
    if (sn) {
        const size_t jb0 = (size_t)(jb - 1);
        *bi2_o = jb0 * im + i0;
        *bi3_base_o = jb0 * im + i0;
        *lstride_o = (size_t)lnsh * im;
    } else {
        const size_t ib0 = (size_t)(jb - 1);
        *bi2_o = (size_t)j0 * lnsh + ib0;
        *bi3_base_o = (size_t)j0 * lnsh + ib0;
        *lstride_o = (size_t)jm * lnsh;
    }
    return true;
}

// Pass 1: column-wise adjoint (unique (i0,j0) and (bi2,bi3) per active (b,a));
// writes buf_g_inner[l0, a, b] and buf_pdc[a, b] for deterministic 1D reduction into dsg2/pdsg1.
extern "C" __global__ void bnd_bocoh_blend_strip_adj_p1(
    const int side, const int im, const int jm, const int lm, const int lnsh,
    const float* __restrict__ dsg2,
    const float* __restrict__ bc_pd,
    const float* __restrict__ pd_old,
    const double* __restrict__ g_pd_in,
    const double* __restrict__ g_t_in,
    const double* __restrict__ g_q_in,
    const double* __restrict__ g_cw_in,
    const double* __restrict__ g_pint_in,
    double* __restrict__ adj_bc_pd,
    double* __restrict__ adj_bc_t,
    double* __restrict__ adj_bc_q,
    double* __restrict__ adj_bc_cw,
    double* __restrict__ adj_pd,
    double* __restrict__ adj_t,
    double* __restrict__ adj_q,
    double* __restrict__ adj_cw,
    double* __restrict__ adj_pint,
    double* __restrict__ buf_g_inner, // [LM, lnsh, nb]
    double* __restrict__ buf_pdc,     // [lnsh, nb]
    const int JOFF, const int JMG)
{
    const bool sn = (side == 0 || side == 1);
    const int nb = sn ? im : jm;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y * blockDim.y + threadIdx.y;
    if (b >= nb || a >= lnsh) return;

    const size_t ab = (size_t)a * nb + b;
    const size_t ab_plane = (size_t)lnsh * nb;

    int i0, j0, k;
    size_t bi2, bi3_base, lstride;
    if (!bocoh_strip_map(side, im, jm, lnsh, JOFF, JMG, b, a, &i0, &j0, &k, &bi2, &bi3_base, &lstride)) {
        buf_pdc[ab] = 0.0;
        for (int l0 = 0; l0 < lm; ++l0) buf_g_inner[(size_t)l0 * ab_plane + ab] = 0.0;
        return;
    }

    const float w_f = ad_bocoh_wh(k, lnsh);
    const float wc_f = 1.0f - w_f;
    const double w = (double)w_f;
    const double wc = (double)wc_f;
    const size_t cell = IDX2(i0, j0, im);

    const double pdc = (double)bc_pd[bi2] * w + (double)pd_old[cell] * wc;
    buf_pdc[ab] = pdc;

    // Reverse PINT loop: l = lm down to 1
    double carry = 0.0;
    double g_pdc = 0.0;
    for (int l = lm; l >= 1; --l) {
        const size_t c_p = IDX3(i0, j0, l, im, jm);
        const double gp = g_pint_in[c_p] + carry;
        adj_pint[c_p] = gp * wc;
        const double g_in = gp * w;
        carry = g_in;
        g_pdc += g_in * (double)dsg2[l - 1];
        buf_g_inner[(size_t)(l - 1) * ab_plane + ab] = g_in;
    }
    adj_pint[IDX3(i0, j0, 0, im, jm)] = 0.0;

    // Reverse 3D blends T, Q, CW
    for (int l0 = 0; l0 < lm; ++l0) {
        const size_t c3 = IDX3(i0, j0, l0, im, jm);
        const size_t bi = bi3_base + (size_t)l0 * lstride;
        const double gt = g_t_in[c3];
        const double gq = g_q_in[c3];
        const double gc = g_cw_in[c3];
        adj_bc_t[bi]  += gt * w;
        adj_bc_q[bi]  += gq * w;
        adj_bc_cw[bi] += gc * w;
        adj_t[c3]  = gt * wc;
        adj_q[c3]  = gq * wc;
        adj_cw[c3] = gc * wc;
    }

    // Reverse 2D PD blend
    const double g_pd_tot = g_pd_in[cell] + g_pdc;
    adj_bc_pd[bi2] += g_pd_tot * w;
    adj_pd[cell]    = g_pd_tot * wc;
}

// Pass 2: deterministic reduction into adj_dsg2[l0] and adj_pdsg1[l0]
extern "C" __global__ void bnd_bocoh_blend_strip_adj_1d(
    const int lm, const int lnsh, const int nb,
    const double* __restrict__ buf_g_inner,
    const double* __restrict__ buf_pdc,
    double* __restrict__ adj_dsg2,
    double* __restrict__ adj_pdsg1)
{
    const int l0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (l0 >= lm) return;
    const size_t ab_plane = (size_t)lnsh * nb;
    const size_t base = (size_t)l0 * ab_plane;
    double s_dsg2 = 0.0, s_pdsg1 = 0.0;
    for (int a = 0; a < lnsh; ++a) {
        for (int b = 0; b < nb; ++b) {
            const size_t ab = (size_t)a * nb + b;
            const double gi = buf_g_inner[base + ab];
            s_dsg2  += gi * buf_pdc[ab];
            s_pdsg1 += gi;
        }
    }
    adj_dsg2[l0]  += s_dsg2;
    adj_pdsg1[l0] += s_pdsg1;
}

// =============================================================================
// 7. bnd_bocoh_blend_corners adjoint
// =============================================================================
// 1 thread per (level l0 in [0..lm]) where l0==lm handles 2D pd, l0<lm handles 3D t,q,cw.
// Loops sequentially over corners 0..3 -> 0 races, bitwise deterministic.
extern "C" __global__ void bnd_bocoh_blend_corners_adj(
    const int im, const int jm, const int lm,
    double* __restrict__ adj_pd,
    double* __restrict__ adj_t,
    double* __restrict__ adj_q,
    double* __restrict__ adj_cw,
    const int SN_MASK)
{
    const int l0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (l0 > lm) return;

    if (l0 == lm) {
        double gc[4] = {0.0, 0.0, 0.0, 0.0};
        for (int c = 0; c < 4; ++c) {
            if (!(SN_MASK & ((c & 2) ? 2 : 1))) continue;
            const int x0 = ((c & 1) ? (im - 1) : 2) - 1;
            const int y0 = ((c & 2) ? (jm - 1) : 2) - 1;
            gc[c] = adj_pd[IDX2(x0, y0, im)];
            adj_pd[IDX2(x0, y0, im)] = 0.0;
        }
        for (int c = 0; c < 4; ++c) {
            if (!(SN_MASK & ((c & 2) ? 2 : 1))) continue;
            const int x0 = ((c & 1) ? (im - 1) : 2) - 1;
            const int y0 = ((c & 2) ? (jm - 1) : 2) - 1;
            const double w = 0.25 * gc[c];
            adj_pd[IDX2(x0, y0 - 1, im)] += w;
            adj_pd[IDX2(x0 - 1, y0, im)] += w;
            adj_pd[IDX2(x0 + 1, y0, im)] += w;
            adj_pd[IDX2(x0, y0 + 1, im)] += w;
        }
        return;
    }

    double* fields[3] = { adj_t, adj_q, adj_cw };
    for (int f = 0; f < 3; ++f) {
        double* a = fields[f];
        double gc[4] = {0.0, 0.0, 0.0, 0.0};
        for (int c = 0; c < 4; ++c) {
            if (!(SN_MASK & ((c & 2) ? 2 : 1))) continue;
            const int x0 = ((c & 1) ? (im - 1) : 2) - 1;
            const int y0 = ((c & 2) ? (jm - 1) : 2) - 1;
            gc[c] = a[IDX3(x0, y0, l0, im, jm)];
            a[IDX3(x0, y0, l0, im, jm)] = 0.0;
        }
        for (int c = 0; c < 4; ++c) {
            if (!(SN_MASK & ((c & 2) ? 2 : 1))) continue;
            const int x0 = ((c & 1) ? (im - 1) : 2) - 1;
            const int y0 = ((c & 2) ? (jm - 1) : 2) - 1;
            const double w = 0.25 * gc[c];
            a[IDX3(x0, y0 - 1, l0, im, jm)] += w;
            a[IDX3(x0 - 1, y0, l0, im, jm)] += w;
            a[IDX3(x0 + 1, y0, l0, im, jm)] += w;
            a[IDX3(x0, y0 + 1, l0, im, jm)] += w;
        }
    }
}

// =============================================================================
// 8. bnd_bocoh_blend_pint_edges adjoint
// =============================================================================
extern "C" __global__ void bnd_bocoh_blend_pint_edges_adj_p1(
    const int im, const int jm, const int lm,
    const float* __restrict__ dsg2,
    const double* __restrict__ g_pint_in,
    double* __restrict__ adj_pd,
    double* __restrict__ adj_pint,
    double* __restrict__ buf_gp, // [LM, JM, IM]
    const int JOFF, const int JMG)
{
    COLUMN_IJ(im, jm)
    const int jg = j0 + JOFF;
    const bool active = (jg < 2 || jg >= JMG - 2 || i0 < 2 || i0 >= im - 2);
    if (!active) {
        for (int l0 = 0; l0 < lm; ++l0) buf_gp[IDX3(i0, j0, l0, im, jm)] = 0.0;
        return;
    }

    double carry = 0.0;
    double g_pd = 0.0;
    for (int l = lm; l >= 1; --l) {
        const size_t c = IDX3(i0, j0, l, im, jm);
        const double gp = g_pint_in[c] + carry;
        adj_pint[c] = 0.0;
        carry = gp;
        g_pd += gp * (double)dsg2[l - 1];
        buf_gp[IDX3(i0, j0, l - 1, im, jm)] = gp;
    }
    adj_pint[IDX3(i0, j0, 0, im, jm)] = 0.0;
    adj_pd[IDX2(i0, j0, im)] += g_pd;
}

extern "C" __global__ void bnd_bocoh_blend_pint_edges_adj_1d(
    const int im, const int jm, const int lm,
    const float* __restrict__ pd,
    const double* __restrict__ buf_gp,
    double* __restrict__ adj_dsg2,
    double* __restrict__ adj_pdsg1)
{
    const int l0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (l0 >= lm) return;
    double s_dsg2 = 0.0, s_pdsg1 = 0.0;
    for (int j0 = 0; j0 < jm; ++j0) {
        for (int i0 = 0; i0 < im; ++i0) {
            const double gp = buf_gp[IDX3(i0, j0, l0, im, jm)];
            s_dsg2  += gp * (double)pd[IDX2(i0, j0, im)];
            s_pdsg1 += gp;
        }
    }
    adj_dsg2[l0]  += s_dsg2;
    adj_pdsg1[l0] += s_pdsg1;
}

// =============================================================================
// 14 & 15. bocov_sn_3d & bocov_we_3d adjoints
// =============================================================================
extern "C" __global__ void bocov_sn_3d_adj(
    const int nvars, const int lm, const int nb, const int ext, const int n_along,
    const float dt, const unsigned long long* __restrict__ adj_ptrs)
{
    const int ib0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int jb0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int vz  = blockIdx.z;
    const int v   = vz / lm;
    const int l0  = vz - v * lm;
    if (v >= nvars || jb0 >= nb || ib0 >= n_along) return;
    double* a = (double*)(size_t)adj_ptrs[v];
    if (!a) return;
    const size_t i1 = (((size_t)0 * lm + l0) * nb + jb0) * ext + ib0;
    const size_t i2 = (((size_t)1 * lm + l0) * nb + jb0) * ext + ib0;
    a[i2] += a[i1] * (double)dt;
}

extern "C" __global__ void bocov_we_3d_adj(
    const int nvars, const int lm, const int nb, const int ext, const int n_along,
    const float dt, const unsigned long long* __restrict__ adj_ptrs)
{
    const int jb0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ib0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int vz  = blockIdx.z;
    const int v   = vz / lm;
    const int l0  = vz - v * lm;
    if (v >= nvars || ib0 >= nb || jb0 >= n_along) return;
    double* a = (double*)(size_t)adj_ptrs[v];
    if (!a) return;
    const size_t i1 = (((size_t)0 * lm + l0) * ext + jb0) * nb + ib0;
    const size_t i2 = (((size_t)1 * lm + l0) * ext + jb0) * nb + ib0;
    a[i2] += a[i1] * (double)dt;
}

// =============================================================================
// 16. bocov_blend_side adjoint (all 4 sides, any shape)
// =============================================================================
extern "C" __global__ void bocov_blend_side_adj_main(
    const float* __restrict__ wv,
    const double* __restrict__ g_full_in,
    double* __restrict__ adj_full,
    double* __restrict__ adj_bdy,
    int side, int im, int jm, int nl, int lnsv,
    int JOFF, int JMG)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = blockIdx.y * blockDim.y + threadIdx.y;
    const int l = blockIdx.z;
    if (l >= nl) return;

    if (side == 0) {
        if (p >= im || q >= lnsv) return;
        const int jb = q + 1, i = p + 1;
        const int ivs = max(1, jb), ive = min(im, im - jb);
        if (i < ivs || i > ive) return;
        const double w = (double)wv[jb - 1];
        const double wc = (double)(1.0f - wv[jb - 1]);
        const size_t bi = ((size_t)l * lnsv + (jb - 1)) * im + (i - 1);
        const size_t fi = IDX3(i - 1, jb - 1, l, im, jm);
        const double g = g_full_in[fi];
        adj_bdy[bi] += g * w;
        adj_full[fi] = g * wc;
        return;
    }
    if (side == 1) {
        if (p >= im || q >= lnsv) return;
        const int jb = q + 1, j0 = jm - lnsv + q - 1, i = p + 1;
        const int ivs = max(1, lnsv - jb + 1), ive = min(im, im + jb - lnsv - 1);
        if (i < ivs || i > ive) return;
        const double w = (double)wv[lnsv - jb];
        const double wc = (double)(1.0f - wv[lnsv - jb]);
        const size_t bi = ((size_t)l * lnsv + (jb - 1)) * im + (i - 1);
        const size_t fi = IDX3(i - 1, j0, l, im, jm);
        const double g = g_full_in[fi];
        adj_bdy[bi] += g * w;
        adj_full[fi] = g * wc;
        return;
    }
    if (side == 2) {
        if (p >= lnsv || q >= jm) return;
        const int ib = p + 1, j = q + 1;
        const int jvs = max(1, 1 + ib), jve = min(JMG, JMG - 1 - ib);
        if (j + JOFF < jvs || j + JOFF > jve) return;
        const double w = (double)wv[ib - 1];
        const double wc = (double)(1.0f - wv[ib - 1]);
        const size_t bi = ((size_t)l * jm + (j - 1)) * lnsv + (ib - 1);
        const size_t fi = IDX3(ib - 1, j - 1, l, im, jm);
        const double g = g_full_in[fi];
        adj_bdy[bi] += g * w;
        adj_full[fi] = g * wc;
        return;
    }
    // side == 3: East
    if (p >= lnsv || q >= jm) return;
    const int ib = p + 1, i0 = ib + im - lnsv - 2, j = q + 1;
    const int jvs = max(1, lnsv - ib + 2), jve = min(JMG, JMG - lnsv + ib - 2);
    if (j + JOFF < jvs || j + JOFF > jve) return;
    const double w = (double)wv[lnsv - ib];
    const double wc = (double)(1.0f - wv[lnsv - ib]);
    const size_t bi = ((size_t)l * jm + (j - 1)) * lnsv + (ib - 1);
    const size_t fi = IDX3(i0, j - 1, l, im, jm);
    const double g = g_full_in[fi];
    adj_bdy[bi] += g * w;
    adj_full[fi] = g * wc;
}

// Deterministic reduction into adj_wv[0..lnsv-1] (1 thread per k in [0, lnsv))
extern "C" __global__ void bocov_blend_side_adj_wv(
    const float* __restrict__ full_old,
    const float* __restrict__ bdy,
    const double* __restrict__ g_full_in,
    double* __restrict__ adj_wv,
    int side, int im, int jm, int nl, int lnsv,
    int JOFF, int JMG)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= lnsv) return;
    double s = 0.0;
    if (side == 0) {
        const int jb = k + 1;
        const int ivs = max(1, jb), ive = min(im, im - jb);
        for (int l = 0; l < nl; ++l) {
            for (int i = ivs; i <= ive; ++i) {
                const size_t bi = ((size_t)l * lnsv + (jb - 1)) * im + (i - 1);
                const size_t fi = IDX3(i - 1, jb - 1, l, im, jm);
                s += g_full_in[fi] * ((double)bdy[bi] - (double)full_old[fi]);
            }
        }
    } else if (side == 1) {
        const int jb = lnsv - k; // lnsv - jb == k
        const int q = jb - 1;
        const int j0 = jm - lnsv + q - 1;
        const int ivs = max(1, lnsv - jb + 1), ive = min(im, im + jb - lnsv - 1);
        for (int l = 0; l < nl; ++l) {
            for (int i = ivs; i <= ive; ++i) {
                const size_t bi = ((size_t)l * lnsv + (jb - 1)) * im + (i - 1);
                const size_t fi = IDX3(i - 1, j0, l, im, jm);
                s += g_full_in[fi] * ((double)bdy[bi] - (double)full_old[fi]);
            }
        }
    } else if (side == 2) {
        const int ib = k + 1;
        const int jvs = max(1, 1 + ib), jve = min(JMG, JMG - 1 - ib);
        for (int l = 0; l < nl; ++l) {
            for (int j = 1; j <= jm; ++j) {
                if (j + JOFF < jvs || j + JOFF > jve) continue;
                const size_t bi = ((size_t)l * jm + (j - 1)) * lnsv + (ib - 1);
                const size_t fi = IDX3(ib - 1, j - 1, l, im, jm);
                s += g_full_in[fi] * ((double)bdy[bi] - (double)full_old[fi]);
            }
        }
    } else {
        const int ib = lnsv - k; // lnsv - ib == k
        const int i0 = ib + im - lnsv - 2;
        const int jvs = max(1, lnsv - ib + 2), jve = min(JMG, JMG - lnsv + ib - 2);
        for (int l = 0; l < nl; ++l) {
            for (int j = 1; j <= jm; ++j) {
                if (j + JOFF < jvs || j + JOFF > jve) continue;
                const size_t bi = ((size_t)l * jm + (j - 1)) * lnsv + (ib - 1);
                const size_t fi = IDX3(i0, j - 1, l, im, jm);
                s += g_full_in[fi] * ((double)bdy[bi] - (double)full_old[fi]);
            }
        }
    }
    adj_wv[k] += s;
}


// =============================================================================
// bnd_read_bc_scatter adjoint
// Forward: overwrites destination boundary strips dst_{s,n,w,e}[ent] from rec.
// Reverse: zeroes every overwritten strip adjoint element; if d_rec != nullptr,
// accumulates into d_rec (exact transpose of the forward scatter copy).
// =============================================================================
extern "C" __global__ void bnd_read_bc_scatter_adj(
    double* __restrict__ d_rec,
    const unsigned long long* __restrict__ d_dst_s,
    const unsigned long long* __restrict__ d_dst_n,
    const unsigned long long* __restrict__ d_dst_w,
    const unsigned long long* __restrict__ d_dst_e,
    int im, int jm, int lnsh, int nl, int nt, long long payload,
    int JOFF, int JMG)
{
    const int ent  = blockIdx.z;
    const int side = blockIdx.y;
    const long long k  = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long S  = (long long)im * lnsh * nl * nt;
    const long long W  = (long long)lnsh * jm * nl * nt;
    const long long WG = (long long)lnsh * JMG * nl * nt;
    double* dr = d_rec ? (d_rec + (size_t)ent * (size_t)payload) : nullptr;

    if (side < 2) {
        if (k >= S) return;
        const int n1  = (int)(k % im);
        const int n2  = (int)((k / im) % lnsh);
        const int lev = (int)((k / ((long long)im * lnsh)) % nl);
        const int t   = (int)(k / ((long long)im * lnsh * nl));
        const unsigned long long addr = (side == 0 ? d_dst_s[ent] : d_dst_n[ent]);
        if (!addr) return;
        double* dd = (double*)addr;
        const size_t ci = (((size_t)t * nl + lev) * lnsh + n2) * im + n1;
        const double g = dd[ci];
        dd[ci] = 0.0;
        if (dr) dr[(side == 0 ? 0 : S) + k] += g;
    } else {
        if (k >= W) return;
        const int n1  = (int)(k % lnsh);
        const int j   = (int)((k / lnsh) % jm);
        const int lev = (int)((k / ((long long)lnsh * jm)) % nl);
        const int t   = (int)(k / ((long long)lnsh * jm * nl));
        const unsigned long long addr = (side == 2 ? d_dst_w[ent] : d_dst_e[ent]);
        if (!addr) return;
        double* dd = (double*)addr;
        const size_t ci = (((size_t)t * nl + lev) * jm + j) * lnsh + n1;
        const double g = dd[ci];
        dd[ci] = 0.0;
        if (dr) {
            const long long kg = (((long long)t * nl + lev) * JMG + (j + JOFF)) * lnsh + n1;
            dr[2 * S + (side == 2 ? 0 : WG) + kg] += g;
        }
    }
}
