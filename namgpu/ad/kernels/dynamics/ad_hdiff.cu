// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family dynamics.
// Derived from the forward kernels in namgpu/kernels/ (bnd_bocoh_blend.cu, bnd_bocoh_update.cu, bnd_bocov_blend.cu, bnd_bocov_update.cu, drv_h_to_v_tend.cu, drv_rdtemp.cu, drv_timing_receipt.cu, drv_tqadjust.cu, drv_update_water.cu, dyn_ddamp_extmode.cu, dyn_dht.cu, dyn_hdiff_apply.cu, dyn_hdiff_coef.cu, dyn_pdtsdt.cu, dyn_pgforce_divcor.cu, dyn_pgforce_geopot.cu, dyn_pgforce_pgf.cu, dyn_pgforce_uvupdate.cu, dyn_updates.cu, dyn_updatet.cu, dyn_updateuv.cu, dyn_vtoa.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics and boundary code), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// FP64-accumulating reverse-mode CUDA adjoint kernels for:
//   - dyn_hdiff_coef
//   - dyn_hdiff_apply_diff
//   - dyn_hdiff_apply_update
// gather-based / deterministic reductions (no atomicAdd -> bitwise repeatable).

#include "nmmb_common.cuh"

#define F3(p, i, j, l) (p)[IDX3((i) - 1, (j) - 1, (l) - 1, im, jm)]
#define F2(p, i, j)    (p)[IDX2((i) - 1, (j) - 1, im)]

// =============================================================================
// 1. dyn_hdiff_coef adjoint
// =============================================================================
// Pass 1: for each interior (i,j,l), compute local cotangents:
//   g_deft, g_defs, g_def1, g_def2, g_def3, g_def4, g_q2trm, g_rj, g_dxvj, g_dxvjm, g_rdxhj
// Directly accumulate adj_q2 (1-to-1) and write intermediate cotangents for gather / 1D reductions.
extern "C" __global__ void dyn_hdiff_coef_adj_p1(
    const float* __restrict__ u,
    const float* __restrict__ v,
    const float* __restrict__ w,
    const float* __restrict__ q2,
    const float* __restrict__ dxv,
    const float* __restrict__ rare,
    const float* __restrict__ rdxh,
    const float* __restrict__ epsq2,
    const double* __restrict__ g_def3d,
    double* __restrict__ adj_q2,
    double* __restrict__ buf_gdeft,
    double* __restrict__ buf_gdefs,
    double* __restrict__ buf_gdef1,
    double* __restrict__ buf_gdef2,
    double* __restrict__ buf_gdef3,
    double* __restrict__ buf_gdef4,
    double* __restrict__ buf_grj,
    double* __restrict__ buf_gdxvj,
    double* __restrict__ buf_gdxvjm,
    double* __restrict__ buf_grdxhj,
    const float dyh,
    const float rdyh,
    const int im, const int jm, const int lm,
    const int lpt2, const int hydro, const int global,
    const int JOFF, const int JMG)
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    const size_t idx = IDX3(i0, j0, l0, im, jm);
    const int i = i0 + 1, j = j0 + 1, l = l0 + 1;
    const int jg1 = j + JOFF;
    const bool bdy = (jg1 == 1) || (jg1 == JMG) || (i == 1) || (i == im);

    buf_gdeft[idx]  = 0.0;
    buf_gdefs[idx]  = 0.0;
    buf_gdef1[idx]  = 0.0;
    buf_gdef2[idx]  = 0.0;
    buf_gdef3[idx]  = 0.0;
    buf_gdef4[idx]  = 0.0;
    buf_grj[idx]    = 0.0;
    buf_gdxvj[idx]  = 0.0;
    buf_gdxvjm[idx] = 0.0;
    buf_grdxhj[idx] = 0.0;

    if (bdy) return;
    if (NMMB_SLAB_EDGE(j0, jm, jg1 - 1, JMG, 1)) return;

    const double gd = g_def3d[idx];
    if (gd == 0.0) return;

    const float defvfc_f = 2.0f;
    const float scq2_f   = 50.0f;
    const float defm_f   = global ? 1.6875e-4f : 9999.0f;
    float defc_f;
    if (global) {
        defc_f = (l > lpt2 / 3) ? 0.0f : (defm_f * 0.01f);
    } else {
        defc_f = (l <= 3) ? (0.015f * (float)(3 - l + 1) / 3.0f) : 0.0f;
    }

    // Recompute forward values in FP32 to match branch/clipping decisions exactly
    const float rj_f    = rare[j0];
    const float dxvj_f  = dxv[j0];
    const float dxvjm_f = dxv[j0 - 1];
    const float rdxhj_f = rdxh[j0];

    const float u_m_m = F3(u, i - 1, j - 1, l), u_0_m = F3(u, i, j - 1, l);
    const float u_m_0 = F3(u, i - 1, j, l),     u_0_0 = F3(u, i, j, l);
    const float v_m_m = F3(v, i - 1, j - 1, l), v_0_m = F3(v, i, j - 1, l);
    const float v_m_0 = F3(v, i - 1, j, l),     v_0_0 = F3(v, i, j, l);

    const float deft_f = ((u_0_m + u_0_0 - u_m_m - u_m_0) * dyh
                          - (v_m_0 + v_0_0) * dxvj_f
                          + (v_m_m + v_0_m) * dxvjm_f) * rj_f;
    const float defs_f = ((u_m_0 + u_0_0) * dxvj_f
                          - (u_m_m + u_0_m) * dxvjm_f
                          + (v_0_m + v_0_0 - v_m_m - v_m_0) * dyh) * rj_f;

    float def1_f = 0.0f, def2_f = 0.0f, def3_f = 0.0f, def4_f = 0.0f;
    if (!hydro) {
        def1_f = (F3(w, i, j, l) - F3(w, i, j - 1, l)) * rdyh;
        def2_f = (F3(w, i, j, l) - F3(w, i - 1, j, l)) * rdxhj_f;
        def3_f = (F3(w, i + 1, j, l) - F3(w, i, j, l)) * rdxhj_f;
        def4_f = (F3(w, i, j + 1, l) - F3(w, i, j, l)) * rdyh;
    }

    const float q2v_f = F3(q2, i, j, l);
    const bool q2_active = (q2v_f > epsq2[l0]);
    const float q2trm_f = q2_active ? (scq2_f * q2v_f * rj_f) : 0.0f;

    const float defhp_f = deft_f * deft_f + defs_f * defs_f + q2trm_f;
    const float defvp_f = def1_f * def1_f + def2_f * def2_f + def3_f * def3_f + def4_f * def4_f;
    const float arg_f = defhp_f * 2.0f + defvp_f * defvfc_f;
    const float raw_f = sqrtf(arg_f);

    if (raw_f <= defc_f || raw_f >= defm_f || arg_f <= 0.0f) return;

    // FP64 derivatives
    const double rj    = (double)rj_f;
    const double dxvj  = (double)dxvj_f;
    const double dxvjm = (double)dxvjm_f;
    const double rdxhj = (double)rdxhj_f;
    const double dyh_d = (double)dyh;
    const double rdyh_d = (double)rdyh;

    const double u_mm = (double)u_m_m, u_0m = (double)u_0_m, u_m0 = (double)u_m_0, u_00 = (double)u_0_0;
    const double v_mm = (double)v_m_m, v_0m = (double)v_0_m, v_m0 = (double)v_m_0, v_00 = (double)v_0_0;

    const double deft_inner = (u_0m + u_00 - u_mm - u_m0) * dyh_d
                            - (v_m0 + v_00) * dxvj
                            + (v_mm + v_0m) * dxvjm;
    const double defs_inner = (u_m0 + u_00) * dxvj
                            - (u_mm + u_0m) * dxvjm
                            + (v_0m + v_00 - v_mm - v_m0) * dyh_d;
    const double deft = deft_inner * rj;
    const double defs = defs_inner * rj;

    double def1 = 0.0, def2 = 0.0, def3 = 0.0, def4 = 0.0;
    if (!hydro) {
        def1 = ((double)F3(w, i, j, l) - (double)F3(w, i, j - 1, l)) * rdyh_d;
        def2 = ((double)F3(w, i, j, l) - (double)F3(w, i - 1, j, l)) * rdxhj;
        def3 = ((double)F3(w, i + 1, j, l) - (double)F3(w, i, j, l)) * rdxhj;
        def4 = ((double)F3(w, i, j + 1, l) - (double)F3(w, i, j, l)) * rdyh_d;
    }
    const double q2trm = q2_active ? (50.0 * (double)q2v_f * rj) : 0.0;
    const double arg = (deft * deft + defs * defs + q2trm) * 2.0
                     + (def1 * def1 + def2 * def2 + def3 * def3 + def4 * def4) * 2.0;
    const double raw = sqrt(arg);
    const double g_arg = gd / (2.0 * raw);

    const double g_deft = 4.0 * deft * g_arg;
    const double g_defs = 4.0 * defs * g_arg;
    const double g_q2trm = 2.0 * g_arg;

    buf_gdeft[idx] = g_deft;
    buf_gdefs[idx] = g_defs;

    if (q2_active) {
        adj_q2[idx] += g_q2trm * 50.0 * rj;
    }

    // 1D coefficient partials
    buf_grj[idx] = g_deft * deft_inner + g_defs * defs_inner
                 + (q2_active ? g_q2trm * 50.0 * (double)q2v_f : 0.0);
    buf_gdxvj[idx]  = (g_defs * (u_m0 + u_00) - g_deft * (v_m0 + v_00)) * rj;
    buf_gdxvjm[idx] = (g_deft * (v_mm + v_0m) - g_defs * (u_mm + u_0m)) * rj;

    if (!hydro) {
        const double gd1 = 4.0 * def1 * g_arg;
        const double gd2 = 4.0 * def2 * g_arg;
        const double gd3 = 4.0 * def3 * g_arg;
        const double gd4 = 4.0 * def4 * g_arg;
        buf_gdef1[idx] = gd1;
        buf_gdef2[idx] = gd2;
        buf_gdef3[idx] = gd3;
        buf_gdef4[idx] = gd4;
        buf_grdxhj[idx] = gd2 * ((double)F3(w, i, j, l) - (double)F3(w, i - 1, j, l))
                        + gd3 * ((double)F3(w, i + 1, j, l) - (double)F3(w, i, j, l));
    }
}

// Pass 2: gather into adj_u, adj_v, adj_w (no atomicAdd)
extern "C" __global__ void dyn_hdiff_coef_adj_gather(
    const float* __restrict__ dxv,
    const float* __restrict__ rare,
    const float* __restrict__ rdxh,
    const double* __restrict__ buf_gdeft,
    const double* __restrict__ buf_gdefs,
    const double* __restrict__ buf_gdef1,
    const double* __restrict__ buf_gdef2,
    const double* __restrict__ buf_gdef3,
    const double* __restrict__ buf_gdef4,
    double* __restrict__ adj_u,
    double* __restrict__ adj_v,
    double* __restrict__ adj_w,
    const float dyh,
    const float rdyh,
    const int im, const int jm, const int lm,
    const int hydro)
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    const size_t idx = IDX3(i0, j0, l0, im, jm);
    const double dyh_d = (double)dyh;
    const double rdyh_d = (double)rdyh;

    double gu = 0.0, gv = 0.0;
    // u(i0, j0) and v(i0, j0) are read by cells (I, J) in {(i0,j0), (i0,j0+1), (i0+1,j0), (i0+1,j0+1)}
    // Cell (I, J) uses rj = rare[J], dxvj = dxv[J], dxvjm = dxv[J-1].
    // Boundary cells have buf_gdeft == buf_gdefs == 0 so no boundary check needed beyond array bounds!

    // (I, J) = (i0, j0): u is u(I, J), v is v(I, J)
    {
        const double rj = (double)rare[j0];
        const double dxvj = (double)dxv[j0];
        const double gt = buf_gdeft[idx] * rj;
        const double gs = buf_gdefs[idx] * rj;
        gu += gt * dyh_d + gs * dxvj;
        gv += -gt * dxvj + gs * dyh_d;
    }
    // (I, J) = (i0, j0+1): u is u(I, J-1), v is v(I, J-1)
    if (j0 + 1 < jm) {
        const size_t c = IDX3(i0, j0 + 1, l0, im, jm);
        const double rj = (double)rare[j0 + 1];
        const double dxvjm = (double)dxv[j0];
        const double gt = buf_gdeft[c] * rj;
        const double gs = buf_gdefs[c] * rj;
        gu += gt * dyh_d - gs * dxvjm;
        gv += gt * dxvjm + gs * dyh_d;
    }
    // (I, J) = (i0+1, j0): u is u(I-1, J), v is v(I-1, J)
    if (i0 + 1 < im) {
        const size_t c = IDX3(i0 + 1, j0, l0, im, jm);
        const double rj = (double)rare[j0];
        const double dxvj = (double)dxv[j0];
        const double gt = buf_gdeft[c] * rj;
        const double gs = buf_gdefs[c] * rj;
        gu += -gt * dyh_d + gs * dxvj;
        gv += -gt * dxvj - gs * dyh_d;
    }
    // (I, J) = (i0+1, j0+1): u is u(I-1, J-1), v is v(I-1, J-1)
    if (i0 + 1 < im && j0 + 1 < jm) {
        const size_t c = IDX3(i0 + 1, j0 + 1, l0, im, jm);
        const double rj = (double)rare[j0 + 1];
        const double dxvjm = (double)dxv[j0];
        const double gt = buf_gdeft[c] * rj;
        const double gs = buf_gdefs[c] * rj;
        gu += -gt * dyh_d - gs * dxvjm;
        gv += gt * dxvjm - gs * dyh_d;
    }

    adj_u[idx] += gu;
    adj_v[idx] += gv;

    if (!hydro) {
        double gw = 0.0;
        const double rdxh_j = (double)rdxh[j0];
        // Self cell (i0, j0): def1 (+w), def2 (+w), def3 (-w), def4 (-w)
        gw += (buf_gdef1[idx] - buf_gdef4[idx]) * rdyh_d
            + (buf_gdef2[idx] - buf_gdef3[idx]) * rdxh_j;
        // Cell (i0, j0+1): def1 reads -w(i0, j0)
        if (j0 + 1 < jm) gw -= buf_gdef1[IDX3(i0, j0 + 1, l0, im, jm)] * rdyh_d;
        // Cell (i0+1, j0): def2 reads -w(i0, j0)
        if (i0 + 1 < im) gw -= buf_gdef2[IDX3(i0 + 1, j0, l0, im, jm)] * rdxh_j;
        // Cell (i0-1, j0): def3 reads +w(i0, j0)
        if (i0 - 1 >= 0) gw += buf_gdef3[IDX3(i0 - 1, j0, l0, im, jm)] * rdxh_j;
        // Cell (i0, j0-1): def4 reads +w(i0, j0)
        if (j0 - 1 >= 0) gw += buf_gdef4[IDX3(i0, j0 - 1, l0, im, jm)] * rdyh_d;
        adj_w[idx] += gw;
    }
}

// Pass 3: deterministic 1D row reductions for dxv, rare, rdxh
extern "C" __global__ void dyn_hdiff_coef_adj_1d(
    const double* __restrict__ buf_grj,
    const double* __restrict__ buf_gdxvj,
    const double* __restrict__ buf_gdxvjm,
    const double* __restrict__ buf_grdxhj,
    double* __restrict__ adj_dxv,
    double* __restrict__ adj_rare,
    double* __restrict__ adj_rdxh,
    const int im, const int jm, const int lm)
{
    const int j0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (j0 >= jm) return;
    double s_rare = 0.0, s_dxv = 0.0, s_rdxh = 0.0;
    for (int l0 = 0; l0 < lm; ++l0) {
        for (int i0 = 0; i0 < im; ++i0) {
            const size_t c = IDX3(i0, j0, l0, im, jm);
            s_rare += buf_grj[c];
            s_dxv  += buf_gdxvj[c];
            s_rdxh += buf_grdxhj[c];
            if (j0 + 1 < jm) {
                s_dxv += buf_gdxvjm[IDX3(i0, j0 + 1, l0, im, jm)];
            }
        }
    }
    adj_rare[j0] += s_rare;
    adj_dxv[j0]  += s_dxv;
    adj_rdxh[j0] += s_rdxh;
}

// Zero written outputs of dyn_hdiff_coef
extern "C" __global__ void dyn_hdiff_coef_zero_out(
    double* __restrict__ adj_def3d,
    double* __restrict__ adj_fmlx,
    double* __restrict__ adj_fmly,
    const int im, const int jm, const int lm,
    const int JOFF, const int JMG)
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    const size_t idx = IDX3(i0, j0, l0, im, jm);
    const int i = i0 + 1, j = j0 + 1;
    const int jg1 = j + JOFF;
    const bool bdy = (jg1 == 1) || (jg1 == JMG) || (i == 1) || (i == im);
    if (!bdy && NMMB_SLAB_EDGE(j0, jm, jg1 - 1, JMG, 1)) return;
    adj_def3d[idx] = 0.0;
    if (i >= 2 && j >= 2) {
        adj_fmlx[idx] = 0.0;
        adj_fmly[idx] = 0.0;
    }
}

#undef F3
#undef F2

// =============================================================================
// 2. dyn_hdiff_apply_diff adjoint
// =============================================================================
__device__ __forceinline__ double hda_hkx(const float* def3d, int a, int b, int l0, int im, int jm) {
    return (double)def3d[IDX3(a - 1, b, l0, im, jm)] + (double)def3d[IDX3(a, b, l0, im, jm)];
}
__device__ __forceinline__ double hda_hky(const float* def3d, int a, int b, int l0, int im, int jm) {
    return (double)def3d[IDX3(a, b - 1, l0, im, jm)] + (double)def3d[IDX3(a, b, l0, im, jm)];
}

// Scalar x-flux cotangent at edge (a, b), active for a in [1, im-1], b in [1, jm-2]
__device__ __forceinline__ double hda_g_sx(
    const double* g_dif, const float* hdacx, int a, int b, int l0, int im, int jm)
{
    if (b < 1 || b > jm - 2 || a < 1 || a > im - 1) return 0.0;
    double s = 0.0;
    if (a - 1 >= 1 && a - 1 <= im - 2) s += g_dif[IDX3(a - 1, b, l0, im, jm)] * (double)hdacx[IDX2(a - 1, b, im)];
    if (a >= 1 && a <= im - 2)         s -= g_dif[IDX3(a, b, l0, im, jm)]     * (double)hdacx[IDX2(a, b, im)];
    return s;
}
// Scalar y-flux cotangent at edge (a, b), active for a in [1, im-2], b in [1, jm-1]
__device__ __forceinline__ double hda_g_sy(
    const double* g_dif, const float* hdacy, int a, int b, int l0, int im, int jm)
{
    if (a < 1 || a > im - 2 || b < 1 || b > jm - 1) return 0.0;
    double s = 0.0;
    if (b - 1 >= 1 && b - 1 <= jm - 2) s += g_dif[IDX3(a, b - 1, l0, im, jm)] * (double)hdacy[IDX2(a, b - 1, im)];
    if (b >= 1 && b <= jm - 2)         s -= g_dif[IDX3(a, b, l0, im, jm)]     * (double)hdacy[IDX2(a, b, im)];
    return s;
}
// Velocity x-flux cotangent at edge (a, b), active for a in [1, im-2], b in [1, jm-3]
__device__ __forceinline__ double hda_g_vx(
    const double* g_dif, const float* hdacvx, int a, int b, int l0, int im, int jm)
{
    if (b < 1 || b > jm - 3 || a < 1 || a > im - 2) return 0.0;
    double s = 0.0;
    if (a - 1 >= 1 && a - 1 <= im - 3) s += g_dif[IDX3(a - 1, b, l0, im, jm)] * (double)hdacvx[IDX2(a - 1, b, im)];
    if (a >= 1 && a <= im - 3)         s -= g_dif[IDX3(a, b, l0, im, jm)]     * (double)hdacvx[IDX2(a, b, im)];
    return s;
}
// Velocity y-flux cotangent at edge (a, b), active for a in [1, im-3], b in [1, jm-2]
__device__ __forceinline__ double hda_g_vy(
    const double* g_dif, const float* hdacvy, int a, int b, int l0, int im, int jm)
{
    if (a < 1 || a > im - 3 || b < 1 || b > jm - 2) return 0.0;
    double s = 0.0;
    if (b - 1 >= 1 && b - 1 <= jm - 3) s += g_dif[IDX3(a, b - 1, l0, im, jm)] * (double)hdacvy[IDX2(a, b - 1, im)];
    if (b >= 1 && b <= jm - 3)         s -= g_dif[IDX3(a, b, l0, im, jm)]     * (double)hdacvy[IDX2(a, b, im)];
    return s;
}

__device__ __forceinline__ double hda_g_hkx_at(
    int A, int B, int l0, int im, int jm,
    const float* fmlx, const float* t, const float* q, const float* cw, const float* q2,
    const float* u, const float* v,
    const float* hdacx, const float* hdacvy,
    const double* g_tdif, const double* g_qdif, const double* g_cdif, const double* g_q2dif,
    const double* g_udif, const double* g_vdif)
{
    double g = 0.0;
    // Scalar x-flux at (A, B)
    if (A >= 1 && A <= im - 1 && B >= 1 && B <= jm - 2) {
        const size_t c = IDX3(A, B, l0, im, jm);
        const size_t cm = IDX3(A - 1, B, l0, im, jm);
        const double fx = (double)fmlx[c];
        double s = 0.0;
        s += hda_g_sx(g_tdif, hdacx, A, B, l0, im, jm)  * ((double)t[c]  - (double)t[cm]);
        s += hda_g_sx(g_qdif, hdacx, A, B, l0, im, jm)  * ((double)q[c]  - (double)q[cm]);
        s += hda_g_sx(g_cdif, hdacx, A, B, l0, im, jm)  * ((double)cw[c] - (double)cw[cm]);
        s += hda_g_sx(g_q2dif, hdacx, A, B, l0, im, jm) * ((double)q2[c] - (double)q2[cm]);
        g += s * fx;
    }
    // Velocity y-flux at (a = A - 1, b = B) uses hkx(a + 1, b) = hkx(A, B)
    const int a = A - 1;
    if (a >= 1 && a <= im - 3 && B >= 1 && B <= jm - 2) {
        const size_t c = IDX3(a, B, l0, im, jm);
        const size_t cm = IDX3(a, B - 1, l0, im, jm);
        g += hda_g_vy(g_udif, hdacvy, a, B, l0, im, jm) * ((double)u[c] - (double)u[cm]);
        g += hda_g_vy(g_vdif, hdacvy, a, B, l0, im, jm) * ((double)v[c] - (double)v[cm]);
    }
    return g;
}

__device__ __forceinline__ double hda_g_hky_at(
    int A, int B, int l0, int im, int jm,
    const float* fmly, const float* t, const float* q, const float* cw, const float* q2,
    const float* u, const float* v,
    const float* hdacy, const float* hdacvx,
    const double* g_tdif, const double* g_qdif, const double* g_cdif, const double* g_q2dif,
    const double* g_udif, const double* g_vdif)
{
    double g = 0.0;
    // Scalar y-flux at (A, B)
    if (A >= 1 && A <= im - 2 && B >= 1 && B <= jm - 1) {
        const size_t c = IDX3(A, B, l0, im, jm);
        const size_t cm = IDX3(A, B - 1, l0, im, jm);
        const double fy = (double)fmly[c];
        double s = 0.0;
        s += hda_g_sy(g_tdif, hdacy, A, B, l0, im, jm)  * ((double)t[c]  - (double)t[cm]);
        s += hda_g_sy(g_qdif, hdacy, A, B, l0, im, jm)  * ((double)q[c]  - (double)q[cm]);
        s += hda_g_sy(g_cdif, hdacy, A, B, l0, im, jm)  * ((double)cw[c] - (double)cw[cm]);
        s += hda_g_sy(g_q2dif, hdacy, A, B, l0, im, jm) * ((double)q2[c] - (double)q2[cm]);
        g += s * fy;
    }
    // Velocity x-flux at (a = A, b = B - 1) uses hky(a, b + 1) = hky(A, B)
    const int b = B - 1;
    if (A >= 1 && A <= im - 2 && b >= 1 && b <= jm - 3) {
        const size_t c = IDX3(A, b, l0, im, jm);
        const size_t cm = IDX3(A - 1, b, l0, im, jm);
        g += hda_g_vx(g_udif, hdacvx, A, b, l0, im, jm) * ((double)u[c] - (double)u[cm]);
        g += hda_g_vx(g_vdif, hdacvx, A, b, l0, im, jm) * ((double)v[c] - (double)v[cm]);
    }
    return g;
}

extern "C" __global__ void dyn_hdiff_apply_diff_adj_3d(
    const int lm, const int im, const int jm,
    const float* __restrict__ fmlx, const float* __restrict__ fmly,
    const float* __restrict__ t, const float* __restrict__ q,
    const float* __restrict__ cw, const float* __restrict__ q2,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ def3d,
    const float* __restrict__ hdacx, const float* __restrict__ hdacy,
    const float* __restrict__ hdacvx, const float* __restrict__ hdacvy,
    const double* __restrict__ g_tdif, const double* __restrict__ g_qdif,
    const double* __restrict__ g_cdif, const double* __restrict__ g_q2dif,
    const double* __restrict__ g_udif, const double* __restrict__ g_vdif,
    double* __restrict__ adj_fmlx, double* __restrict__ adj_fmly,
    double* __restrict__ adj_t, double* __restrict__ adj_q,
    double* __restrict__ adj_cw, double* __restrict__ adj_q2,
    double* __restrict__ adj_u, double* __restrict__ adj_v,
    double* __restrict__ adj_def3d)
{
    POINT_IJL
    if (l0 >= lm || i0 >= im || j0 >= jm) return;
    const size_t n = IDX3(i0, j0, l0, im, jm);

    // 1. adj_fmlx at (i0, j0): active for i0 in [1, im-1], j0 in [1, jm-2]
    if (i0 >= 1 && i0 <= im - 1 && j0 >= 1 && j0 <= jm - 2) {
        const size_t nm = IDX3(i0 - 1, j0, l0, im, jm);
        const double hkx = hda_hkx(def3d, i0, j0, l0, im, jm);
        double s = 0.0;
        s += hda_g_sx(g_tdif, hdacx, i0, j0, l0, im, jm)  * ((double)t[n]  - (double)t[nm]);
        s += hda_g_sx(g_qdif, hdacx, i0, j0, l0, im, jm)  * ((double)q[n]  - (double)q[nm]);
        s += hda_g_sx(g_cdif, hdacx, i0, j0, l0, im, jm)  * ((double)cw[n] - (double)cw[nm]);
        s += hda_g_sx(g_q2dif, hdacx, i0, j0, l0, im, jm) * ((double)q2[n] - (double)q2[nm]);
        adj_fmlx[n] += s * hkx;
    }

    // 2. adj_fmly at (i0, j0): active for i0 in [1, im-2], j0 in [1, jm-1]
    if (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 1) {
        const size_t nm = IDX3(i0, j0 - 1, l0, im, jm);
        const double hky = hda_hky(def3d, i0, j0, l0, im, jm);
        double s = 0.0;
        s += hda_g_sy(g_tdif, hdacy, i0, j0, l0, im, jm)  * ((double)t[n]  - (double)t[nm]);
        s += hda_g_sy(g_qdif, hdacy, i0, j0, l0, im, jm)  * ((double)q[n]  - (double)q[nm]);
        s += hda_g_sy(g_cdif, hdacy, i0, j0, l0, im, jm)  * ((double)cw[n] - (double)cw[nm]);
        s += hda_g_sy(g_q2dif, hdacy, i0, j0, l0, im, jm) * ((double)q2[n] - (double)q2[nm]);
        adj_fmly[n] += s * hky;
    }

    // 3. Scalars t, q, cw, q2 at (i0, j0): gather from x-edges (i0, j0), (i0+1, j0) and y-edges (i0, j0), (i0, j0+1)
    const double hkfx_0 = (i0 >= 1 && i0 <= im - 1 && j0 >= 1 && j0 <= jm - 2)
        ? hda_hkx(def3d, i0, j0, l0, im, jm) * (double)fmlx[n] : 0.0;
    const double hkfx_p = (i0 + 1 >= 1 && i0 + 1 <= im - 1 && j0 >= 1 && j0 <= jm - 2)
        ? hda_hkx(def3d, i0 + 1, j0, l0, im, jm) * (double)fmlx[IDX3(i0 + 1, j0, l0, im, jm)] : 0.0;
    const double hkfy_0 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 1)
        ? hda_hky(def3d, i0, j0, l0, im, jm) * (double)fmly[n] : 0.0;
    const double hkfy_p = (i0 >= 1 && i0 <= im - 2 && j0 + 1 >= 1 && j0 + 1 <= jm - 1)
        ? hda_hky(def3d, i0, j0 + 1, l0, im, jm) * (double)fmly[IDX3(i0, j0 + 1, l0, im, jm)] : 0.0;

    adj_t[n]  += hda_g_sx(g_tdif, hdacx, i0, j0, l0, im, jm) * hkfx_0
               - hda_g_sx(g_tdif, hdacx, i0 + 1, j0, l0, im, jm) * hkfx_p
               + hda_g_sy(g_tdif, hdacy, i0, j0, l0, im, jm) * hkfy_0
               - hda_g_sy(g_tdif, hdacy, i0, j0 + 1, l0, im, jm) * hkfy_p;
    adj_q[n]  += hda_g_sx(g_qdif, hdacx, i0, j0, l0, im, jm) * hkfx_0
               - hda_g_sx(g_qdif, hdacx, i0 + 1, j0, l0, im, jm) * hkfx_p
               + hda_g_sy(g_qdif, hdacy, i0, j0, l0, im, jm) * hkfy_0
               - hda_g_sy(g_qdif, hdacy, i0, j0 + 1, l0, im, jm) * hkfy_p;
    adj_cw[n] += hda_g_sx(g_cdif, hdacx, i0, j0, l0, im, jm) * hkfx_0
               - hda_g_sx(g_cdif, hdacx, i0 + 1, j0, l0, im, jm) * hkfx_p
               + hda_g_sy(g_cdif, hdacy, i0, j0, l0, im, jm) * hkfy_0
               - hda_g_sy(g_cdif, hdacy, i0, j0 + 1, l0, im, jm) * hkfy_p;
    adj_q2[n] += hda_g_sx(g_q2dif, hdacx, i0, j0, l0, im, jm) * hkfx_0
               - hda_g_sx(g_q2dif, hdacx, i0 + 1, j0, l0, im, jm) * hkfx_p
               + hda_g_sy(g_q2dif, hdacy, i0, j0, l0, im, jm) * hkfy_0
               - hda_g_sy(g_q2dif, hdacy, i0, j0 + 1, l0, im, jm) * hkfy_p;

    // 4. Velocities u, v at (i0, j0)
    const double hky_u0 = (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 3)
        ? hda_hky(def3d, i0, j0 + 1, l0, im, jm) : 0.0;
    const double hky_up = (i0 + 1 >= 1 && i0 + 1 <= im - 2 && j0 >= 1 && j0 <= jm - 3)
        ? hda_hky(def3d, i0 + 1, j0 + 1, l0, im, jm) : 0.0;
    const double hkx_u0 = (i0 >= 1 && i0 <= im - 3 && j0 >= 1 && j0 <= jm - 2)
        ? hda_hkx(def3d, i0 + 1, j0, l0, im, jm) : 0.0;
    const double hkx_up = (i0 >= 1 && i0 <= im - 3 && j0 + 1 >= 1 && j0 + 1 <= jm - 2)
        ? hda_hkx(def3d, i0 + 1, j0 + 1, l0, im, jm) : 0.0;

    adj_u[n] += hda_g_vx(g_udif, hdacvx, i0, j0, l0, im, jm) * hky_u0
              - hda_g_vx(g_udif, hdacvx, i0 + 1, j0, l0, im, jm) * hky_up
              + hda_g_vy(g_udif, hdacvy, i0, j0, l0, im, jm) * hkx_u0
              - hda_g_vy(g_udif, hdacvy, i0, j0 + 1, l0, im, jm) * hkx_up;
    adj_v[n] += hda_g_vx(g_vdif, hdacvx, i0, j0, l0, im, jm) * hky_u0
              - hda_g_vx(g_vdif, hdacvx, i0 + 1, j0, l0, im, jm) * hky_up
              + hda_g_vy(g_vdif, hdacvy, i0, j0, l0, im, jm) * hkx_u0
              - hda_g_vy(g_vdif, hdacvy, i0, j0 + 1, l0, im, jm) * hkx_up;

    // 5. adj_def3d at (i0, j0): appears in hkx(i0, j0), hkx(i0+1, j0), hky(i0, j0), hky(i0, j0+1)
    double gd = 0.0;
    gd += hda_g_hkx_at(i0, j0, l0, im, jm, fmlx, t, q, cw, q2, u, v, hdacx, hdacvy, g_tdif, g_qdif, g_cdif, g_q2dif, g_udif, g_vdif);
    gd += hda_g_hkx_at(i0 + 1, j0, l0, im, jm, fmlx, t, q, cw, q2, u, v, hdacx, hdacvy, g_tdif, g_qdif, g_cdif, g_q2dif, g_udif, g_vdif);
    gd += hda_g_hky_at(i0, j0, l0, im, jm, fmly, t, q, cw, q2, u, v, hdacy, hdacvx, g_tdif, g_qdif, g_cdif, g_q2dif, g_udif, g_vdif);
    gd += hda_g_hky_at(i0, j0 + 1, l0, im, jm, fmly, t, q, cw, q2, u, v, hdacy, hdacvx, g_tdif, g_qdif, g_cdif, g_q2dif, g_udif, g_vdif);
    adj_def3d[n] += gd;
}

// 2D reductions for hdacx, hdacy, hdacvx, hdacvy (1 thread per (i0, j0), deterministic loop over l0)
extern "C" __global__ void dyn_hdiff_apply_diff_adj_2d(
    const int lm, const int im, const int jm,
    const float* __restrict__ fmlx, const float* __restrict__ fmly,
    const float* __restrict__ t, const float* __restrict__ q,
    const float* __restrict__ cw, const float* __restrict__ q2,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ def3d,
    const double* __restrict__ g_tdif, const double* __restrict__ g_qdif,
    const double* __restrict__ g_cdif, const double* __restrict__ g_q2dif,
    const double* __restrict__ g_udif, const double* __restrict__ g_vdif,
    double* __restrict__ adj_hdacx, double* __restrict__ adj_hdacy,
    double* __restrict__ adj_hdacvx, double* __restrict__ adj_hdacvy)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (i0 >= im || j0 >= jm) return;
    const size_t h = IDX2(i0, j0, im);

    if (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2) {
        double sx = 0.0, sy = 0.0;
        for (int l0 = 0; l0 < lm; ++l0) {
            const size_t n = IDX3(i0, j0, l0, im, jm);
            const size_t nxp = IDX3(i0 + 1, j0, l0, im, jm);
            const size_t nxm = IDX3(i0 - 1, j0, l0, im, jm);
            const size_t nyp = IDX3(i0, j0 + 1, l0, im, jm);
            const size_t nym = IDX3(i0, j0 - 1, l0, im, jm);

            const double hkfx_p = hda_hkx(def3d, i0 + 1, j0, l0, im, jm) * (double)fmlx[nxp];
            const double hkfx_0 = hda_hkx(def3d, i0, j0, l0, im, jm)     * (double)fmlx[n];
            const double hkfy_p = hda_hky(def3d, i0, j0 + 1, l0, im, jm) * (double)fmly[nyp];
            const double hkfy_0 = hda_hky(def3d, i0, j0, l0, im, jm)     * (double)fmly[n];

            auto accum = [&](const float* f, const double* gd) {
                const double txp = ((double)f[nxp] - (double)f[n])   * hkfx_p;
                const double tx0 = ((double)f[n]   - (double)f[nxm]) * hkfx_0;
                const double typ = ((double)f[nyp] - (double)f[n])   * hkfy_p;
                const double ty0 = ((double)f[n]   - (double)f[nym]) * hkfy_0;
                sx += gd[n] * (txp - tx0);
                sy += gd[n] * (typ - ty0);
            };
            accum(t, g_tdif);
            accum(q, g_qdif);
            accum(cw, g_cdif);
            accum(q2, g_q2dif);
        }
        adj_hdacx[h] += sx;
        adj_hdacy[h] += sy;
    }

    if (i0 >= 1 && i0 <= im - 3 && j0 >= 1 && j0 <= jm - 3) {
        double svx = 0.0, svy = 0.0;
        for (int l0 = 0; l0 < lm; ++l0) {
            const size_t n = IDX3(i0, j0, l0, im, jm);
            const size_t nxp = IDX3(i0 + 1, j0, l0, im, jm);
            const size_t nxm = IDX3(i0 - 1, j0, l0, im, jm);
            const size_t nyp = IDX3(i0, j0 + 1, l0, im, jm);
            const size_t nym = IDX3(i0, j0 - 1, l0, im, jm);

            const double hky_p = hda_hky(def3d, i0 + 1, j0 + 1, l0, im, jm);
            const double hky_0 = hda_hky(def3d, i0,     j0 + 1, l0, im, jm);
            const double hkx_p = hda_hkx(def3d, i0 + 1, j0 + 1, l0, im, jm);
            const double hkx_0 = hda_hkx(def3d, i0 + 1, j0,     l0, im, jm);

            auto accumv = [&](const float* f, const double* gd) {
                const double uxp = ((double)f[nxp] - (double)f[n])   * hky_p;
                const double ux0 = ((double)f[n]   - (double)f[nxm]) * hky_0;
                const double uyp = ((double)f[nyp] - (double)f[n])   * hkx_p;
                const double uy0 = ((double)f[n]   - (double)f[nym]) * hkx_0;
                svx += gd[n] * (uxp - ux0);
                svy += gd[n] * (uyp - uy0);
            };
            accumv(u, g_udif);
            accumv(v, g_vdif);
        }
        adj_hdacvx[h] += svx;
        adj_hdacvy[h] += svy;
    }
}

extern "C" __global__ void dyn_hdiff_apply_diff_zero_out(
    const int lm, const int im, const int jm,
    double* __restrict__ adj_tdif, double* __restrict__ adj_qdif,
    double* __restrict__ adj_cdif, double* __restrict__ adj_q2dif,
    double* __restrict__ adj_udif, double* __restrict__ adj_vdif)
{
    POINT_IJL
    if (l0 >= lm || i0 >= im || j0 >= jm) return;
    const size_t n = IDX3(i0, j0, l0, im, jm);
    if (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2) {
        adj_tdif[n]  = 0.0;
        adj_qdif[n]  = 0.0;
        adj_cdif[n]  = 0.0;
        adj_q2dif[n] = 0.0;
    }
    if (i0 >= 1 && i0 <= im - 3 && j0 >= 1 && j0 <= jm - 3) {
        adj_udif[n] = 0.0;
        adj_vdif[n] = 0.0;
    }
}

// =============================================================================
// 3. dyn_hdiff_apply_update adjoint
// =============================================================================
extern "C" __global__ void dyn_hdiff_apply_update_adj(
    const int lm, const int im, const int jm, const float facdif,
    const double* __restrict__ g_t, const double* __restrict__ g_q,
    const double* __restrict__ g_cw, const double* __restrict__ g_q2,
    const double* __restrict__ g_u, const double* __restrict__ g_v,
    double* __restrict__ adj_tdif, double* __restrict__ adj_qdif,
    double* __restrict__ adj_cdif, double* __restrict__ adj_q2dif,
    double* __restrict__ adj_udif, double* __restrict__ adj_vdif)
{
    POINT_IJL
    if (l0 >= lm || i0 >= im || j0 >= jm) return;
    const size_t n = IDX3(i0, j0, l0, im, jm);
    if (i0 >= 1 && i0 <= im - 2 && j0 >= 1 && j0 <= jm - 2) {
        adj_tdif[n]  += g_t[n];
        adj_qdif[n]  += (double)facdif * g_q[n];
        adj_cdif[n]  += (double)facdif * g_cw[n];
        adj_q2dif[n] += g_q2[n];
    }
    if (i0 >= 1 && i0 <= im - 3 && j0 >= 1 && j0 <= jm - 3) {
        adj_udif[n] += g_u[n];
        adj_vdif[n] += g_v[n];
    }
}
