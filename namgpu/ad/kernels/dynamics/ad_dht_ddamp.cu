// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family dynamics.
// Derived from the forward kernels in namgpu/kernels/ (bnd_bocoh_blend.cu, bnd_bocoh_update.cu, bnd_bocov_blend.cu, bnd_bocov_update.cu, drv_h_to_v_tend.cu, drv_rdtemp.cu, drv_timing_receipt.cu, drv_tqadjust.cu, drv_update_water.cu, dyn_ddamp_extmode.cu, dyn_dht.cu, dyn_hdiff_apply.cu, dyn_hdiff_coef.cu, dyn_pdtsdt.cu, dyn_pgforce_divcor.cu, dyn_pgforce_geopot.cu, dyn_pgforce_pgf.cu, dyn_pgforce_uvupdate.cu, dyn_updates.cu, dyn_updatet.cu, dyn_updateuv.cu, dyn_vtoa.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics and boundary code), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// FP64-accumulating reverse-mode CUDA adjoint kernels for:
//   - dht_flux, dht_div, dht_cum
//   - ddamp_apd_dive, ddamp_rdd, ddamp_uv
// no atomicAdd -> bitwise repeatable.

#include "nmmb_common.cuh"

#define DHT_CFC 1.533f
#define DHT_BFC (1.0f - 1.533f)

#define DDAMP_CFC     1.533f
#define DDAMP_DFAC    9.0f
#define DDAMP_DPB     1500.0f
#define DDAMP_ASSIMFC 5.0f

// =============================================================================
// 17. dht_flux adjoint (gather-based, no atomicAdd)
// =============================================================================
__device__ __forceinline__ void dht_flux_cell_pds(
    int i0, int j0, int l0, int IM, int JM,
    const float* dsg2, const float* pdsg1,
    const float* pd, const float* pdo,
    double* pdxp_o, double* pdyp_o, double* pdnep_o, double* pdnwp_o,
    double* pdx_o, double* pdy_o, double* pdne_o, double* pdnw_o)
{
    const double cfc = (double)DHT_CFC;
    const double bfc = (double)DHT_BFC;
    const double pd00 = (double)pd[IDX2(i0,     j0,     IM)];
    const double pdm0 = (double)pd[IDX2(i0 - 1, j0,     IM)];
    const double pd0m = (double)pd[IDX2(i0,     j0 - 1, IM)];
    const double pdmm = (double)pd[IDX2(i0 - 1, j0 - 1, IM)];
    const double po00 = (double)pdo[IDX2(i0,     j0,     IM)];
    const double pom0 = (double)pdo[IDX2(i0 - 1, j0,     IM)];
    const double po0m = (double)pdo[IDX2(i0,     j0 - 1, IM)];
    const double pomm = (double)pdo[IDX2(i0 - 1, j0 - 1, IM)];

    const double pdx  = ((pdm0 + pd00) * cfc + (pom0 + po00) * bfc) * 0.5;
    const double pdy  = ((pd0m + pd00) * cfc + (po0m + po00) * bfc) * 0.5;
    const double pdne = ((pdmm + pd00) * cfc + (pomm + po00) * bfc) * 0.5;
    const double pdnw = ((pd0m + pdm0) * cfc + (po0m + pom0) * bfc) * 0.5;

    const double dsg = (double)dsg2[l0];
    const double pdp = (double)pdsg1[l0];
    *pdxp_o  = dsg * pdx  + pdp;
    *pdyp_o  = dsg * pdy  + pdp;
    *pdnep_o = dsg * pdne + pdp;
    *pdnwp_o = dsg * pdnw + pdp;
    *pdx_o = pdx; *pdy_o = pdy; *pdne_o = pdne; *pdnw_o = pdnw;
}

extern "C" __global__ void dht_flux_adj_uv(
    const int IM, const int JM, const int LM, const float dyv,
    const float* __restrict__ dsg2, const float* __restrict__ pdsg1,
    const float* __restrict__ dxv,
    const float* __restrict__ pd, const float* __restrict__ pdo,
    const double* __restrict__ g_pfx, const double* __restrict__ g_pfy,
    const double* __restrict__ g_pfne, const double* __restrict__ g_pfnw,
    double* __restrict__ adj_u, double* __restrict__ adj_v)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);
    const double dyp1 = (double)dyv;
    const double dyp  = dyp1 * 0.5;

    double gu = 0.0, gv = 0.0;
    double pdxp, pdyp, pdnep, pdnwp, pdx, pdy, pdne, pdnw;

    // Cell (i0+1, j0+1) reads u(i0,j0) in udy and udy1, v(i0,j0) in vdx and vdx1
    if (i0 + 1 < IM && j0 + 1 < JM) {
        const int a = i0 + 1, b = j0 + 1;
        const size_t k = IDX3(a, b, l0, IM, JM);
        dht_flux_cell_pds(a, b, l0, IM, JM, dsg2, pdsg1, pd, pdo, &pdxp, &pdyp, &pdnep, &pdnwp, &pdx, &pdy, &pdne, &pdnw);
        const double dxp1 = (double)dxv[b - 1];
        const double dxp  = dxp1 * 0.5;
        gu += g_pfx[k] * pdxp * dyp + (g_pfne[k] * pdnep - g_pfnw[k] * pdnwp) * dyp1;
        gv += g_pfy[k] * pdyp * dxp + (g_pfne[k] * pdnep + g_pfnw[k] * pdnwp) * dxp1;
    }
    // Cell (i0+1, j0) reads u(i0,j0) in udy (active if j0 >= 1)
    if (i0 + 1 < IM && j0 >= 1) {
        const int a = i0 + 1, b = j0;
        const size_t k = IDX3(a, b, l0, IM, JM);
        dht_flux_cell_pds(a, b, l0, IM, JM, dsg2, pdsg1, pd, pdo, &pdxp, &pdyp, &pdnep, &pdnwp, &pdx, &pdy, &pdne, &pdnw);
        gu += g_pfx[k] * pdxp * dyp;
    }
    // Cell (i0, j0+1) reads v(i0,j0) in vdx (active if i0 >= 1)
    if (i0 >= 1 && j0 + 1 < JM) {
        const int a = i0, b = j0 + 1;
        const size_t k = IDX3(a, b, l0, IM, JM);
        dht_flux_cell_pds(a, b, l0, IM, JM, dsg2, pdsg1, pd, pdo, &pdxp, &pdyp, &pdnep, &pdnwp, &pdx, &pdy, &pdne, &pdnw);
        const double dxp = (double)dxv[b - 1] * 0.5;
        gv += g_pfy[k] * pdyp * dxp;
    }

    adj_u[c] += gu;
    adj_v[c] += gv;
}

extern "C" __global__ void dht_flux_adj_pd(
    const int IM, const int JM, const int LM, const float dyv,
    const float* __restrict__ dsg2, const float* __restrict__ dxv,
    const float* __restrict__ u, const float* __restrict__ v,
    const double* __restrict__ g_pfx, const double* __restrict__ g_pfy,
    const double* __restrict__ g_pfne, const double* __restrict__ g_pfnw,
    double* __restrict__ adj_pd, double* __restrict__ adj_pdo)
{
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    const int J = blockIdx.y * blockDim.y + threadIdx.y;
    if (I >= IM || J >= JM) return;

    const double cfc = (double)DHT_CFC;
    const double bfc = (double)DHT_BFC;
    const double dyp1 = (double)dyv;
    const double dyp  = dyp1 * 0.5;

    double s_pd = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const double dsg = (double)dsg2[l0];
        auto cell_g = [&](int a, int b, double* gpx, double* gpy, double* gpne, double* gpnw) {
            const size_t k = IDX3(a, b, l0, IM, JM);
            const double dxp1 = (double)dxv[b - 1];
            const double dxp  = dxp1 * 0.5;
            const double u_mm = (double)u[IDX3(a - 1, b - 1, l0, IM, JM)];
            const double u_m0 = (double)u[IDX3(a - 1, b,     l0, IM, JM)];
            const double v_mm = (double)v[IDX3(a - 1, b - 1, l0, IM, JM)];
            const double v_0m = (double)v[IDX3(a,     b - 1, l0, IM, JM)];
            const double udy  = (u_mm + u_m0) * dyp;
            const double vdx  = (v_mm + v_0m) * dxp;
            const double udy1 = u_mm * dyp1;
            const double vdx1 = v_mm * dxp1;
            *gpx  = g_pfx[k]  * udy * dsg;
            *gpy  = g_pfy[k]  * vdx * dsg;
            *gpne = g_pfne[k] * (udy1 + vdx1) * dsg;
            *gpnw = g_pfnw[k] * (-udy1 + vdx1) * dsg;
        };

        double gpx, gpy, gpne, gpnw;
        // (a, b) = (I, J): I, J in [1, IM-1]x[1, JM-1] -> participates in pdx, pdy, pdne
        if (I >= 1 && J >= 1) {
            cell_g(I, J, &gpx, &gpy, &gpne, &gpnw);
            s_pd += 0.5 * (gpx + gpy + gpne);
        }
        // (a, b) = (I+1, J): participates in pdx, pdnw
        if (I + 1 < IM && J >= 1) {
            cell_g(I + 1, J, &gpx, &gpy, &gpne, &gpnw);
            s_pd += 0.5 * (gpx + gpnw);
        }
        // (a, b) = (I, J+1): participates in pdy, pdnw
        if (I >= 1 && J + 1 < JM) {
            cell_g(I, J + 1, &gpx, &gpy, &gpne, &gpnw);
            s_pd += 0.5 * (gpy + gpnw);
        }
        // (a, b) = (I+1, J+1): participates in pdne
        if (I + 1 < IM && J + 1 < JM) {
            cell_g(I + 1, J + 1, &gpx, &gpy, &gpne, &gpnw);
            s_pd += 0.5 * gpne;
        }
    }
    const size_t c2 = IDX2(I, J, IM);
    adj_pd[c2]  += s_pd * cfc;
    adj_pdo[c2] += s_pd * bfc;
}

extern "C" __global__ void dht_flux_adj_1d(
    const int IM, const int JM, const int LM, const float dyv,
    const float* __restrict__ dsg2, const float* __restrict__ pdsg1,
    const float* __restrict__ dxv,
    const float* __restrict__ pd, const float* __restrict__ pdo,
    const float* __restrict__ u, const float* __restrict__ v,
    const double* __restrict__ g_pfx, const double* __restrict__ g_pfy,
    const double* __restrict__ g_pfne, const double* __restrict__ g_pfnw,
    double* __restrict__ adj_dsg2, double* __restrict__ adj_pdsg1, double* __restrict__ adj_dxv)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const double dyp1 = (double)dyv;
    const double dyp  = dyp1 * 0.5;

    if (tid < LM) {
        const int l0 = tid;
        double s_dsg2 = 0.0, s_pdsg1 = 0.0;
        for (int j0 = 1; j0 < JM; ++j0) {
            const double dxp1 = (double)dxv[j0 - 1];
            const double dxp  = dxp1 * 0.5;
            for (int i0 = 1; i0 < IM; ++i0) {
                double pdxp, pdyp, pdnep, pdnwp, pdx, pdy, pdne, pdnw;
                dht_flux_cell_pds(i0, j0, l0, IM, JM, dsg2, pdsg1, pd, pdo, &pdxp, &pdyp, &pdnep, &pdnwp, &pdx, &pdy, &pdne, &pdnw);
                const size_t k = IDX3(i0, j0, l0, IM, JM);
                const double u_mm = (double)u[IDX3(i0 - 1, j0 - 1, l0, IM, JM)];
                const double u_m0 = (double)u[IDX3(i0 - 1, j0,     l0, IM, JM)];
                const double v_mm = (double)v[IDX3(i0 - 1, j0 - 1, l0, IM, JM)];
                const double v_0m = (double)v[IDX3(i0,     j0 - 1, l0, IM, JM)];
                const double udy  = (u_mm + u_m0) * dyp;
                const double vdx  = (v_mm + v_0m) * dxp;
                const double udy1 = u_mm * dyp1;
                const double vdx1 = v_mm * dxp1;
                const double gx  = g_pfx[k]  * udy;
                const double gy  = g_pfy[k]  * vdx;
                const double gne = g_pfne[k] * (udy1 + vdx1);
                const double gnw = g_pfnw[k] * (-udy1 + vdx1);
                s_dsg2  += gx * pdx + gy * pdy + gne * pdne + gnw * pdnw;
                s_pdsg1 += gx + gy + gne + gnw;
            }
        }
        adj_dsg2[l0]  += s_dsg2;
        adj_pdsg1[l0] += s_pdsg1;
    }

    if (tid >= LM && tid < LM + JM) {
        const int k_dx = tid - LM; // dxv[k_dx] is used on row j0 = k_dx + 1
        const int j0 = k_dx + 1;
        if (j0 >= 1 && j0 < JM) {
            double s_dxv = 0.0;
            for (int l0 = 0; l0 < LM; ++l0) {
                for (int i0 = 1; i0 < IM; ++i0) {
                    double pdxp, pdyp, pdnep, pdnwp, pdx, pdy, pdne, pdnw;
                    dht_flux_cell_pds(i0, j0, l0, IM, JM, dsg2, pdsg1, pd, pdo, &pdxp, &pdyp, &pdnep, &pdnwp, &pdx, &pdy, &pdne, &pdnw);
                    const size_t k = IDX3(i0, j0, l0, IM, JM);
                    const double v_mm = (double)v[IDX3(i0 - 1, j0 - 1, l0, IM, JM)];
                    const double v_0m = (double)v[IDX3(i0,     j0 - 1, l0, IM, JM)];
                    s_dxv += g_pfy[k] * pdyp * (v_mm + v_0m) * 0.5
                           + (g_pfne[k] * pdnep + g_pfnw[k] * pdnwp) * v_mm;
                }
            }
            adj_dxv[k_dx] += s_dxv;
        }
    }
}

extern "C" __global__ void dht_flux_zero_out(
    const int IM, const int JM, const int LM,
    double* __restrict__ adj_pfx, double* __restrict__ adj_pfy,
    double* __restrict__ adj_pfne, double* __restrict__ adj_pfnw)
{
    POINT_IJL
    if (i0 < 1 || i0 > IM - 1 || j0 < 1 || j0 > JM - 1 || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);
    adj_pfx[c]  = 0.0;
    adj_pfy[c]  = 0.0;
    adj_pfne[c] = 0.0;
    adj_pfnw[c] = 0.0;
}

// =============================================================================
// 18. dht_div adjoint (gather-based, no atomicAdd)
// =============================================================================
__device__ __forceinline__ bool dht_div_is_interior(int i0, int j0, int IM, int JM, int JOFF, int JMG) {
    if (i0 < 1 || i0 >= IM - 1 || j0 < 0 || j0 >= JM) return false;
    const int jg = j0 + JOFF;
    if (jg == 0 || jg == JMG - 1) return false;
    if (NMMB_SLAB_EDGE(j0, JM, jg, JMG, 1)) return false;
    return true;
}

__device__ __forceinline__ double dht_div_g_num(
    int a, int b, int l0, int IM, int JM, int JOFF, int JMG,
    const float* dsg2, const float* pdsg1, const float* fcp, const float* pd,
    const double* g_omgalf)
{
    if (!dht_div_is_interior(a, b, IM, JM, JOFF, JMG)) return 0.0;
    const double denom = (double)dsg2[l0] * (double)pd[IDX2(a, b, IM)] + (double)pdsg1[l0];
    return g_omgalf[IDX3(a, b, l0, IM, JM)] * (double)fcp[b] / denom;
}

__device__ __forceinline__ double dht_div_g_hdiv_f(
    int a, int b, int l0, int IM, int JM, int JOFF, int JMG,
    const float* fdiv, const double* g_div, const double* g_tdiv)
{
    if (!dht_div_is_interior(a, b, IM, JM, JOFF, JMG)) return 0.0;
    const size_t k = IDX3(a, b, l0, IM, JM);
    return (g_div[k] + g_tdiv[k]) * (double)fdiv[b];
}

// 0-based edge (a, b) corresponds to Fortran (i = a+1, j = b+1)
__device__ __forceinline__ double dht_div_g_tx(
    int a, int b, int l0, int IM, int JM, int JOFF, int JMG,
    const float* dsg2, const float* pdsg1, const float* fcp, const float* pd, const double* g_omgalf)
{
    return dht_div_g_num(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf)
         + dht_div_g_num(a - 1, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
}
__device__ __forceinline__ double dht_div_g_ty(
    int a, int b, int l0, int IM, int JM, int JOFF, int JMG,
    const float* dsg2, const float* pdsg1, const float* fcp, const float* pd, const double* g_omgalf)
{
    return dht_div_g_num(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf)
         + dht_div_g_num(a, b - 1, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
}
__device__ __forceinline__ double dht_div_g_tne(
    int a, int b, int l0, int IM, int JM, int JOFF, int JMG,
    const float* dsg2, const float* pdsg1, const float* fcp, const float* pd, const double* g_omgalf)
{
    return 0.25 * (dht_div_g_num(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf)
                 + dht_div_g_num(a - 1, b - 1, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf));
}
__device__ __forceinline__ double dht_div_g_tnw(
    int a, int b, int l0, int IM, int JM, int JOFF, int JMG,
    const float* dsg2, const float* pdsg1, const float* fcp, const float* pd, const double* g_omgalf)
{
    return 0.25 * (dht_div_g_num(a, b - 1, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf)
                 + dht_div_g_num(a - 1, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf));
}

extern "C" __global__ void dht_div_adj_3d(
    const int IM, const int JM, const int LM, const float dyv,
    const float* __restrict__ dsg2, const float* __restrict__ pdsg1,
    const float* __restrict__ dxv, const float* __restrict__ fcp, const float* __restrict__ fdiv,
    const float* __restrict__ pd,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ pcx, const float* __restrict__ pcy,
    const float* __restrict__ pcne, const float* __restrict__ pcnw,
    const double* __restrict__ g_div, const double* __restrict__ g_tdiv, const double* __restrict__ g_omgalf,
    double* __restrict__ adj_u, double* __restrict__ adj_v,
    double* __restrict__ adj_pcx, double* __restrict__ adj_pcy,
    double* __restrict__ adj_pcne, double* __restrict__ adj_pcnw,
    double* __restrict__ adj_pfx, double* __restrict__ adj_pfy,
    double* __restrict__ adj_pfne, double* __restrict__ adj_pfnw,
    double* __restrict__ adj_div, double* __restrict__ adj_tdiv, double* __restrict__ adj_omgalf,
    const int JOFF, const int JMG)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);
    const double dyp1 = (double)dyv;
    const double dyp  = dyp1 * 0.5;

    // 1. pfx, pfy, pfne, pfnw
    const double gd00 = dht_div_g_hdiv_f(i0,     j0,     l0, IM, JM, JOFF, JMG, fdiv, g_div, g_tdiv);
    const double gdm0 = dht_div_g_hdiv_f(i0 - 1, j0,     l0, IM, JM, JOFF, JMG, fdiv, g_div, g_tdiv);
    const double gd0m = dht_div_g_hdiv_f(i0,     j0 - 1, l0, IM, JM, JOFF, JMG, fdiv, g_div, g_tdiv);
    const double gdmm = dht_div_g_hdiv_f(i0 - 1, j0 - 1, l0, IM, JM, JOFF, JMG, fdiv, g_div, g_tdiv);

    adj_pfx[c]  += gdm0 - gd00;
    adj_pfy[c]  += gd0m - gd00;
    adj_pfne[c] += 0.25 * (gdmm - gd00);
    adj_pfnw[c] += 0.25 * (gd0m - gdm0);

    // 2. pcx, pcy, pcne, pcnw at (i0, j0) (valid for i0 >= 1, j0 >= 1 where flux edges exist)
    if (i0 >= 1 && j0 >= 1) {
        const double dxp1 = (double)dxv[j0 - 1];
        const double dxp  = dxp1 * 0.5;
        const double u_mm = (double)u[IDX3(i0 - 1, j0 - 1, l0, IM, JM)];
        const double u_m0 = (double)u[IDX3(i0 - 1, j0,     l0, IM, JM)];
        const double v_mm = (double)v[IDX3(i0 - 1, j0 - 1, l0, IM, JM)];
        const double v_0m = (double)v[IDX3(i0,     j0 - 1, l0, IM, JM)];
        const double udy  = (u_mm + u_m0) * dyp;
        const double vdx  = (v_mm + v_0m) * dxp;
        const double udy1 = u_mm * dyp1;
        const double vdx1 = v_mm * dxp1;

        adj_pcx[c]  += dht_div_g_tx (i0, j0, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf) * udy;
        adj_pcy[c]  += dht_div_g_ty (i0, j0, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf) * vdx;
        adj_pcne[c] += dht_div_g_tne(i0, j0, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf) * (udy1 + vdx1);
        adj_pcnw[c] += dht_div_g_tnw(i0, j0, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf) * (-udy1 + vdx1);
    }

    // 3. u, v at (i0, j0)
    double gu = 0.0, gv = 0.0;
    if (i0 + 1 < IM && j0 + 1 < JM) {
        const int a = i0 + 1, b = j0 + 1;
        const size_t k = IDX3(a, b, l0, IM, JM);
        const double dxp1 = (double)dxv[b - 1];
        const double dxp  = dxp1 * 0.5;
        const double gtx  = dht_div_g_tx (a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
        const double gty  = dht_div_g_ty (a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
        const double gtne = dht_div_g_tne(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
        const double gtnw = dht_div_g_tnw(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
        gu += gtx * (double)pcx[k] * dyp + (gtne * (double)pcne[k] - gtnw * (double)pcnw[k]) * dyp1;
        gv += gty * (double)pcy[k] * dxp + (gtne * (double)pcne[k] + gtnw * (double)pcnw[k]) * dxp1;
    }
    if (i0 + 1 < IM && j0 >= 1) {
        const int a = i0 + 1, b = j0;
        const size_t k = IDX3(a, b, l0, IM, JM);
        const double gtx = dht_div_g_tx(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
        gu += gtx * (double)pcx[k] * dyp;
    }
    if (i0 >= 1 && j0 + 1 < JM) {
        const int a = i0, b = j0 + 1;
        const size_t k = IDX3(a, b, l0, IM, JM);
        const double dxp = (double)dxv[b - 1] * 0.5;
        const double gty = dht_div_g_ty(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
        gv += gty * (double)pcy[k] * dxp;
    }
    adj_u[c] += gu;
    adj_v[c] += gv;

    // 4. Update/zero output adjoints for div, tdiv, omgalf
    const int jg = j0 + JOFF;
    if (i0 == 0 || i0 == IM - 1 || jg == 0 || jg == JMG - 1) {
        adj_div[c]  = 0.0;
        adj_tdiv[c] = 0.0;
    } else if (!NMMB_SLAB_EDGE(j0, JM, jg, JMG, 1)) {
        adj_div[c]    = g_div[c] + g_tdiv[c];
        adj_tdiv[c]   = 0.0;
        adj_omgalf[c] = 0.0;
    }
}

__device__ __forceinline__ double dht_div_eval_omg_expr(
    int i0, int j0, int l0, int IM, int JM, float dyv,
    const float* dxv, const float* u, const float* v,
    const float* pcx, const float* pcy, const float* pcne, const float* pcnw)
{
    const double dyp1 = (double)dyv;
    const double dyp  = dyp1 * 0.5;
    auto tx = [&](int a, int b) {
        const double udy = ((double)u[IDX3(a - 1, b - 1, l0, IM, JM)] + (double)u[IDX3(a - 1, b, l0, IM, JM)]) * dyp;
        return (double)pcx[IDX3(a, b, l0, IM, JM)] * udy;
    };
    auto ty = [&](int a, int b) {
        const double dxp = (double)dxv[b - 1] * 0.5;
        const double vdx = ((double)v[IDX3(a - 1, b - 1, l0, IM, JM)] + (double)v[IDX3(a, b - 1, l0, IM, JM)]) * dxp;
        return (double)pcy[IDX3(a, b, l0, IM, JM)] * vdx;
    };
    auto tne = [&](int a, int b) {
        const double udy1 = (double)u[IDX3(a - 1, b - 1, l0, IM, JM)] * dyp1;
        const double vdx1 = (double)v[IDX3(a - 1, b - 1, l0, IM, JM)] * (double)dxv[b - 1];
        return (double)pcne[IDX3(a, b, l0, IM, JM)] * (udy1 + vdx1);
    };
    auto tnw = [&](int a, int b) {
        const double udy1 = (double)u[IDX3(a - 1, b - 1, l0, IM, JM)] * dyp1;
        const double vdx1 = (double)v[IDX3(a - 1, b - 1, l0, IM, JM)] * (double)dxv[b - 1];
        return (double)pcnw[IDX3(a, b, l0, IM, JM)] * (-udy1 + vdx1);
    };
    const double tsum = tx(i0, j0) + tx(i0 + 1, j0) + ty(i0, j0) + ty(i0, j0 + 1);
    const double tnsum = tne(i0 + 1, j0 + 1) + tne(i0, j0) + tnw(i0, j0 + 1) + tnw(i0 + 1, j0);
    return tsum + 0.25 * tnsum;
}

extern "C" __global__ void dht_div_adj_pd(
    const int IM, const int JM, const int LM, const float dyv,
    const float* __restrict__ dsg2, const float* __restrict__ pdsg1,
    const float* __restrict__ dxv, const float* __restrict__ fcp,
    const float* __restrict__ pd,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ pcx, const float* __restrict__ pcy,
    const float* __restrict__ pcne, const float* __restrict__ pcnw,
    const double* __restrict__ g_omgalf,
    double* __restrict__ adj_pd,
    const int JOFF, const int JMG)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    if (!dht_div_is_interior(i0, j0, IM, JM, JOFF, JMG)) return;
    const size_t c2 = IDX2(i0, j0, IM);
    const double pdij = (double)pd[c2];
    const double fcpp = (double)fcp[j0];
    double s = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const double denom = (double)dsg2[l0] * pdij + (double)pdsg1[l0];
        const double expr = dht_div_eval_omg_expr(i0, j0, l0, IM, JM, dyv, dxv, u, v, pcx, pcy, pcne, pcnw);
        const double g_denom = -g_omgalf[IDX3(i0, j0, l0, IM, JM)] * expr * fcpp / (denom * denom);
        s += g_denom * (double)dsg2[l0];
    }
    adj_pd[c2] += s;
}

extern "C" __global__ void dht_div_adj_1d(
    const int IM, const int JM, const int LM, const float dyv,
    const float* __restrict__ dsg2, const float* __restrict__ pdsg1,
    const float* __restrict__ dxv, const float* __restrict__ fcp,
    const float* __restrict__ pd,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ pcx, const float* __restrict__ pcy,
    const float* __restrict__ pcne, const float* __restrict__ pcnw,
    const float* __restrict__ pfx, const float* __restrict__ pfy,
    const float* __restrict__ pfne, const float* __restrict__ pfnw,
    const double* __restrict__ g_div, const double* __restrict__ g_tdiv, const double* __restrict__ g_omgalf,
    double* __restrict__ adj_dsg2, double* __restrict__ adj_pdsg1,
    double* __restrict__ adj_dxv, double* __restrict__ adj_fcp, double* __restrict__ adj_fdiv,
    const int JOFF, const int JMG)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < LM) {
        const int l0 = tid;
        double s_dsg2 = 0.0, s_pdsg1 = 0.0;
        for (int j0 = 0; j0 < JM; ++j0) {
            for (int i0 = 0; i0 < IM; ++i0) {
                if (!dht_div_is_interior(i0, j0, IM, JM, JOFF, JMG)) continue;
                const double pdij = (double)pd[IDX2(i0, j0, IM)];
                const double denom = (double)dsg2[l0] * pdij + (double)pdsg1[l0];
                const double expr = dht_div_eval_omg_expr(i0, j0, l0, IM, JM, dyv, dxv, u, v, pcx, pcy, pcne, pcnw);
                const double g_denom = -g_omgalf[IDX3(i0, j0, l0, IM, JM)] * expr * (double)fcp[j0] / (denom * denom);
                s_dsg2  += g_denom * pdij;
                s_pdsg1 += g_denom;
            }
        }
        adj_dsg2[l0]  += s_dsg2;
        adj_pdsg1[l0] += s_pdsg1;
    }

    if (tid >= LM && tid < LM + JM) {
        const int j0 = tid - LM;
        // fcp[j0] and fdiv[j0]
        double s_fcp = 0.0, s_fdiv = 0.0;
        for (int l0 = 0; l0 < LM; ++l0) {
            for (int i0 = 0; i0 < IM; ++i0) {
                if (!dht_div_is_interior(i0, j0, IM, JM, JOFF, JMG)) continue;
                const size_t k = IDX3(i0, j0, l0, IM, JM);
                const double pdij = (double)pd[IDX2(i0, j0, IM)];
                const double denom = (double)dsg2[l0] * pdij + (double)pdsg1[l0];
                const double expr = dht_div_eval_omg_expr(i0, j0, l0, IM, JM, dyv, dxv, u, v, pcx, pcy, pcne, pcnw);
                s_fcp += g_omgalf[k] * expr / denom;

                const double hdiv_raw =
                    (((double)pfx[IDX3(i0 + 1, j0, l0, IM, JM)] - (double)pfx[k]
                    + (double)pfy[IDX3(i0, j0 + 1, l0, IM, JM)] - (double)pfy[k])
                    + ((double)pfne[IDX3(i0 + 1, j0 + 1, l0, IM, JM)] - (double)pfne[k]
                    + (double)pfnw[IDX3(i0, j0 + 1, l0, IM, JM)] - (double)pfnw[IDX3(i0 + 1, j0, l0, IM, JM)]) * 0.25);
                s_fdiv += (g_div[k] + g_tdiv[k]) * hdiv_raw;
            }
        }
        adj_fcp[j0]  += s_fcp;
        adj_fdiv[j0] += s_fdiv;

        // dxv[j0] is used on edge row b = j0 + 1
        const int b = j0 + 1;
        if (b >= 1 && b < JM) {
            double s_dxv = 0.0;
            for (int l0 = 0; l0 < LM; ++l0) {
                for (int a = 1; a < IM; ++a) {
                    const size_t k = IDX3(a, b, l0, IM, JM);
                    const double v_mm = (double)v[IDX3(a - 1, b - 1, l0, IM, JM)];
                    const double v_0m = (double)v[IDX3(a,     b - 1, l0, IM, JM)];
                    const double gty  = dht_div_g_ty (a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
                    const double gtne = dht_div_g_tne(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
                    const double gtnw = dht_div_g_tnw(a, b, l0, IM, JM, JOFF, JMG, dsg2, pdsg1, fcp, pd, g_omgalf);
                    s_dxv += gty * (double)pcy[k] * (v_mm + v_0m) * 0.5
                           + (gtne * (double)pcne[k] + gtnw * (double)pcnw[k]) * v_mm;
                }
            }
            adj_dxv[j0] += s_dxv;
        }
    }
}

// =============================================================================
// 19. dht_cum adjoint (suffix sum up each interior column)
// =============================================================================
extern "C" __global__ void dht_cum_adj(
    const int IM, const int JM, const int LM,
    double* __restrict__ adj_tdiv)
{
    COLUMN_IJ(IM, JM)
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2) return;
    for (int l0 = LM - 2; l0 >= 0; --l0) {
        adj_tdiv[IDX3(i0, j0, l0, IM, JM)] += adj_tdiv[IDX3(i0, j0, l0 + 1, IM, JM)];
    }
}

// =============================================================================
// 20. ddamp_apd_dive adjoint
// =============================================================================
extern "C" __global__ void ddamp_apd_dive_adj_div(
    const int IM, const int JM, const int LM,
    const double* __restrict__ g_dive,
    double* __restrict__ adj_div)
{
    POINT_IJL
    if (i0 < 1 || i0 > IM - 2 || j0 < 1 || j0 > JM - 2 || l0 >= LM) return;
    adj_div[IDX3(i0, j0, l0, IM, JM)] += g_dive[IDX2(i0, j0, IM)];
}

extern "C" __global__ void ddamp_apd_dive_adj_2d(
    const int IM, const int JM,
    const double* __restrict__ g_apd,
    double* __restrict__ adj_pd,
    double* __restrict__ adj_pdo,
    double* __restrict__ adj_apd,
    double* __restrict__ adj_dive)
{
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    const int J = blockIdx.y * blockDim.y + threadIdx.y;
    if (I >= IM || J >= JM) return;
    const size_t c2 = IDX2(I, J, IM);

    double s = 0.0;
    for (int da = 0; da <= 1; ++da) {
        for (int db = 0; db <= 1; ++db) {
            const int a = I - da, b = J - db;
            if (a >= 1 && a <= IM - 3 && b >= 1 && b <= JM - 3) {
                s += g_apd[IDX2(a, b, IM)];
            }
        }
    }
    const double cfc = (double)DDAMP_CFC;
    const double bfc = (double)(1.0f - DDAMP_CFC);
    adj_pd[c2]  += 0.25 * cfc * s;
    adj_pdo[c2] += 0.25 * bfc * s;

    if (I >= 1 && I <= IM - 2 && J >= 1 && J <= JM - 2) adj_dive[c2] = 0.0;
    if (I >= 1 && I <= IM - 3 && J >= 1 && J <= JM - 3) adj_apd[c2]  = 0.0;
}

// =============================================================================
// 21. ddamp_rdd adjoint
// =============================================================================
extern "C" __global__ void ddamp_rdd_adj_2d(
    const int IM, const int JM, const int LM,
    const float fcxm, const float pdtop, const float dvd,
    const float* __restrict__ sg1, const float* __restrict__ sg2,
    const float* __restrict__ ddmpu, const float* __restrict__ apd, const float* __restrict__ dive,
    const double* __restrict__ g_rddu, const double* __restrict__ g_rddv,
    double* __restrict__ adj_apd, double* __restrict__ adj_dive,
    double* __restrict__ adj_rddu, double* __restrict__ adj_rddv)
{
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    const int J = blockIdx.y * blockDim.y + threadIdx.y;
    if (I >= IM || J >= JM) return;
    const size_t c2 = IDX2(I, J, IM);
    const double sg1L = (double)sg1[LM];
    const double sg2L = (double)sg2[LM];

    // adj_apd at (I, J) (1-to-1)
    if (I >= 1 && I <= IM - 3 && J >= 1 && J <= JM - 3) {
        const double denom = sg1L * (double)pdtop + sg2L * (double)apd[c2];
        const double rdpd = (double)fcxm / denom;
        const double dud = (double)ddmpu[J];
        const double du = (double)dive[IDX2(I + 1, J, IM)] + (double)dive[IDX2(I + 1, J + 1, IM)]
                        - (double)dive[IDX2(I,     J, IM)] - (double)dive[IDX2(I,     J + 1, IM)];
        const double dv = (double)dive[IDX2(I,     J + 1, IM)] + (double)dive[IDX2(I + 1, J + 1, IM)]
                        - (double)dive[IDX2(I,     J,     IM)] - (double)dive[IDX2(I + 1, J,     IM)];
        const double g_rdpd = g_rddu[c2] * du * dud + g_rddv[c2] * dv * (double)dvd;
        const double g_denom = -g_rdpd * rdpd / denom;
        adj_apd[c2] += g_denom * sg2L;
        adj_rddu[c2] = 0.0;
        adj_rddv[c2] = 0.0;
    }

    // adj_dive at (I, J): gather from (a, b) in {(I,J), (I-1,J), (I,J-1), (I-1,J-1)}
    double gdive = 0.0;
    auto cell_du_dv = [&](int a, int b, double s_u, double s_v) {
        if (a < 1 || a > IM - 3 || b < 1 || b > JM - 3) return;
        const size_t k = IDX2(a, b, IM);
        const double denom = sg1L * (double)pdtop + sg2L * (double)apd[k];
        const double rdpd = (double)fcxm / denom;
        gdive += s_u * g_rddu[k] * (double)ddmpu[b] * rdpd
               + s_v * g_rddv[k] * (double)dvd * rdpd;
    };
    cell_du_dv(I,     J,     -1.0, -1.0); // dive(a, b)
    cell_du_dv(I - 1, J,     +1.0, -1.0); // dive(a+1, b)
    cell_du_dv(I,     J - 1, -1.0, +1.0); // dive(a, b+1)
    cell_du_dv(I - 1, J - 1, +1.0, +1.0); // dive(a+1, b+1)
    adj_dive[c2] += gdive;
}

extern "C" __global__ void ddamp_rdd_adj_1d(
    const int IM, const int JM, const int LM,
    const float fcxm, const float pdtop, const float dvd,
    const float* __restrict__ sg1, const float* __restrict__ sg2,
    const float* __restrict__ ddmpu, const float* __restrict__ apd, const float* __restrict__ dive,
    const double* __restrict__ g_rddu, const double* __restrict__ g_rddv,
    double* __restrict__ adj_sg1, double* __restrict__ adj_sg2, double* __restrict__ adj_ddmpu)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const double sg1L = (double)sg1[LM];
    const double sg2L = (double)sg2[LM];

    if (tid == 0) {
        double s_sg1 = 0.0, s_sg2 = 0.0;
        for (int b = 1; b <= JM - 3; ++b) {
            const double dud = (double)ddmpu[b];
            for (int a = 1; a <= IM - 3; ++a) {
                const size_t k = IDX2(a, b, IM);
                const double denom = sg1L * (double)pdtop + sg2L * (double)apd[k];
                const double rdpd = (double)fcxm / denom;
                const double du = (double)dive[IDX2(a + 1, b, IM)] + (double)dive[IDX2(a + 1, b + 1, IM)]
                                - (double)dive[IDX2(a,     b, IM)] - (double)dive[IDX2(a,     b + 1, IM)];
                const double dv = (double)dive[IDX2(a,     b + 1, IM)] + (double)dive[IDX2(a + 1, b + 1, IM)]
                                - (double)dive[IDX2(a,     b,     IM)] - (double)dive[IDX2(a + 1, b,     IM)];
                const double g_rdpd = g_rddu[k] * du * dud + g_rddv[k] * dv * (double)dvd;
                const double g_denom = -g_rdpd * rdpd / denom;
                s_sg1 += g_denom * (double)pdtop;
                s_sg2 += g_denom * (double)apd[k];
            }
        }
        adj_sg1[LM] += s_sg1;
        adj_sg2[LM] += s_sg2;
    }

    if (tid >= 1 && tid <= JM - 3) {
        const int b = tid;
        double s_dud = 0.0;
        for (int a = 1; a <= IM - 3; ++a) {
            const size_t k = IDX2(a, b, IM);
            const double denom = sg1L * (double)pdtop + sg2L * (double)apd[k];
            const double rdpd = (double)fcxm / denom;
            const double du = (double)dive[IDX2(a + 1, b, IM)] + (double)dive[IDX2(a + 1, b + 1, IM)]
                            - (double)dive[IDX2(a,     b, IM)] - (double)dive[IDX2(a,     b + 1, IM)];
            s_dud += g_rddu[k] * du * rdpd;
        }
        adj_ddmpu[b] += s_dud;
    }
}

// =============================================================================
// 22. ddamp_uv adjoint
// =============================================================================
__device__ __forceinline__ double ddamp_fcim_val(
    int l0, int freerun, float pdtop, const float* sg1, const float* sg2, bool* ramp_active)
{
    if (!freerun) {
        *ramp_active = false;
        return (double)DDAMP_ASSIMFC;
    }
    const float dpl_f = sg1[l0 + 1] * pdtop + sg2[l0 + 1] * 10000.0f;
    if (dpl_f < DDAMP_DPB) {
        *ramp_active = true;
        const double fint = (double)((1.0f - DDAMP_DFAC) / DDAMP_DPB);
        const double dpl = (double)sg1[l0 + 1] * (double)pdtop + (double)sg2[l0 + 1] * 10000.0;
        return fint * dpl + (double)DDAMP_DFAC;
    }
    *ramp_active = false;
    return 1.0;
}

extern "C" __global__ void ddamp_uv_adj_div(
    const int IM, const int JM, const int LM, const int freerun,
    const float pdtop, const float dvd,
    const float* __restrict__ sg1, const float* __restrict__ sg2,
    const float* __restrict__ dsg2, const float* __restrict__ pdsg1,
    const float* __restrict__ ddmpu, const float* __restrict__ apd,
    const double* __restrict__ g_u, const double* __restrict__ g_v,
    double* __restrict__ adj_div)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    bool ramp;
    const double fcim = ddamp_fcim_val(l0, freerun, pdtop, sg1, sg2, &ramp);
    const double dsg = (double)dsg2[l0];
    const double pdp = (double)pdsg1[l0];

    double gd = 0.0;
    auto cell = [&](int a, int b, double su, double sv) {
        if (a < 1 || a > IM - 3 || b < 1 || b > JM - 3) return;
        const size_t p = IDX3(a, b, l0, IM, JM);
        const double rdpd = fcim / (dsg * (double)apd[IDX2(a, b, IM)] + pdp);
        gd += su * g_u[p] * (double)ddmpu[b] * rdpd + sv * g_v[p] * (double)dvd * rdpd;
    };
    cell(i0,     j0,     -1.0, -1.0);
    cell(i0 - 1, j0,     +1.0, -1.0);
    cell(i0,     j0 - 1, -1.0, +1.0);
    cell(i0 - 1, j0 - 1, +1.0, +1.0);
    adj_div[IDX3(i0, j0, l0, IM, JM)] += gd;
}

extern "C" __global__ void ddamp_uv_adj_2d(
    const int IM, const int JM, const int LM, const int freerun,
    const float pdtop, const float dvd,
    const float* __restrict__ sg1, const float* __restrict__ sg2,
    const float* __restrict__ dsg2, const float* __restrict__ pdsg1,
    const float* __restrict__ ddmpu, const float* __restrict__ apd, const float* __restrict__ div,
    const double* __restrict__ g_u, const double* __restrict__ g_v,
    double* __restrict__ adj_apd, double* __restrict__ adj_rddu, double* __restrict__ adj_rddv)
{
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a < 1 || a > IM - 3 || b < 1 || b > JM - 3) return;
    const size_t c2 = IDX2(a, b, IM);
    const double apdc = (double)apd[c2];
    const double dud = (double)ddmpu[b];
    double s_apd = 0.0, s_rddu = 0.0, s_rddv = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        bool ramp;
        const double fcim = ddamp_fcim_val(l0, freerun, pdtop, sg1, sg2, &ramp);
        const double denom = (double)dsg2[l0] * apdc + (double)pdsg1[l0];
        const double rdpd = fcim / denom;
        const size_t p = IDX3(a, b, l0, IM, JM);
        const double gu = g_u[p], gv = g_v[p];
        s_rddu += gu;
        s_rddv += gv;
        const double du = (double)div[IDX3(a + 1, b, l0, IM, JM)] + (double)div[IDX3(a + 1, b + 1, l0, IM, JM)]
                        - (double)div[IDX3(a,     b, l0, IM, JM)] - (double)div[IDX3(a,     b + 1, l0, IM, JM)];
        const double dv = (double)div[IDX3(a,     b + 1, l0, IM, JM)] + (double)div[IDX3(a + 1, b + 1, l0, IM, JM)]
                        - (double)div[IDX3(a,     b,     l0, IM, JM)] - (double)div[IDX3(a + 1, b,     l0, IM, JM)];
        const double g_rdpd = gu * du * dud + gv * dv * (double)dvd;
        const double g_denom = -g_rdpd * rdpd / denom;
        s_apd += g_denom * (double)dsg2[l0];
    }
    adj_apd[c2]  += s_apd;
    adj_rddu[c2] += s_rddu;
    adj_rddv[c2] += s_rddv;
}

extern "C" __global__ void ddamp_uv_adj_1d(
    const int IM, const int JM, const int LM, const int freerun,
    const float pdtop, const float dvd,
    const float* __restrict__ sg1, const float* __restrict__ sg2,
    const float* __restrict__ dsg2, const float* __restrict__ pdsg1,
    const float* __restrict__ ddmpu, const float* __restrict__ apd, const float* __restrict__ div,
    const double* __restrict__ g_u, const double* __restrict__ g_v,
    double* __restrict__ adj_sg1, double* __restrict__ adj_sg2,
    double* __restrict__ adj_dsg2, double* __restrict__ adj_pdsg1, double* __restrict__ adj_ddmpu)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < LM) {
        const int l0 = tid;
        bool ramp;
        const double fcim = ddamp_fcim_val(l0, freerun, pdtop, sg1, sg2, &ramp);
        const double fint = (double)((1.0f - DDAMP_DFAC) / DDAMP_DPB);
        double s_dsg2 = 0.0, s_pdsg1 = 0.0, s_fcim = 0.0;
        for (int b = 1; b <= JM - 3; ++b) {
            const double dud = (double)ddmpu[b];
            for (int a = 1; a <= IM - 3; ++a) {
                const size_t c2 = IDX2(a, b, IM);
                const size_t p  = IDX3(a, b, l0, IM, JM);
                const double apdc = (double)apd[c2];
                const double denom = (double)dsg2[l0] * apdc + (double)pdsg1[l0];
                const double rdpd = fcim / denom;
                const double du = (double)div[IDX3(a + 1, b, l0, IM, JM)] + (double)div[IDX3(a + 1, b + 1, l0, IM, JM)]
                                - (double)div[IDX3(a,     b, l0, IM, JM)] - (double)div[IDX3(a,     b + 1, l0, IM, JM)];
                const double dv = (double)div[IDX3(a,     b + 1, l0, IM, JM)] + (double)div[IDX3(a + 1, b + 1, l0, IM, JM)]
                                - (double)div[IDX3(a,     b,     l0, IM, JM)] - (double)div[IDX3(a + 1, b,     l0, IM, JM)];
                const double g_rdpd = g_u[p] * du * dud + g_v[p] * dv * (double)dvd;
                const double g_denom = -g_rdpd * rdpd / denom;
                s_dsg2  += g_denom * apdc;
                s_pdsg1 += g_denom;
                s_fcim  += g_rdpd / denom;
            }
        }
        adj_dsg2[l0]  += s_dsg2;
        adj_pdsg1[l0] += s_pdsg1;
        if (ramp) {
            const double g_dpl = s_fcim * fint;
            adj_sg1[l0 + 1] += g_dpl * (double)pdtop;
            adj_sg2[l0 + 1] += g_dpl * 10000.0;
        }
    }

    if (tid >= LM && tid < LM + JM) {
        const int b = tid - LM;
        if (b >= 1 && b <= JM - 3) {
            double s_dud = 0.0;
            for (int l0 = 0; l0 < LM; ++l0) {
                bool ramp;
                const double fcim = ddamp_fcim_val(l0, freerun, pdtop, sg1, sg2, &ramp);
                for (int a = 1; a <= IM - 3; ++a) {
                    const size_t c2 = IDX2(a, b, IM);
                    const size_t p  = IDX3(a, b, l0, IM, JM);
                    const double denom = (double)dsg2[l0] * (double)apd[c2] + (double)pdsg1[l0];
                    const double rdpd = fcim / denom;
                    const double du = (double)div[IDX3(a + 1, b, l0, IM, JM)] + (double)div[IDX3(a + 1, b + 1, l0, IM, JM)]
                                    - (double)div[IDX3(a,     b, l0, IM, JM)] - (double)div[IDX3(a,     b + 1, l0, IM, JM)];
                    s_dud += g_u[p] * du * rdpd;
                }
            }
            adj_ddmpu[b] += s_dud;
        }
    }
}
