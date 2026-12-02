// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family dynamics.
// Derived from the forward kernels in namgpu/kernels/ (bnd_bocoh_blend.cu, bnd_bocoh_update.cu, bnd_bocov_blend.cu, bnd_bocov_update.cu, drv_h_to_v_tend.cu, drv_rdtemp.cu, drv_timing_receipt.cu, drv_tqadjust.cu, drv_update_water.cu, dyn_ddamp_extmode.cu, dyn_dht.cu, dyn_hdiff_apply.cu, dyn_hdiff_coef.cu, dyn_pdtsdt.cu, dyn_pgforce_divcor.cu, dyn_pgforce_geopot.cu, dyn_pgforce_pgf.cu, dyn_pgforce_uvupdate.cu, dyn_updates.cu, dyn_updatet.cu, dyn_updateuv.cu, dyn_vtoa.cu).
// Forward lineage: NOAA/NCEP NAM (NMMB dynamics and boundary code), a US Government work; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// FP64-accumulating reverse-mode CUDA adjoint kernels for:
//   - dyn_pgforce_geopot
//   - dyn_pgforce_pgf
//   - dyn_pgforce_divcor
//   - dyn_pgforce_uvupdate
//   - dyn_updateuv
// no atomicAdd -> bitwise repeatable.

#include "nmmb_common.cuh"

// =============================================================================
// 9. dyn_pgforce_geopot adjoint
// =============================================================================
extern "C" __global__ void dyn_pgforce_geopot_adj_col(
    const float* __restrict__ pd,
    const float* __restrict__ t,
    const float* __restrict__ q,
    const float* __restrict__ cw,
    const float* __restrict__ pint,
    const float* __restrict__ dsg2,
    const float* __restrict__ pdsg1,
    const double* __restrict__ g_rtop,
    const double* __restrict__ g_apel,
    const double* __restrict__ g_fim,
    const double* __restrict__ g_dfi,
    double* __restrict__ adj_fis,
    double* __restrict__ adj_pd,
    double* __restrict__ adj_t,
    double* __restrict__ adj_q,
    double* __restrict__ adj_cw,
    double* __restrict__ adj_pint,
    double* __restrict__ buf_gdp, // [LM, JM, IM]
    const int im, const int jm, const int lm)
{
    COLUMN_IJ(im, jm)
    const size_t c2 = IDX2(i0, j0, im);
    const double pdij = (double)pd[c2];
    const double r_d = (double)NMMB_R_D;
    const double c608 = (double)0.608f;

    double g_filo = 0.0;
    double g_pd_acc = 0.0;

    // Reverse of l0 = lm-1 down to 0 is l0 = 0 up to lm-1
    for (int l0 = 0; l0 < lm; ++l0) {
        const size_t k    = IDX3(i0, j0, l0, im, jm);
        const size_t k_lo = IDX3(i0, j0, l0, im, jm);
        const size_t k_hi = IDX3(i0, j0, l0 + 1, im, jm);

        const double apelp = ((double)pint[k_lo] + (double)pint[k_hi]) * 0.5;
        const double virt  = (double)q[k] * c608 + (1.0 - (double)cw[k]);
        const double tk    = (double)t[k];
        const double dfdp  = virt * tk * r_d / apelp;
        const double dp    = (double)dsg2[l0] * pdij + (double)pdsg1[l0];

        const double gf = g_fim[k];
        const double g_dfip = 0.5 * g_dfi[k] + 0.5 * gf + g_filo;
        g_filo = g_filo + gf;

        const double g_dfdp = g_rtop[k] + g_dfip * dp;
        const double g_dp   = g_dfip * dfdp;

        buf_gdp[k] = g_dp;
        g_pd_acc += g_dp * (double)dsg2[l0];

        adj_t[k]  += g_dfdp * virt * r_d / apelp;
        adj_q[k]  += g_dfdp * c608 * tk * r_d / apelp;
        adj_cw[k] += -g_dfdp * tk * r_d / apelp;

        const double g_apelp = g_apel[k] - g_dfdp * dfdp / apelp;
        adj_pint[k_lo] += 0.5 * g_apelp;
        adj_pint[k_hi] += 0.5 * g_apelp;
    }
    adj_fis[c2] += g_filo;
    adj_pd[c2]  += g_pd_acc;
}

extern "C" __global__ void dyn_pgforce_geopot_adj_1d(
    const float* __restrict__ pd,
    const double* __restrict__ buf_gdp,
    double* __restrict__ adj_dsg2,
    double* __restrict__ adj_pdsg1,
    const int im, const int jm, const int lm)
{
    const int l0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (l0 >= lm) return;
    double s_dsg2 = 0.0, s_pdsg1 = 0.0;
    for (int j0 = 0; j0 < jm; ++j0) {
        for (int i0 = 0; i0 < im; ++i0) {
            const double gdp = buf_gdp[IDX3(i0, j0, l0, im, jm)];
            s_dsg2  += gdp * (double)pd[IDX2(i0, j0, im)];
            s_pdsg1 += gdp;
        }
    }
    adj_dsg2[l0]  += s_dsg2;
    adj_pdsg1[l0] += s_pdsg1;
}

// =============================================================================
// 10. dyn_pgforce_pgf adjoint (gather-based, no atomicAdd)
// =============================================================================
extern "C" __global__ void dyn_pgforce_pgf_adj_3d(
    const float* __restrict__ PINT,
    const float* __restrict__ FIM_3D,
    const float* __restrict__ APEL_3D,
    const float* __restrict__ DFI_3D,
    const double* __restrict__ g_PCX,  const double* __restrict__ g_PCY,
    const double* __restrict__ g_PCNE, const double* __restrict__ g_PCNW,
    const double* __restrict__ g_PGX,  const double* __restrict__ g_PGY,
    const double* __restrict__ g_PGNE, const double* __restrict__ g_PGNW,
    double* __restrict__ adj_FIM,
    double* __restrict__ adj_APEL,
    double* __restrict__ adj_DFI,
    int IM, int JM, int LM)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);

#define PI3(ii, jj, ll) ((double)PINT[IDX3((ii), (jj), (ll), IM, JM)])
#define FI(ii, jj)      ((double)FIM_3D[IDX3((ii), (jj), l0, IM, JM)])
#define AP(ii, jj)      ((double)APEL_3D[IDX3((ii), (jj), l0, IM, JM)])
#define DF(ii, jj)      ((double)DFI_3D[IDX3((ii), (jj), l0, IM, JM)])
#define G(arr, ii, jj)  (arr[IDX3((ii), (jj), l0, IM, JM)])

    double gfi = 0.0, gap = 0.0, gdf = 0.0;

    // ---- x terms: cell (a, b) active for a >= 1 ----
    // (a, b) = (i0, j0): reads FI(i0,j0) [+], DF(i0,j0) [+], AP(i0,j0) [+]
    if (i0 >= 1) {
        const double dp = (PI3(i0, j0, l0 + 1) + PI3(i0 - 1, j0, l0 + 1)
                         - PI3(i0, j0, l0)     - PI3(i0 - 1, j0, l0)) * 0.5;
        const double gpg = G(g_PGX, i0, j0);
        const double gpc = G(g_PCX, i0, j0) + gpg;
        gfi += gpg * dp;
        gdf += gpc * (AP(i0, j0) - AP(i0 - 1, j0));
        gap += gpc * (DF(i0 - 1, j0) + DF(i0, j0));
    }
    // (a, b) = (i0+1, j0): reads FI(i0,j0) [-], DF(i0,j0) [+], AP(i0,j0) [-]
    if (i0 + 1 < IM) {
        const double dp = (PI3(i0 + 1, j0, l0 + 1) + PI3(i0, j0, l0 + 1)
                         - PI3(i0 + 1, j0, l0)     - PI3(i0, j0, l0)) * 0.5;
        const double gpg = G(g_PGX, i0 + 1, j0);
        const double gpc = G(g_PCX, i0 + 1, j0) + gpg;
        gfi -= gpg * dp;
        gdf += gpc * (AP(i0 + 1, j0) - AP(i0, j0));
        gap -= gpc * (DF(i0, j0) + DF(i0 + 1, j0));
    }

    // ---- y terms: cell (a, b) active for b >= 1 ----
    if (j0 >= 1) {
        const double dp = (PI3(i0, j0, l0 + 1) + PI3(i0, j0 - 1, l0 + 1)
                         - PI3(i0, j0, l0)     - PI3(i0, j0 - 1, l0)) * 0.5;
        const double gpg = G(g_PGY, i0, j0);
        const double gpc = G(g_PCY, i0, j0) + gpg;
        gfi += gpg * dp;
        gdf += gpc * (AP(i0, j0) - AP(i0, j0 - 1));
        gap += gpc * (DF(i0, j0 - 1) + DF(i0, j0));
    }
    if (j0 + 1 < JM) {
        const double dp = (PI3(i0, j0 + 1, l0 + 1) + PI3(i0, j0, l0 + 1)
                         - PI3(i0, j0 + 1, l0)     - PI3(i0, j0, l0)) * 0.5;
        const double gpg = G(g_PGY, i0, j0 + 1);
        const double gpc = G(g_PCY, i0, j0 + 1) + gpg;
        gfi -= gpg * dp;
        gdf += gpc * (AP(i0, j0 + 1) - AP(i0, j0));
        gap -= gpc * (DF(i0, j0) + DF(i0, j0 + 1));
    }

    // ---- ne terms: cell (a, b) active for a >= 1 && b >= 1 ----
    if (i0 >= 1 && j0 >= 1) {
        const double dp = (PI3(i0 - 1, j0 - 1, l0 + 1) + PI3(i0, j0, l0 + 1)
                         - PI3(i0 - 1, j0 - 1, l0)     - PI3(i0, j0, l0)) * 0.5;
        const double gpg = G(g_PGNE, i0, j0);
        const double gpc = G(g_PCNE, i0, j0) + gpg;
        gfi += gpg * dp;
        gdf += gpc * (AP(i0, j0) - AP(i0 - 1, j0 - 1));
        gap += gpc * (DF(i0 - 1, j0 - 1) + DF(i0, j0));
    }
    if (i0 + 1 < IM && j0 + 1 < JM) {
        const double dp = (PI3(i0, j0, l0 + 1) + PI3(i0 + 1, j0 + 1, l0 + 1)
                         - PI3(i0, j0, l0)     - PI3(i0 + 1, j0 + 1, l0)) * 0.5;
        const double gpg = G(g_PGNE, i0 + 1, j0 + 1);
        const double gpc = G(g_PCNE, i0 + 1, j0 + 1) + gpg;
        gfi -= gpg * dp;
        gdf += gpc * (AP(i0 + 1, j0 + 1) - AP(i0, j0));
        gap -= gpc * (DF(i0, j0) + DF(i0 + 1, j0 + 1));
    }

    // ---- nw terms: cell (a, b) active for a >= 1 && b >= 1 ----
    // (a, b) = (i0+1, j0): reads FI(i0, j0) [+], DF(i0, j0) [+], AP(i0, j0) [+]
    if (i0 + 1 < IM && j0 >= 1) {
        const double dp = (PI3(i0, j0, l0 + 1) + PI3(i0 + 1, j0 - 1, l0 + 1)
                         - PI3(i0, j0, l0)     - PI3(i0 + 1, j0 - 1, l0)) * 0.5;
        const double gpg = G(g_PGNW, i0 + 1, j0);
        const double gpc = G(g_PCNW, i0 + 1, j0) + gpg;
        gfi += gpg * dp;
        gdf += gpc * (AP(i0, j0) - AP(i0 + 1, j0 - 1));
        gap += gpc * (DF(i0 + 1, j0 - 1) + DF(i0, j0));
    }
    // (a, b) = (i0, j0+1): reads FI(i0, j0) [-], DF(i0, j0) [+], AP(i0, j0) [-]
    if (i0 >= 1 && j0 + 1 < JM) {
        const double dp = (PI3(i0 - 1, j0 + 1, l0 + 1) + PI3(i0, j0, l0 + 1)
                         - PI3(i0 - 1, j0 + 1, l0)     - PI3(i0, j0, l0)) * 0.5;
        const double gpg = G(g_PGNW, i0, j0 + 1);
        const double gpc = G(g_PCNW, i0, j0 + 1) + gpg;
        gfi -= gpg * dp;
        gdf += gpc * (AP(i0 - 1, j0 + 1) - AP(i0, j0));
        gap -= gpc * (DF(i0, j0) + DF(i0 - 1, j0 + 1));
    }

    adj_FIM[c]  += gfi;
    adj_APEL[c] += gap;
    adj_DFI[c]  += gdf;

#undef PI3
#undef FI
#undef AP
#undef DF
#undef G
}

extern "C" __global__ void dyn_pgforce_pgf_adj_pint(
    const float* __restrict__ FIM_3D,
    const double* __restrict__ g_PGX,  const double* __restrict__ g_PGY,
    const double* __restrict__ g_PGNE, const double* __restrict__ g_PGNW,
    double* __restrict__ adj_PINT,
    int IM, int JM, int LM)
{
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    const int lp = blockIdx.z; // 0..LM
    if (i0 >= IM || j0 >= JM || lp > LM) return;

    auto layer_contrib = [&](int l0) -> double {
#define FI(ii, jj)     ((double)FIM_3D[IDX3((ii), (jj), l0, IM, JM)])
#define G(arr, ii, jj) (arr[IDX3((ii), (jj), l0, IM, JM)])
        double s = 0.0;
        if (i0 >= 1)                    s += G(g_PGX,  i0,     j0)     * (FI(i0,     j0)     - FI(i0 - 1, j0));
        if (i0 + 1 < IM)                s += G(g_PGX,  i0 + 1, j0)     * (FI(i0 + 1, j0)     - FI(i0,     j0));
        if (j0 >= 1)                    s += G(g_PGY,  i0,     j0)     * (FI(i0,     j0)     - FI(i0,     j0 - 1));
        if (j0 + 1 < JM)                s += G(g_PGY,  i0,     j0 + 1) * (FI(i0,     j0 + 1) - FI(i0,     j0));
        if (i0 >= 1 && j0 >= 1)         s += G(g_PGNE, i0,     j0)     * (FI(i0,     j0)     - FI(i0 - 1, j0 - 1));
        if (i0 + 1 < IM && j0 + 1 < JM) s += G(g_PGNE, i0 + 1, j0 + 1) * (FI(i0 + 1, j0 + 1) - FI(i0,     j0));
        if (i0 + 1 < IM && j0 >= 1)     s += G(g_PGNW, i0 + 1, j0)     * (FI(i0,     j0)     - FI(i0 + 1, j0 - 1));
        if (i0 >= 1 && j0 + 1 < JM)     s += G(g_PGNW, i0,     j0 + 1) * (FI(i0 - 1, j0 + 1) - FI(i0,     j0));
        return s * 0.5;
#undef FI
#undef G
    };

    double gp = 0.0;
    if (lp < LM)  gp -= layer_contrib(lp);
    if (lp >= 1)  gp += layer_contrib(lp - 1);
    adj_PINT[IDX3(i0, j0, lp, IM, JM)] += gp;
}

extern "C" __global__ void dyn_pgforce_pgf_zero_out(
    double* __restrict__ adj_PCX,  double* __restrict__ adj_PCY,
    double* __restrict__ adj_PCNE, double* __restrict__ adj_PCNW,
    double* __restrict__ adj_PGX,  double* __restrict__ adj_PGY,
    double* __restrict__ adj_PGNE, double* __restrict__ adj_PGNW,
    int IM, int JM, int LM)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);
    if (i0 >= 1) { adj_PCX[c] = 0.0; adj_PGX[c] = 0.0; }
    if (j0 >= 1) { adj_PCY[c] = 0.0; adj_PGY[c] = 0.0; }
    if (i0 >= 1 && j0 >= 1) {
        adj_PCNE[c] = 0.0; adj_PCNW[c] = 0.0;
        adj_PGNE[c] = 0.0; adj_PGNW[c] = 0.0;
    }
}

// =============================================================================
// 11. dyn_pgforce_divcor adjoint
// =============================================================================
#define DLC_IDS    0
#define DLC_IDE    1
#define DLC_JDS    2
#define DLC_JDE    3
#define DLC_ITS    4
#define DLC_ITE    5
#define DLC_JTS    6
#define DLC_JTE    7
#define DLC_ITS_B1 8
#define DLC_ITE_B1 9
#define DLC_ITS_B2 10
#define DLC_ITE_B2 11
#define DLC_JTS_B2 14
#define DLC_JTE_B2 15
#define DIVCOR_JW  1

struct DivcorWeights {
    bool writes;
    double px00, px10, py00, py01, pne00, pne11, pnw01, pnw10;
};

__device__ __forceinline__ DivcorWeights divcor_classify(
    int i, int jl, const int* __restrict__ LIM,
    int IM, int JM, int GLOBAL, int JOFF, int JMG)
{
    DivcorWeights w = {false, 0, 0, 0, 0, 0, 0, 0, 0};
    if (i < 1 || i > IM || jl < 1 || jl > JM) return w;
    const int j = jl + JOFF;
    if (NMMB_SLAB_EDGE(jl - 1, JM, j - 1, JMG, 1)) return w;

    const int ids = LIM[DLC_IDS],  ide = LIM[DLC_IDE];
    const int jds = LIM[DLC_JDS],  jde = LIM[DLC_JDE];
    const int its = LIM[DLC_ITS],  ite = LIM[DLC_ITE];
    const int jts = LIM[DLC_JTS],  jte = LIM[DLC_JTE];
    const int its_b1 = LIM[DLC_ITS_B1], ite_b1 = LIM[DLC_ITE_B1];
    const int its_b2 = LIM[DLC_ITS_B2], ite_b2 = LIM[DLC_ITE_B2];
    const int jts_b2 = LIM[DLC_JTS_B2], jte_b2 = LIM[DLC_JTE_B2];
    const bool s_bdy = (jts == jds), n_bdy = (jte == jde);
    const bool w_bdy = (its == ids), e_bdy = (ite == ide);
    const bool in_tile = (i >= its && i <= ite && j >= jts && j <= jte);

    if (GLOBAL) {
        const bool zero_lo = (j >= jds && j <= jds - 1 + DIVCOR_JW);
        const bool zero_hi = (j >= jde - DIVCOR_JW + 1 && j <= jde);
        if (in_tile && (zero_lo || zero_hi)) {
            w = {true, 0, 0, 0, 0, 0, 0, 0, 0};
        }
        const bool i_ok = (i >= its_b1 && i <= ite_b1);
        const int jcl = jds + DIVCOR_JW;
        const int jch = jde - DIVCOR_JW;
        if (i_ok && j == jcl && jts <= jcl && jcl <= jte) {
            w = {true, -1.0, 1.0, 0.0, 1.0, 0.0, -0.5, -0.5, 0.0};
        } else if (i_ok && j == jch && jts <= jch && jch <= jte) {
            w = {true, -1.0, 1.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.5};
        } else if (i_ok && j >= jcl + 1 && j <= jch - 1 && jts <= j && j <= jte) {
            w = {true, -1.0, 1.0, -1.0, 1.0, 0.5, -0.5, -0.5, 0.5};
        }
    } else {
        const int ip_w = ids + 1, ip_e = ide - 1;
        const int jp_s = jds + 1, jp_n = jde - 1;
        if (s_bdy && j == jp_s && jts <= jp_s && jp_s <= jte && i >= its_b2 && i <= ite_b2) {
            w = {true, -1.0, 1.0, 0.0, 1.0, 0.0, -0.5, -0.5, 0.0};
        }
        if (n_bdy && j == jp_n && jts <= jp_n && jp_n <= jte && i >= its_b2 && i <= ite_b2) {
            w = {true, -1.0, 1.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.5};
        }
        if (w_bdy && i == ip_w && its <= ip_w && ip_w <= ite && j >= jts_b2 && j <= jte_b2) {
            w = {true, 0.0, 1.0, -1.0, 1.0, 0.0, -0.5, 0.0, 0.5};
        }
        if (e_bdy && i == ip_e && its <= ip_e && ip_e <= ite && j >= jts_b2 && j <= jte_b2) {
            w = {true, -1.0, 0.0, -1.0, 1.0, 0.5, 0.0, -0.5, 0.0};
        }
        if (s_bdy && w_bdy && i == ip_w && j == jp_s && in_tile) {
            w = {true, 0.0, 1.0, 0.0, 1.0, 0.0, -0.5, 0.0, 0.0};
        }
        if (s_bdy && e_bdy && i == ip_e && j == jp_s && in_tile) {
            w = {true, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.5, 0.0};
        }
        if (n_bdy && w_bdy && i == ip_w && j == jp_n && in_tile) {
            w = {true, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.5};
        }
        if (n_bdy && e_bdy && i == ip_e && j == jp_n && in_tile) {
            w = {true, -1.0, 0.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0};
        }
        if (i >= its_b2 && i <= ite_b2 && j >= jts_b2 && j <= jte_b2) {
            w = {true, -1.0, 1.0, -1.0, 1.0, 0.5, -0.5, -0.5, 0.5};
        }
    }
    return w;
}

extern "C" __global__ void dyn_pgforce_divcor_adj_3d(
    const int* __restrict__ LIM,
    const float* __restrict__ WPDAR,
    const double* __restrict__ g_DIV,
    double* __restrict__ adj_PGX,
    double* __restrict__ adj_PGY,
    double* __restrict__ adj_PGNE,
    double* __restrict__ adj_PGNW,
    double* __restrict__ adj_DIV,
    int IM, int JM, int LM, int GLOBAL, int JOFF, int JMG)
{
    const int i  = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int jl = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int l0 = blockIdx.z;
    if (i > IM || jl > JM || l0 >= LM) return;
    const size_t c = IDX3(i - 1, jl - 1, l0, IM, JM);

    const DivcorWeights w00 = divcor_classify(i,     jl,     LIM, IM, JM, GLOBAL, JOFF, JMG);
    const DivcorWeights wm0 = divcor_classify(i - 1, jl,     LIM, IM, JM, GLOBAL, JOFF, JMG);
    const DivcorWeights w0m = divcor_classify(i,     jl - 1, LIM, IM, JM, GLOBAL, JOFF, JMG);
    const DivcorWeights wmm = divcor_classify(i - 1, jl - 1, LIM, IM, JM, GLOBAL, JOFF, JMG);

    auto gw = [&](int ii, int jjl) -> double {
        return g_DIV[IDX3(ii - 1, jjl - 1, l0, IM, JM)] * (double)WPDAR[jjl - 1];
    };

    double gpx = 0.0, gpy = 0.0, gpne = 0.0, gpnw = 0.0;
    if (w00.writes) {
        const double v = gw(i, jl);
        gpx  += w00.px00  * v;
        gpy  += w00.py00  * v;
        gpne += w00.pne00 * v;
    }
    if (wm0.writes) {
        const double v = gw(i - 1, jl);
        gpx  += wm0.px10  * v;
        gpnw += wm0.pnw10 * v;
    }
    if (w0m.writes) {
        const double v = gw(i, jl - 1);
        gpy  += w0m.py01  * v;
        gpnw += w0m.pnw01 * v;
    }
    if (wmm.writes) {
        const double v = gw(i - 1, jl - 1);
        gpne += wmm.pne11 * v;
    }

    adj_PGX[c]  += gpx;
    adj_PGY[c]  += gpy;
    adj_PGNE[c] += gpne;
    adj_PGNW[c] += gpnw;
    if (w00.writes) adj_DIV[c] = 0.0;
}

extern "C" __global__ void dyn_pgforce_divcor_adj_wpdar(
    const int* __restrict__ LIM,
    const float* __restrict__ PGX_3D,
    const float* __restrict__ PGY_3D,
    const float* __restrict__ PGNE_3D,
    const float* __restrict__ PGNW_3D,
    const double* __restrict__ g_DIV,
    double* __restrict__ adj_WPDAR,
    int IM, int JM, int LM, int GLOBAL, int JOFF, int JMG)
{
    const int jl = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (jl > JM) return;
    double s = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        for (int i = 1; i <= IM; ++i) {
            const DivcorWeights w = divcor_classify(i, jl, LIM, IM, JM, GLOBAL, JOFF, JMG);
            if (!w.writes) continue;
            double expr = 0.0;
            if (w.px00  != 0.0) expr += w.px00  * (double)PGX_3D [IDX3(i - 1, jl - 1, l0, IM, JM)];
            if (w.px10  != 0.0) expr += w.px10  * (double)PGX_3D [IDX3(i,     jl - 1, l0, IM, JM)];
            if (w.py00  != 0.0) expr += w.py00  * (double)PGY_3D [IDX3(i - 1, jl - 1, l0, IM, JM)];
            if (w.py01  != 0.0) expr += w.py01  * (double)PGY_3D [IDX3(i - 1, jl,     l0, IM, JM)];
            if (w.pne00 != 0.0) expr += w.pne00 * (double)PGNE_3D[IDX3(i - 1, jl - 1, l0, IM, JM)];
            if (w.pne11 != 0.0) expr += w.pne11 * (double)PGNE_3D[IDX3(i,     jl,     l0, IM, JM)];
            if (w.pnw01 != 0.0) expr += w.pnw01 * (double)PGNW_3D[IDX3(i - 1, jl,     l0, IM, JM)];
            if (w.pnw10 != 0.0) expr += w.pnw10 * (double)PGNW_3D[IDX3(i,     jl - 1, l0, IM, JM)];
            s += g_DIV[IDX3(i - 1, jl - 1, l0, IM, JM)] * expr;
        }
    }
    adj_WPDAR[jl - 1] += s;
}

// =============================================================================
// 12. dyn_pgforce_uvupdate adjoint
// =============================================================================
extern "C" __global__ void dyn_pgforce_uvupdate_zero(
    double* __restrict__ adj_TCU, double* __restrict__ adj_TCV,
    int IM, int JM, int LM)
{
    POINT_IJL
    if (i0 < 1 || i0 > IM - 3 || j0 < 1 || j0 > JM - 3 || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);
    adj_TCU[c] = 0.0;
    adj_TCV[c] = 0.0;
}

__device__ __forceinline__ void uvupd_cell(
    int a, int b, int l0, int IM, int JM,
    const float* PD, const float* RDXV, const float* DSG2, const float* PDSG1,
    const double* g_TCU, const double* g_TCV,
    float RDYV, float DT,
    double* g_su_o, double* g_sv_o, double* rpdp_o, double* denom_o, double* apd_o)
{
    const double apd = ((double)PD[IDX2(a, b, IM)] + (double)PD[IDX2(a + 1, b, IM)]
                      + (double)PD[IDX2(a, b + 1, IM)] + (double)PD[IDX2(a + 1, b + 1, IM)]) * 0.25;
    const double denom = (double)DSG2[l0] * apd + (double)PDSG1[l0];
    const double rpdp = (double)0.3333333333f / denom;
    const double rdu = (double)RDXV[b] * (double)DT;
    const double rdv = (double)RDYV * (double)DT;
    const size_t c = IDX3(a, b, l0, IM, JM);
    *g_su_o = -g_TCU[c] * rdu * rpdp;
    *g_sv_o = -g_TCV[c] * rdv * rpdp;
    *rpdp_o = rpdp;
    *denom_o = denom;
    *apd_o = apd;
}

extern "C" __global__ void dyn_pgforce_uvupdate_adj_3d(
    const float* __restrict__ PD, const float* __restrict__ RDXV,
    const float* __restrict__ DSG2, const float* __restrict__ PDSG1,
    const double* __restrict__ g_TCU, const double* __restrict__ g_TCV,
    double* __restrict__ adj_PGX, double* __restrict__ adj_PGY,
    double* __restrict__ adj_PGNE, double* __restrict__ adj_PGNW,
    float RDYV, float DT, int IM, int JM, int LM)
{
    POINT_IJL
    if (i0 >= IM || j0 >= JM || l0 >= LM) return;
    const size_t c = IDX3(i0, j0, l0, IM, JM);

    auto active = [&](int a, int b) { return a >= 1 && a <= IM - 3 && b >= 1 && b <= JM - 3; };
    double gpx = 0.0, gpy = 0.0, gpne = 0.0, gpnw = 0.0;
    double gsu, gsv, rpdp, denom, apd;

    if (active(i0 - 1, j0)) {
        uvupd_cell(i0 - 1, j0, l0, IM, JM, PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV, RDYV, DT, &gsu, &gsv, &rpdp, &denom, &apd);
        gpx += gsu;
    }
    if (active(i0, j0 - 1)) {
        uvupd_cell(i0, j0 - 1, l0, IM, JM, PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV, RDYV, DT, &gsu, &gsv, &rpdp, &denom, &apd);
        gpy += gsv;
    }
    if (active(i0 - 1, j0 - 1)) {
        uvupd_cell(i0 - 1, j0 - 1, l0, IM, JM, PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV, RDYV, DT, &gsu, &gsv, &rpdp, &denom, &apd);
        gpx  += gsu;
        gpy  += gsv;
        gpne += 0.5 * (gsu + gsv);
        gpnw += 0.5 * (-gsu + gsv);
    }

    adj_PGX[c]  += gpx;
    adj_PGY[c]  += gpy;
    adj_PGNE[c] += gpne;
    adj_PGNW[c] += gpnw;
}

__device__ __forceinline__ void uvupd_denom_grad(
    int a, int b, int l0, int IM, int JM,
    const float* PGX, const float* PGY, const float* PGNE, const float* PGNW,
    const float* PD, const float* RDXV, const float* DSG2, const float* PDSG1,
    const double* g_TCU, const double* g_TCV,
    float RDYV, float DT,
    double* g_denom_o, double* apd_o, double* g_rdxv_o)
{
    const double apd = ((double)PD[IDX2(a, b, IM)] + (double)PD[IDX2(a + 1, b, IM)]
                      + (double)PD[IDX2(a, b + 1, IM)] + (double)PD[IDX2(a + 1, b + 1, IM)]) * 0.25;
    const double denom = (double)DSG2[l0] * apd + (double)PDSG1[l0];
    const double rpdp = (double)0.3333333333f / denom;
    const double rdu = (double)RDXV[b] * (double)DT;
    const double rdv = (double)RDYV * (double)DT;
    const size_t c    = IDX3(a,     b,     l0, IM, JM);
    const size_t cxp  = IDX3(a + 1, b,     l0, IM, JM);
    const size_t cxpy = IDX3(a + 1, b + 1, l0, IM, JM);
    const size_t cyp  = IDX3(a,     b + 1, l0, IM, JM);
    const double su = ((double)PGX[cxp] + (double)PGX[cxpy]) + ((double)PGNE[cxpy] - (double)PGNW[cxpy]) * 0.5;
    const double sv = ((double)PGY[cyp] + (double)PGY[cxpy]) + ((double)PGNE[cxpy] + (double)PGNW[cxpy]) * 0.5;
    const double gu = g_TCU[c], gv = g_TCV[c];
    const double g_rpdp = -gu * su * rdu - gv * sv * rdv;
    *g_denom_o = -g_rpdp * rpdp / denom;
    *apd_o = apd;
    *g_rdxv_o = -gu * su * rpdp * (double)DT;
}

extern "C" __global__ void dyn_pgforce_uvupdate_adj_pd(
    const float* __restrict__ PGX, const float* __restrict__ PGY,
    const float* __restrict__ PGNE, const float* __restrict__ PGNW,
    const float* __restrict__ PD, const float* __restrict__ RDXV,
    const float* __restrict__ DSG2, const float* __restrict__ PDSG1,
    const double* __restrict__ g_TCU, const double* __restrict__ g_TCV,
    double* __restrict__ adj_PD,
    float RDYV, float DT, int IM, int JM, int LM)
{
    const int I = blockIdx.x * blockDim.x + threadIdx.x;
    const int J = blockIdx.y * blockDim.y + threadIdx.y;
    if (I >= IM || J >= JM) return;
    double gpd = 0.0;
    for (int l0 = 0; l0 < LM; ++l0) {
        const double dsg = (double)DSG2[l0];
        for (int da = 0; da <= 1; ++da) {
            for (int db = 0; db <= 1; ++db) {
                const int a = I - da, b = J - db;
                if (a < 1 || a > IM - 3 || b < 1 || b > JM - 3) continue;
                double gd, apd, grdxv;
                uvupd_denom_grad(a, b, l0, IM, JM, PGX, PGY, PGNE, PGNW, PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV, RDYV, DT, &gd, &apd, &grdxv);
                gpd += 0.25 * gd * dsg;
            }
        }
    }
    adj_PD[IDX2(I, J, IM)] += gpd;
}

extern "C" __global__ void dyn_pgforce_uvupdate_adj_1d(
    const float* __restrict__ PGX, const float* __restrict__ PGY,
    const float* __restrict__ PGNE, const float* __restrict__ PGNW,
    const float* __restrict__ PD, const float* __restrict__ RDXV,
    const float* __restrict__ DSG2, const float* __restrict__ PDSG1,
    const double* __restrict__ g_TCU, const double* __restrict__ g_TCV,
    double* __restrict__ adj_RDXV, double* __restrict__ adj_DSG2, double* __restrict__ adj_PDSG1,
    float RDYV, float DT, int IM, int JM, int LM)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < LM) {
        const int l0 = tid;
        double s_dsg2 = 0.0, s_pdsg1 = 0.0;
        for (int b = 1; b <= JM - 3; ++b) {
            for (int a = 1; a <= IM - 3; ++a) {
                double gd, apd, grdxv;
                uvupd_denom_grad(a, b, l0, IM, JM, PGX, PGY, PGNE, PGNW, PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV, RDYV, DT, &gd, &apd, &grdxv);
                s_dsg2  += gd * apd;
                s_pdsg1 += gd;
            }
        }
        adj_DSG2[l0]  += s_dsg2;
        adj_PDSG1[l0] += s_pdsg1;
    }
    if (tid >= LM && tid < LM + JM) {
        const int b = tid - LM;
        if (b >= 1 && b <= JM - 3) {
            double s_rdxv = 0.0;
            for (int l0 = 0; l0 < LM; ++l0) {
                for (int a = 1; a <= IM - 3; ++a) {
                    double gd, apd, grdxv;
                    uvupd_denom_grad(a, b, l0, IM, JM, PGX, PGY, PGNE, PGNW, PD, RDXV, DSG2, PDSG1, g_TCU, g_TCV, RDYV, DT, &gd, &apd, &grdxv);
                    s_rdxv += grdxv;
                }
            }
            adj_RDXV[b] += s_rdxv;
        }
    }
}

// =============================================================================
// 13. dyn_updateuv adjoint
// =============================================================================
extern "C" __global__ void dyn_updateuv_adj(
    const int lm, const int im, const int jm,
    const float* __restrict__ u_old, const float* __restrict__ v_old,
    const float* __restrict__ tcu_old, const float* __restrict__ tcv_old,
    const double* __restrict__ g_u_in, const double* __restrict__ g_v_in,
    double* __restrict__ adj_u, double* __restrict__ adj_v,
    double* __restrict__ adj_tcu, double* __restrict__ adj_tcv)
{
    POINT_IJL
    if (i0 >= im || j0 >= jm || l0 >= lm) return;
    if (i0 < 1 || i0 > im - 3 || j0 < 1 || j0 > jm - 3) return;
    const size_t ix = IDX3(i0, j0, l0, im, jm);
    const float cflfc_f = 1.0f / (140.0f * 140.0f);
    const float uu_f = u_old[ix] + tcu_old[ix];
    const float vv_f = v_old[ix] + tcv_old[ix];
    const float cflc_f = (uu_f * uu_f + vv_f * vv_f) * cflfc_f;

    const double gu = g_u_in[ix];
    const double gv = g_v_in[ix];
    double g_uu = gu, g_vv = gv;
    if (cflc_f > 1.0f) {
        const double uu = (double)u_old[ix] + (double)tcu_old[ix];
        const double vv = (double)v_old[ix] + (double)tcv_old[ix];
        const double r2 = uu * uu + vv * vv;
        const double cflc = r2 * (double)cflfc_f;
        const double rcflc = sqrt(1.0 / cflc);
        const double dot = (gu * uu + gv * vv) / r2;
        g_uu = rcflc * (gu - dot * uu);
        g_vv = rcflc * (gv - dot * vv);
    }
    adj_u[ix]   = g_uu;
    adj_v[ix]   = g_vv;
    adj_tcu[ix] = g_uu;
    adj_tcv[ix] = g_vv;
}
