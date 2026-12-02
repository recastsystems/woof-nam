// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family radiation.
// Derived from the forward kernels in namgpu/kernels/ (phys_rad_driver.cu, phys_rrtm_radupdate.cu, phys_rrtm_sol_update.cu).
// Forward lineage: RTE+RRTMGP (AER and contributors, BSD-3-Clause) as gpuwm.core.rrtmgp runs it, and the NAM radiation seam of namgpu/physics/rrtmgp; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// Exact Reverse-Mode Adjoint of rrtmgp_gas_optics (rrtmgp_gas_default.cu)
// Handles BOTH LW (is_sw=0) and SW (is_sw=1).
// 1 thread per (col, lay) cell -> no atomics, bitwise deterministic, FP64 accumulation!

#define MAX_GAS_AD   24
#define MAX_FLAV_AD  16
#define MAX_MINOR_AD 72

__device__ __forceinline__ int km_index_ad(
    int jt, int je, int jp, int g, int neta, int npressk, int ngpt) {
    return (((jt * neta + je) * npressk + jp) * ngpt + g);
}

__device__ __forceinline__ int k2_index_ad(
    int jt, int je, int k, int neta, int nk) {
    return ((jt * neta + je) * nk + k);
}

extern "C" __global__ void rrtmgp_gas_optics_adj(
    const float* __restrict__ play, const float* __restrict__ plev,
    const float* __restrict__ tlay, const float* __restrict__ vmr,
    const int* __restrict__ iatm_meta, const int* __restrict__ jt_meta,
    const int* __restrict__ jp_meta,
    const float* __restrict__ ftemp_meta, const float* __restrict__ fpress_meta,
    const float* __restrict__ vmr_ref, const int* __restrict__ flavor,
    const int* __restrict__ gpoint_flavor, const float* __restrict__ kmajor,
    const float* __restrict__ kminor_lower, const float* __restrict__ kminor_upper,
    const int* __restrict__ minor_limits_lower, const int* __restrict__ minor_limits_upper,
    const unsigned char* __restrict__ density_lower, const unsigned char* __restrict__ density_upper,
    const unsigned char* __restrict__ complement_lower, const unsigned char* __restrict__ complement_upper,
    const int* __restrict__ idx_minor_lower, const int* __restrict__ idx_minor_upper,
    const int* __restrict__ idx_scaling_lower, const int* __restrict__ idx_scaling_upper,
    const int* __restrict__ kminor_start_lower, const int* __restrict__ kminor_start_upper,
    const int* __restrict__ minor_gpt_start_lower, const int* __restrict__ minor_gpt_list_lower,
    const int* __restrict__ minor_gpt_start_upper, const int* __restrict__ minor_gpt_list_upper,
    const float* __restrict__ rayleigh,
    // Adjoints
    double* __restrict__ g_play, double* __restrict__ g_dp_out,
    double* __restrict__ g_tlay, double* __restrict__ g_vmr,
    double* __restrict__ g_ftemp, double* __restrict__ g_fpress,
    double* __restrict__ g_tau, double* __restrict__ g_ssa,
    // Dimensions
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta,
    int nk_lower, int nk_upper, int idx_h2o, int is_sw,
    int nminor_lower, int nminor_upper)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncol * nlay) return;
    const int col = cell / nlay;
    const int lay = cell - col * nlay;

    const int npressk = npres + 1;
    const double avogad = 6.02214076e23;
    const double m_dry  = 0.028964;
    const double m_h2o  = 0.018016;
    const double grav   = 9.80665;
    const double tiny3  = 3.0 * 1.17549435e-38;
    const double tiny2  = 2.0 * 1.17549435e-38;

    const double p = (double)play[cell];
    const double t = (double)tlay[cell];
    const float* v = vmr + cell * (ngas + 1);
    const double h2o_vmr = (double)v[idx_h2o];
    const double fact_dry = 1.0 / (1.0 + h2o_vmr);
    const double m_air = (m_dry + m_h2o * h2o_vmr) * fact_dry;
    const double plev_lo = (double)plev[col * (nlay + 1) + lay];
    const double plev_hi = (double)plev[col * (nlay + 1) + lay + 1];
    const double dp_raw = plev_hi - plev_lo;
    const double dp = fabs(dp_raw);
    const double sgn_dp = (dp_raw >= 0.0) ? 1.0 : -1.0;
    const double col_dry = dp * avogad * fact_dry / (10000.0 * m_air * grav);

    const int iatm = iatm_meta[cell];
    const int jt = jt_meta[cell];
    const int jp = jp_meta[cell];
    const double ftemp = (double)ftemp_meta[cell];
    const double fpress = (double)fpress_meta[cell];

    const int nk = (iatm == 0) ? nk_lower : nk_upper;
    const float* kminor = (iatm == 0) ? kminor_lower : kminor_upper;
    const int* limits = (iatm == 0) ? minor_limits_lower : minor_limits_upper;
    const unsigned char* density = (iatm == 0) ? density_lower : density_upper;
    const unsigned char* complement = (iatm == 0) ? complement_lower : complement_upper;
    const int* idx_minor = (iatm == 0) ? idx_minor_lower : idx_minor_upper;
    const int* idx_scaling = (iatm == 0) ? idx_scaling_lower : idx_scaling_upper;
    const int* starts = (iatm == 0) ? kminor_start_lower : kminor_start_upper;
    const int* mstart = (iatm == 0) ? minor_gpt_start_lower : minor_gpt_start_upper;
    const int* mlist = (iatm == 0) ? minor_gpt_list_lower : minor_gpt_list_upper;
    const int nminor = (iatm == 0) ? nminor_lower : nminor_upper;

    // 1. Forward per-cell minor scalings and flavor weights
    double s_scaling[MAX_MINOR_AD];
    double g_scaling[MAX_MINOR_AD];
    for (int mm = 0; mm < nminor; ++mm) {
        const int im = idx_minor[mm];
        double sc = (im == 0) ? col_dry : ((double)v[im] * col_dry);
        if (density[mm]) {
            sc *= 0.01 * p / t;
            const int iscale = idx_scaling[mm];
            if (iscale > 0) {
                const double special = (double)v[iscale] / (1.0 + h2o_vmr);
                sc *= complement[mm] ? (1.0 - special) : special;
            }
        }
        s_scaling[mm] = sc;
        g_scaling[mm] = 0.0;
    }

    double s_cmix[MAX_FLAV_AD * 2];
    double s_fm0[MAX_FLAV_AD * 2];
    double s_fm1[MAX_FLAV_AD * 2];
    int    s_je[MAX_FLAV_AD * 2];
    double g_cmix[MAX_FLAV_AD * 2];
    double g_fm0[MAX_FLAV_AD * 2];
    double g_fm1[MAX_FLAV_AD * 2];

    for (int f = 0; f < nflav * 2; ++f) {
        const int iflav = f / 2;
        const int itemp = f % 2;
        const int gas1 = flavor[iflav * 2];
        const int gas2 = flavor[iflav * 2 + 1];
        const int jtr = jt + itemp;
        const double ref1 = (double)vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr];
        const double ref2 = (double)vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
        const double ratio = ref1 / ref2;
        const double col1 = (gas1 == 0) ? col_dry : ((double)v[gas1] * col_dry);
        const double col2 = (gas2 == 0) ? col_dry : ((double)v[gas2] * col_dry);
        const double cmix_v = col1 + ratio * col2;
        const double eta = (cmix_v > tiny2) ? (col1 / cmix_v) : 0.5;
        const double loceta = eta * (double)(neta - 1);
        const int je_v = min((int)loceta, neta - 2);
        const double feta = loceta - trunc(loceta);
        const double wt = (itemp == 0) ? (1.0 - ftemp) : ftemp;
        s_cmix[f] = cmix_v;
        s_je[f]   = je_v;
        s_fm0[f]  = (1.0 - feta) * wt;
        s_fm1[f]  = feta * wt;
        g_cmix[f] = 0.0;
        g_fm0[f]  = 0.0;
        g_fm1[f]  = 0.0;
    }

    // 2. Reverse loop over g-points
    double acc_fpress = 0.0;
    double acc_col_dry = 0.0;
    double acc_h2o_ray = 0.0;
    bool any_nonzero = false;

    for (int gpt = 0; gpt < ngpt; ++gpt) {
        const int out = cell * ngpt + gpt;
        const double gtau = g_tau[out];
        g_tau[out] = 0.0;
        double gssa = 0.0;
        if (is_sw) {
            gssa = g_ssa[out];
            g_ssa[out] = 0.0;
        }
        if (gtau == 0.0 && gssa == 0.0) continue;
        any_nonzero = true;

        const int iflav = gpoint_flavor[iatm * ngpt + gpt];
        const int f0 = iflav * 2;
        const int f1 = iflav * 2 + 1;
        const int je0 = s_je[f0], je1 = s_je[f1];
        const double fm00 = s_fm0[f0], fm10 = s_fm1[f0];
        const double fm01 = s_fm0[f1], fm11 = s_fm1[f1];

        // Forward major (needed for tau_abs when is_sw && gssa != 0, and for major3 derivative)
        double major3[2];
        double k00[2], k10[2], k01[2], k11[2];
        double tau_abs = 0.0;
        for (int itemp = 0; itemp < 2; ++itemp) {
            const int f = iflav * 2 + itemp;
            const int jtr = jt + itemp;
            const int je = s_je[f];
            const double w00 = (1.0 - fpress) * s_fm0[f];
            const double w10 = (1.0 - fpress) * s_fm1[f];
            const double w01 = fpress * s_fm0[f];
            const double w11 = fpress * s_fm1[f];
            k00[itemp] = (double)kmajor[km_index_ad(jtr, je,     jp,     gpt, neta, npressk, ngpt)];
            k10[itemp] = (double)kmajor[km_index_ad(jtr, je + 1, jp,     gpt, neta, npressk, ngpt)];
            k01[itemp] = (double)kmajor[km_index_ad(jtr, je,     jp + 1, gpt, neta, npressk, ngpt)];
            k11[itemp] = (double)kmajor[km_index_ad(jtr, je + 1, jp + 1, gpt, neta, npressk, ngpt)];
            major3[itemp] = w00 * k00[itemp] + w10 * k10[itemp]
                          + w01 * k01[itemp] + w11 * k11[itemp];
            tau_abs += s_cmix[f] * major3[itemp];
        }

        const int q_beg = mstart[gpt];
        const int q_end = mstart[gpt + 1];
        if (is_sw && gssa != 0.0) {
            for (int q = q_beg; q < q_end; ++q) {
                const int m = mlist[q];
                const int kk = starts[m] + (gpt - limits[m * 2]);
                const double kval =
                    fm00 * (double)kminor[k2_index_ad(jt,     je0,     kk, neta, nk)]
                  + fm10 * (double)kminor[k2_index_ad(jt,     je0 + 1, kk, neta, nk)]
                  + fm01 * (double)kminor[k2_index_ad(jt + 1, je1,     kk, neta, nk)]
                  + fm11 * (double)kminor[k2_index_ad(jt + 1, je1 + 1, kk, neta, nk)];
                tau_abs += s_scaling[m] * kval;
            }
        }

        double g_tau_abs = gtau;
        if (is_sw) {
            const float* kr = rayleigh + iatm * ntemp * neta * ngpt;
            const double r00 = (double)kr[(jt     * neta + je0)     * ngpt + gpt];
            const double r10 = (double)kr[(jt     * neta + je0 + 1) * ngpt + gpt];
            const double r01 = (double)kr[((jt+1) * neta + je1)     * ngpt + gpt];
            const double r11 = (double)kr[((jt+1) * neta + je1 + 1) * ngpt + gpt];
            const double ray_k = fm00 * r00 + fm10 * r10 + fm01 * r01 + fm11 * r11;
            const double tau_ray = ray_k * col_dry * (1.0 + h2o_vmr);
            const double total = tau_abs + tau_ray;
            const double denom = (total > tiny3) ? total : tiny3;
            const double g_total = gtau + ((total > tiny3) ? (-gssa * tau_ray / (denom * denom)) : 0.0);
            const double g_tau_ray = g_total + gssa / denom;
            g_tau_abs = g_total;

            const double g_ray_k = g_tau_ray * col_dry * (1.0 + h2o_vmr);
            acc_col_dry += g_tau_ray * ray_k * (1.0 + h2o_vmr);
            acc_h2o_ray += g_tau_ray * ray_k * col_dry;
            g_fm0[f0] += g_ray_k * r00;
            g_fm1[f0] += g_ray_k * r10;
            g_fm0[f1] += g_ray_k * r01;
            g_fm1[f1] += g_ray_k * r11;
        }

        // Reverse minor gases
        for (int q = q_beg; q < q_end; ++q) {
            const int m = mlist[q];
            const int kk = starts[m] + (gpt - limits[m * 2]);
            const double m00 = (double)kminor[k2_index_ad(jt,     je0,     kk, neta, nk)];
            const double m10 = (double)kminor[k2_index_ad(jt,     je0 + 1, kk, neta, nk)];
            const double m01 = (double)kminor[k2_index_ad(jt + 1, je1,     kk, neta, nk)];
            const double m11 = (double)kminor[k2_index_ad(jt + 1, je1 + 1, kk, neta, nk)];
            const double kval = fm00 * m00 + fm10 * m10 + fm01 * m01 + fm11 * m11;
            g_scaling[m] += g_tau_abs * kval;
            const double g_kv = g_tau_abs * s_scaling[m];
            g_fm0[f0] += g_kv * m00;
            g_fm1[f0] += g_kv * m10;
            g_fm0[f1] += g_kv * m01;
            g_fm1[f1] += g_kv * m11;
        }

        // Reverse major gases
        for (int itemp = 0; itemp < 2; ++itemp) {
            const int f = iflav * 2 + itemp;
            g_cmix[f] += g_tau_abs * major3[itemp];
            const double gm3 = g_tau_abs * s_cmix[f];
            const double gw00 = gm3 * k00[itemp];
            const double gw10 = gm3 * k10[itemp];
            const double gw01 = gm3 * k01[itemp];
            const double gw11 = gm3 * k11[itemp];
            g_fm0[f] += (1.0 - fpress) * gw00 + fpress * gw01;
            g_fm1[f] += (1.0 - fpress) * gw10 + fpress * gw11;
            acc_fpress += s_fm0[f] * (gw01 - gw00) + s_fm1[f] * (gw11 - gw10);
        }
    }

    if (!any_nonzero) {
        if (g_dp_out) g_dp_out[cell] = 0.0;
        return;
    }

    // 3. Reverse flavor weights -> ftemp, col_dry, vmr
    double acc_ftemp = 0.0;
    double acc_vmr[MAX_GAS_AD];
    for (int g = 0; g <= ngas; ++g) acc_vmr[g] = 0.0;

    for (int f = 0; f < nflav * 2; ++f) {
        if (g_cmix[f] == 0.0 && g_fm0[f] == 0.0 && g_fm1[f] == 0.0) continue;
        const int iflav = f / 2;
        const int itemp = f % 2;
        const int gas1 = flavor[iflav * 2];
        const int gas2 = flavor[iflav * 2 + 1];
        const int jtr = jt + itemp;
        const double ref1 = (double)vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr];
        const double ref2 = (double)vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
        const double ratio = ref1 / ref2;
        const double col1 = (gas1 == 0) ? col_dry : ((double)v[gas1] * col_dry);
        const double col2 = (gas2 == 0) ? col_dry : ((double)v[gas2] * col_dry);
        const double cmix_v = s_cmix[f];
        const double eta = (cmix_v > tiny2) ? (col1 / cmix_v) : 0.5;
        const double loceta = eta * (double)(neta - 1);
        const double feta = loceta - trunc(loceta);
        const double wt = (itemp == 0) ? (1.0 - ftemp) : ftemp;

        const double g_wt = g_fm0[f] * (1.0 - feta) + g_fm1[f] * feta;
        acc_ftemp += (itemp == 0) ? (-g_wt) : g_wt;
        const double g_feta = (g_fm1[f] - g_fm0[f]) * wt;
        const double g_eta = g_feta * (double)(neta - 1);

        double g_col1 = 0.0;
        double g_cmix_tot = g_cmix[f];
        if (cmix_v > tiny2) {
            g_col1 += g_eta / cmix_v;
            g_cmix_tot -= g_eta * col1 / (cmix_v * cmix_v);
        }
        g_col1 += g_cmix_tot;
        const double g_col2 = g_cmix_tot * ratio;

        if (gas1 == 0) {
            acc_col_dry += g_col1;
        } else {
            acc_vmr[gas1] += g_col1 * col_dry;
            acc_col_dry += g_col1 * (double)v[gas1];
        }
        if (gas2 == 0) {
            acc_col_dry += g_col2;
        } else {
            acc_vmr[gas2] += g_col2 * col_dry;
            acc_col_dry += g_col2 * (double)v[gas2];
        }
    }

    // 4. Reverse minor scalings -> play, tlay, col_dry, vmr
    double acc_p = 0.0, acc_t = 0.0;
    for (int mm = 0; mm < nminor; ++mm) {
        const double gs = g_scaling[mm];
        if (gs == 0.0) continue;
        const int im = idx_minor[mm];
        const double s0 = (im == 0) ? col_dry : ((double)v[im] * col_dry);
        double g_s0 = gs;
        if (density[mm]) {
            const double pt_fac = 0.01 * p / t;
            const double s1 = s0 * pt_fac;
            double g_s1 = gs;
            const int iscale = idx_scaling[mm];
            if (iscale > 0) {
                const double denom_h = 1.0 + h2o_vmr;
                const double vs = (double)v[iscale];
                const double special = vs / denom_h;
                const double factor = complement[mm] ? (1.0 - special) : special;
                g_s1 = gs * factor;
                const double g_factor = gs * s1;
                const double g_spec = complement[mm] ? (-g_factor) : g_factor;
                acc_vmr[iscale]  += g_spec / denom_h;
                acc_vmr[idx_h2o] -= g_spec * vs / (denom_h * denom_h);
            }
            g_s0 = g_s1 * pt_fac;
            acc_p += g_s1 * s0 * (0.01 / t);
            acc_t -= g_s1 * s0 * (0.01 * p / (t * t));
        }
        if (im == 0) {
            acc_col_dry += g_s0;
        } else {
            acc_vmr[im] += g_s0 * col_dry;
            acc_col_dry += g_s0 * (double)v[im];
        }
    }

    // 5. Reverse col_dry -> dp (plev), h2o_vmr
    const double m_mix = m_dry + m_h2o * h2o_vmr;
    const double g_dp = acc_col_dry * avogad / (10000.0 * grav * m_mix);
    acc_vmr[idx_h2o] += acc_h2o_ray - acc_col_dry * col_dry * m_h2o / m_mix;

    // 6. Store per-cell outputs (zero atomics!)
    if (g_play)   g_play[cell]   += acc_p;
    if (g_tlay)   g_tlay[cell]   += acc_t;
    if (g_ftemp)  g_ftemp[cell]  += acc_ftemp;
    if (g_fpress) g_fpress[cell] += acc_fpress;
    if (g_dp_out) g_dp_out[cell]  = g_dp * sgn_dp;
    if (g_vmr) {
        double* gv = g_vmr + cell * (ngas + 1);
        for (int g = 0; g <= ngas; ++g) gv[g] += acc_vmr[g];
    }
}

extern "C" __global__ void rrtmgp_gas_plev_scatter(
    const double* __restrict__ g_dp_signed,
    double* __restrict__ g_plev,
    int ncol, int nlay)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    const int nlev = nlay + 1;
    if (idx >= ncol * nlev) return;
    const int col = idx / nlev;
    const int lev = idx - col * nlev;
    double acc = 0.0;
    if (lev > 0)    acc += g_dp_signed[col * nlay + (lev - 1)];
    if (lev < nlay) acc -= g_dp_signed[col * nlay + lev];
    g_plev[idx] += acc;
}
