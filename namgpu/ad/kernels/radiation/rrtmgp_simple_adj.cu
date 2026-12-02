// woof-nam (namgpu.ad): hand-written reverse-mode (adjoint) kernels, family radiation.
// Derived from the forward kernels in namgpu/kernels/ (phys_rad_driver.cu, phys_rrtm_radupdate.cu, phys_rrtm_sol_update.cu).
// Forward lineage: RTE+RRTMGP (AER and contributors, BSD-3-Clause) as gpuwm.core.rrtmgp runs it, and the NAM radiation seam of namgpu/physics/rrtmgp; this file carries the same notices (NOTICE).
// Part of woof-nam, Apache-2.0 (LICENSE) for what is original here.
// Reverse-Mode Adjoint CUDA Kernels for RRTMGP Support & Cloud Optics
// Covers: cupy_interp, rrtmgp_append_lw_profile, rrtmgp_append_profile_fp32,
//         rrtmgp_clear_upper_layers, rrtmgp_solver_temperatures,
//         rrtmgp_store_model_flux_pair, rrtmgp_prepare_sw_inputs,
//         rrtmgp_interpolation_prepass, rrtmgp_gas_vmr_fill, rrtmgp_cloud_optics.
// atomic-free & bitwise deterministic (FP64 accumulation).

// ============================================================================
// 1. cupy_interp adjoint (exact piecewise-linear interpolation VJP)
// ============================================================================
extern "C" __global__ void cupy_interp_adj_x(
    const float* __restrict__ x,
    const long long* __restrict__ idx,
    const float* __restrict__ fx,
    const float* __restrict__ fy,
    int len,
    const double* __restrict__ g_y,
    double* __restrict__ g_x,
    int n)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const double gy = g_y[i];
    if (gy == 0.0) return;
    const float xv = x[i];
    if (isnan(xv)) return;
    const long long x_idx = idx[i] - 1;
    if (x_idx < 0 || xv == fx[len - 1] || x_idx >= (long long)(len - 1)) return;
    const double dx = (double)fx[x_idx + 1] - (double)fx[x_idx];
    const double dy = (double)fy[x_idx + 1] - (double)fy[x_idx];
    if (dx == 0.0) return;
    const double slope = dy / dx;
    if (xv == fx[x_idx] && x_idx > 0) {
        const double dx_l = (double)fx[x_idx] - (double)fx[x_idx - 1];
        const double dy_l = (double)fy[x_idx] - (double)fy[x_idx - 1];
        const double slope_l = (dx_l != 0.0) ? (dy_l / dx_l) : slope;
        g_x[i] += gy * 0.5 * (slope_l + slope);
    } else {
        g_x[i] += gy * slope;
    }
}

extern "C" __global__ void cupy_interp_adj_table(
    const float* __restrict__ x,
    const long long* __restrict__ idx,
    const float* __restrict__ fx,
    const float* __restrict__ fy,
    int len,
    const double* __restrict__ g_y,
    double* __restrict__ g_fx,
    double* __restrict__ g_fy,
    double* __restrict__ g_left,
    double* __restrict__ g_right,
    int n)
{
    const int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k > len + 1) return;
    double acc_fx = 0.0;
    double acc_fy = 0.0;
    double acc_lr = 0.0;
    for (int i = 0; i < n; ++i) {
        const double gy = g_y[i];
        if (gy == 0.0) continue;
        const float xv = x[i];
        if (isnan(xv)) continue;
        const long long x_idx = idx[i] - 1;
        if (x_idx < 0) {
            if (k == len) acc_lr += gy;
        } else if (xv == fx[len - 1]) {
            if (k == len - 1) acc_fy += gy;
        } else if (x_idx >= (long long)(len - 1)) {
            if (k == len + 1) acc_lr += gy;
        } else if (xv == fx[x_idx]) {
            if (k == (int)x_idx) acc_fy += gy;
        } else {
            if (k == (int)x_idx || k == (int)x_idx + 1) {
                const double dx = (double)fx[x_idx + 1] - (double)fx[x_idx];
                const double dy = (double)fy[x_idx + 1] - (double)fy[x_idx];
                if (dx != 0.0) {
                    const double slope = dy / dx;
                    const double t = ((double)xv - (double)fx[x_idx]) / dx;
                    if (k == (int)x_idx) {
                        acc_fy += gy * (1.0 - t);
                        acc_fx += gy * (-slope * (1.0 - t));
                    } else {
                        acc_fy += gy * t;
                        acc_fx += gy * (-slope * t);
                    }
                }
            }
        }
    }
    if (k < len) {
        if (g_fx) g_fx[k] += acc_fx;
        if (g_fy) g_fy[k] += acc_fy;
    } else if (k == len) {
        if (g_left) g_left[0] += acc_lr;
    } else {
        if (g_right) g_right[0] += acc_lr;
    }
}

// ============================================================================
// 2. rrtmgp_append_lw_profile_adj & rrtmgp_append_profile_fp32_adj
// One thread per column -> 0 atomics, handles aliased up_tlay == up_tlev!
// ============================================================================
extern "C" __global__ void rrtmgp_append_lw_profile_adj(
    double* __restrict__ g_play, double* __restrict__ g_plev,
    double* __restrict__ g_tlay, double* __restrict__ g_tlev,
    double* __restrict__ g_qv,
    double* __restrict__ g_up_play, double* __restrict__ g_up_plev,
    double* __restrict__ g_up_tlay, double* __restrict__ g_up_tlev,
    double* __restrict__ g_up_qv,
    double* __restrict__ g_out_play, double* __restrict__ g_out_plev,
    double* __restrict__ g_out_tlay, double* __restrict__ g_out_tlev,
    double* __restrict__ g_out_qv,
    int ncol, int model_nlay, int upper_nlay,
    int spc, int spl, int sec, int sel, int stc, int stl,
    int sic, int sil, int sqc, int sql)
{
    const int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= ncol) return;
    const int nlay = model_nlay + upper_nlay;
    const int nlev = nlay + 1;
    const int mlev = model_nlay + 1;

    // Model interior levels & layers
    for (int lev = 0; lev <= model_nlay; ++lev) {
        const int oidx = col * nlev + lev;
        const int sidx = col * mlev + lev;
        const double gp = g_out_plev[oidx]; g_out_plev[oidx] = 0.0;
        const double gt = g_out_tlev[oidx]; g_out_tlev[oidx] = 0.0;
        if (g_plev) g_plev[sidx] += gp;
        if (g_tlev) g_tlev[sidx] += gt;
    }
    for (int lay = 0; lay < model_nlay; ++lay) {
        const int oidx = col * nlay + lay;
        const int sidx = col * model_nlay + lay;
        const double gp = g_out_play[oidx]; g_out_play[oidx] = 0.0;
        const double gt = g_out_tlay[oidx]; g_out_tlay[oidx] = 0.0;
        const double gq = g_out_qv[oidx];   g_out_qv[oidx] = 0.0;
        if (g_play) g_play[sidx] += gp;
        if (g_tlay) g_tlay[sidx] += gt;
        if (g_qv)   g_qv[sidx]   += gq;
    }

    // Upper levels & layers (DERIVE_TEMPERATURE = true)
    double acc_top = 0.0;
    double acc_climo_top = 0.0;
    for (int j = 0; j < upper_nlay; ++j) {
        // out_plev / out_tlev at lev = model_nlay + 1 + j
        const int olev = col * nlev + (model_nlay + 1 + j);
        const double gp = g_out_plev[olev]; g_out_plev[olev] = 0.0;
        const double gt = g_out_tlev[olev]; g_out_tlev[olev] = 0.0;
        if (g_up_plev) g_up_plev[col * sec + j * sel] += gp;
        if (g_up_tlev) g_up_tlev[col * sic + j * sil] += gt;
        acc_top += gt;
        acc_climo_top -= gt;

        // out_play / out_tlay / out_qv at lay = model_nlay + j
        const int olay = col * nlay + (model_nlay + j);
        const double gpl = g_out_play[olay]; g_out_play[olay] = 0.0;
        const double gtl = g_out_tlay[olay]; g_out_tlay[olay] = 0.0;
        const double gqv = g_out_qv[olay];   g_out_qv[olay] = 0.0;
        if (g_up_play) g_up_play[col * spc + j * spl] += gpl;
        if (g_up_qv)   g_up_qv[col * sqc + j * sql]   += gqv;
        if (j == 0) {
            // out_tlay = 0.5 * (top + (up_tlev[0] + top - up_tlay[0]))
            //          = top + 0.5 * up_tlev[0] - 0.5 * up_tlay[0]
            acc_top += gtl;
            acc_climo_top -= 0.5 * gtl;
            if (g_up_tlev) g_up_tlev[col * sic + 0 * sil] += 0.5 * gtl;
        } else {
            // out_tlay = 0.5 * (up_tlev[j-1] + up_tlev[j]) + top - up_tlay[0]
            acc_top += gtl;
            acc_climo_top -= gtl;
            if (g_up_tlev) {
                g_up_tlev[col * sic + (j - 1) * sil] += 0.5 * gtl;
                g_up_tlev[col * sic + j * sil]       += 0.5 * gtl;
            }
        }
    }
    if (g_tlev) g_tlev[col * mlev + model_nlay] += acc_top;
    if (g_up_tlay) g_up_tlay[col * stc] += acc_climo_top;
}

extern "C" __global__ void rrtmgp_append_profile_fp32_adj(
    double* __restrict__ g_play, double* __restrict__ g_plev,
    double* __restrict__ g_tlay, double* __restrict__ g_tlev,
    double* __restrict__ g_qv,
    double* g_up_play, double* g_up_plev,
    double* g_up_tlay, double* g_up_tlev,
    double* g_up_qv,
    double* __restrict__ g_out_play, double* __restrict__ g_out_plev,
    double* __restrict__ g_out_tlay, double* __restrict__ g_out_tlev,
    double* __restrict__ g_out_qv,
    int ncol, int model_nlay, int upper_nlay,
    int spc, int spl, int sec, int sel, int stc, int stl,
    int sic, int sil, int sqc, int sql)
{
    const int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= ncol) return;
    const int nlay = model_nlay + upper_nlay;
    const int nlev = nlay + 1;
    const int mlev = model_nlay + 1;

    for (int lev = 0; lev <= model_nlay; ++lev) {
        const int oidx = col * nlev + lev;
        const int sidx = col * mlev + lev;
        const double gp = g_out_plev[oidx]; g_out_plev[oidx] = 0.0;
        const double gt = g_out_tlev[oidx]; g_out_tlev[oidx] = 0.0;
        if (g_plev) g_plev[sidx] += gp;
        if (g_tlev) g_tlev[sidx] += gt;
    }
    for (int lay = 0; lay < model_nlay; ++lay) {
        const int oidx = col * nlay + lay;
        const int sidx = col * model_nlay + lay;
        const double gp = g_out_play[oidx]; g_out_play[oidx] = 0.0;
        const double gt = g_out_tlay[oidx]; g_out_tlay[oidx] = 0.0;
        const double gq = g_out_qv[oidx];   g_out_qv[oidx] = 0.0;
        if (g_play) g_play[sidx] += gp;
        if (g_tlay) g_tlay[sidx] += gt;
        if (g_qv)   g_qv[sidx]   += gq;
    }
    for (int j = 0; j < upper_nlay; ++j) {
        const int olev = col * nlev + (model_nlay + 1 + j);
        const double gp = g_out_plev[olev]; g_out_plev[olev] = 0.0;
        const double gt = g_out_tlev[olev]; g_out_tlev[olev] = 0.0;
        if (g_up_plev) g_up_plev[col * sec + j * sel] += gp;
        if (g_up_tlev) g_up_tlev[col * sic + j * sil] += gt;

        const int olay = col * nlay + (model_nlay + j);
        const double gpl = g_out_play[olay]; g_out_play[olay] = 0.0;
        const double gtl = g_out_tlay[olay]; g_out_tlay[olay] = 0.0;
        const double gqv = g_out_qv[olay];   g_out_qv[olay] = 0.0;
        if (g_up_play) g_up_play[col * spc + j * spl] += gpl;
        if (g_up_tlay) g_up_tlay[col * stc + j * stl] += gtl;
        if (g_up_qv)   g_up_qv[col * sqc + j * sql]   += gqv;
    }
}

// ============================================================================
// 3. rrtmgp_clear_upper_layers_adj
// ============================================================================
extern "C" __global__ void rrtmgp_clear_upper_layers_adj(
    double* __restrict__ ga, double* __restrict__ gb, double* __restrict__ gc,
    double* __restrict__ gd, double* __restrict__ ge,
    double* __restrict__ goa, double* __restrict__ gob, double* __restrict__ goc,
    double* __restrict__ god, double* __restrict__ goe,
    int ncol, int model_nlay, int nlay)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= ncol * nlay) return;
    const int col = index / nlay;
    const int lay = index % nlay;
    const double va = goa[index]; goa[index] = 0.0;
    const double vb = gob[index]; gob[index] = 0.0;
    const double vc = goc[index]; goc[index] = 0.0;
    const double vd = god[index]; god[index] = 0.0;
    const double ve = goe[index]; goe[index] = 0.0;
    if (lay < model_nlay) {
        const int src = col * model_nlay + lay;
        if (ga) ga[src] += va;
        if (gb) gb[src] += vb;
        if (gc) gc[src] += vc;
        if (gd) gd[src] += vd;
        if (ge) ge[src] += ve;
    }
}

// ============================================================================
// 4. rrtmgp_solver_temperatures_adj
// ============================================================================
extern "C" __global__ void rrtmgp_solver_temperatures_adj(
    double* __restrict__ g_tlay, double* __restrict__ g_tlev,
    double* __restrict__ g_out_tlay, double* __restrict__ g_out_tlev,
    int ncol, int nlay)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index < ncol * nlay) {
        const double v = g_out_tlay[index];
        g_out_tlay[index] = 0.0;
        if (g_tlay) g_tlay[index] += v;
    }
    if (index < ncol * (nlay + 1)) {
        const double v = g_out_tlev[index];
        g_out_tlev[index] = 0.0;
        if (g_tlev) g_tlev[index] += v;
    }
}

// ============================================================================
// 5. rrtmgp_store_model_flux_pair_adj
// ============================================================================
extern "C" __global__ void rrtmgp_store_model_flux_pair_adj(
    const unsigned char* __restrict__ daylight,
    double* __restrict__ g_up, double* __restrict__ g_dn,
    double* __restrict__ g_out_up, double* __restrict__ g_out_dn,
    int ncol, int source_nlev, int model_nlev, int apply_daylight)
{
    const int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= ncol * model_nlev) return;
    const int col = index / model_nlev;
    const int lev = index % model_nlev;
    const double vu = g_out_up[index]; g_out_up[index] = 0.0;
    const double vd = g_out_dn[index]; g_out_dn[index] = 0.0;
    if (!apply_daylight || daylight[col]) {
        if (g_up) g_up[col * source_nlev + lev] += vu;
        if (g_dn) g_dn[col * source_nlev + lev] += vd;
    }
}

// ============================================================================
// 6. rrtmgp_prepare_sw_inputs_adj (deterministic reductions)
// ============================================================================
extern "C" __global__ void rrtmgp_prepare_sw_inputs_adj_col(
    double* __restrict__ g_albedo, double* __restrict__ g_mu,
    double* __restrict__ g_albedo_gpt, double* __restrict__ g_mu0,
    int ncol, int ngpt, int nlay)
{
    const int col = blockDim.x * blockIdx.x + threadIdx.x;
    if (col >= ncol) return;
    double sa = 0.0;
    for (int g = 0; g < ngpt; ++g) {
        const int idx = col * ngpt + g;
        sa += g_albedo_gpt[idx];
        g_albedo_gpt[idx] = 0.0;
    }
    if (g_albedo) g_albedo[col] += sa;

    double sm = 0.0;
    for (int l = 0; l < nlay; ++l) {
        const int idx = col * nlay + l;
        sm += g_mu0[idx];
        g_mu0[idx] = 0.0;
    }
    if (g_mu) g_mu[col] += sm;
}

extern "C" __global__ void rrtmgp_prepare_sw_inputs_adj_gpt(
    double* __restrict__ g_solar,
    double* __restrict__ g_inc_gpt,
    int ncol, int ngpt)
{
    const int g = blockDim.x * blockIdx.x + threadIdx.x;
    if (g >= ngpt) return;
    double ss = 0.0;
    for (int col = 0; col < ncol; ++col) {
        const int idx = col * ngpt + g;
        ss += g_inc_gpt[idx];
        g_inc_gpt[idx] = 0.0;
    }
    if (g_solar) g_solar[g] += ss;
}

// ============================================================================
// 7. rrtmgp_interpolation_prepass_adj (exact for rrtmgp_gas_default.cu)
// ============================================================================
extern "C" __global__ void rrtmgp_interpolation_prepass_adj(
    const float* __restrict__ play, const float* __restrict__ tlay,
    const float* __restrict__ press_ref, const float* __restrict__ temp_ref,
    double* __restrict__ g_play, double* __restrict__ g_tlay,
    double* __restrict__ g_ftemp, double* __restrict__ g_fpress,
    int ncell, int ntemp, int npres)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncell) return;
    const double gf_t = g_ftemp[cell];  g_ftemp[cell] = 0.0;
    const double gf_p = g_fpress[cell]; g_fpress[cell] = 0.0;
    if (gf_t == 0.0 && gf_p == 0.0) return;

    const float dtemp = (temp_ref[ntemp - 1] - temp_ref[0]) / (ntemp - 1);
    const float dpress = (logf(press_ref[npres - 1]) - logf(press_ref[0])) / (npres - 1);
    if (g_tlay) g_tlay[cell] += gf_t / (double)dtemp;
    if (g_play) g_play[cell] += gf_p / ((double)play[cell] * (double)dpress);
}

// ============================================================================
// 8. rrtmgp_gas_vmr_fill_adj
// ============================================================================
extern "C" __global__ void rrtmgp_gas_vmr_fill_adj_trace(
    const int* __restrict__ trace_index,
    const double* __restrict__ g_vmr,
    double* __restrict__ g_trace_value,
    int ntrace, int ncells, int nslot)
{
    const int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= ntrace) return;
    const int slot = trace_index[t];
    // Later writes win: check if any t2 > t overwrites the same slot
    for (int t2 = t + 1; t2 < ntrace; ++t2) {
        if (trace_index[t2] == slot) return;
    }
    if (slot < 0 || slot >= nslot) return;
    double acc = 0.0;
    for (int c = 0; c < ncells; ++c) {
        acc += g_vmr[(long long)c * nslot + slot];
    }
    if (g_trace_value) g_trace_value[t] += acc;
}

extern "C" __global__ void rrtmgp_gas_vmr_fill_adj_cell(
    const int* __restrict__ trace_index,
    double* __restrict__ g_qv,
    double* __restrict__ g_o3,
    double* __restrict__ g_vmr,
    float h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    bool h2o_live = (h2o_index >= 0 && h2o_index < nslot && h2o_index != o3_index);
    bool o3_live  = (o3_index >= 0 && o3_index < nslot);
    for (int t = 0; t < ntrace; ++t) {
        if (trace_index[t] == h2o_index) h2o_live = false;
        if (trace_index[t] == o3_index)  o3_live  = false;
    }
    const long long base = (long long)cell * nslot;
    if (h2o_live && g_qv) {
        g_qv[cell] += g_vmr[base + h2o_index] * (double)h2o_scale;
    }
    if (o3_live && g_o3) {
        g_o3[cell] += g_vmr[base + o3_index];
    }
    for (int s = 0; s < nslot; ++s) {
        g_vmr[base + s] = 0.0;
    }
}

// ============================================================================
// 9. rrtmgp_cloud_optics_adj (1 thread per cell, loops over band -> 0 atomics!)
// ============================================================================
__device__ __forceinline__ void interp_table_val_slope(
    const float* table, int isize, int nsize, int band, int nband,
    float pos, float fraction, double& val, double& dval_dpos)
{
    const double lo = (double)table[isize * nband + band];
    const double hi = (double)table[(isize + 1) * nband + band];
    val = lo + (double)fraction * (hi - lo);
    const double right_slope = hi - lo;
    // Exact interior knot check: symmetric Clarke subgradient matches centered FD
    if (isize > 0 && isize < nsize - 1 && fabsf(pos - (float)isize) < 1e-6f) {
        const double prev = (double)table[(isize - 1) * nband + band];
        dval_dpos = 0.5 * ((lo - prev) + right_slope);
    } else {
        dval_dpos = right_slope;
    }
}

__device__ __forceinline__ void interp_ice_val_slope(
    const float* table, int isize, int nsize, int band, int nband, int nrgh,
    float pos, float fraction, double& val, double& dval_dpos)
{
    const double lo = (double)table[(isize * nband + band) * nrgh + 1];
    const double hi = (double)table[((isize + 1) * nband + band) * nrgh + 1];
    val = lo + (double)fraction * (hi - lo);
    const double right_slope = hi - lo;
    if (isize > 0 && isize < nsize - 1 && fabsf(pos - (float)isize) < 1e-6f) {
        const double prev = (double)table[((isize - 1) * nband + band) * nrgh + 1];
        dval_dpos = 0.5 * ((lo - prev) + right_slope);
    } else {
        dval_dpos = right_slope;
    }
}

extern "C" __global__ void rrtmgp_cloud_optics_adj(
    const float* __restrict__ clwp, const float* __restrict__ ciwp,
    const float* __restrict__ reliq, const float* __restrict__ dgice,
    const float* __restrict__ extliq, const float* __restrict__ ssaliq,
    const float* __restrict__ asyliq, const float* __restrict__ extice,
    const float* __restrict__ ssaice, const float* __restrict__ asyice,
    double* __restrict__ g_clwp, double* __restrict__ g_ciwp,
    double* __restrict__ g_reliq, double* __restrict__ g_dgice,
    double* __restrict__ g_tau, double* __restrict__ g_ssa,
    double* __restrict__ g_asym,
    int ncell, int nband, int nliq, int nice, int nrgh,
    float liq_offset, float liq_step, float ice_offset, float ice_step)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncell) return;

    const float c_l = clwp[cell];
    const float c_i = ciwp[cell];
    const bool has_l = (c_l > 0.0f);
    const bool has_i = (c_i > 0.0f);

    float pos_l = 0.0f, frac_l = 0.0f;
    int isize_l = 0;
    if (has_l) {
        pos_l = (reliq[cell] - liq_offset) / liq_step;
        isize_l = max(0, min((int)floorf(pos_l), nliq - 2));
        frac_l = pos_l - (float)isize_l;
    }
    float pos_i = 0.0f, frac_i = 0.0f;
    int isize_i = 0;
    if (has_i) {
        pos_i = (dgice[cell] - ice_offset) / ice_step;
        isize_i = max(0, min((int)floorf(pos_i), nice - 2));
        frac_i = pos_i - (float)isize_i;
    }

    const double eps_f = 1.1920928955078125e-7;
    double acc_clwp = 0.0, acc_ciwp = 0.0, acc_reliq = 0.0, acc_dgice = 0.0;

    for (int band = 0; band < nband; ++band) {
        const int idx = cell * nband + band;
        const double gtau  = g_tau[idx];  g_tau[idx]  = 0.0;
        const double gssa  = g_ssa[idx];  g_ssa[idx]  = 0.0;
        const double gasym = g_asym[idx]; g_asym[idx] = 0.0;
        if (!has_l && !has_i) continue;
        if (gtau == 0.0 && gssa == 0.0 && gasym == 0.0) continue;

        double e_l = 0.0, de_l = 0.0, s_l = 0.0, ds_l = 0.0, a_l = 0.0, da_l = 0.0;
        double ltau = 0.0, lscat = 0.0, lgscat = 0.0;
        if (has_l) {
            interp_table_val_slope(extliq, isize_l, nliq, band, nband, pos_l, frac_l, e_l, de_l);
            interp_table_val_slope(ssaliq, isize_l, nliq, band, nband, pos_l, frac_l, s_l, ds_l);
            interp_table_val_slope(asyliq, isize_l, nliq, band, nband, pos_l, frac_l, a_l, da_l);
            ltau = (double)c_l * e_l;
            lscat = ltau * s_l;
            lgscat = lscat * a_l;
        }
        double e_i = 0.0, de_i = 0.0, s_i = 0.0, ds_i = 0.0, a_i = 0.0, da_i = 0.0;
        double itau = 0.0, iscat = 0.0, igscat = 0.0;
        if (has_i) {
            interp_ice_val_slope(extice, isize_i, nice, band, nband, nrgh, pos_i, frac_i, e_i, de_i);
            interp_ice_val_slope(ssaice, isize_i, nice, band, nband, nrgh, pos_i, frac_i, s_i, ds_i);
            interp_ice_val_slope(asyice, isize_i, nice, band, nband, nrgh, pos_i, frac_i, a_i, da_i);
            itau = (double)c_i * e_i;
            iscat = itau * s_i;
            igscat = iscat * a_i;
        }

        const double total = ltau + itau;
        const double scatter = lscat + iscat;
        const double gscatter = lgscat + igscat;

        const double denom_s = (scatter > eps_f) ? scatter : eps_f;
        const double denom_t = (total > eps_f) ? total : eps_f;

        const double g_gscat = gasym / denom_s;
        double g_scat = (scatter > eps_f) ? (-gasym * gscatter / (denom_s * denom_s)) : 0.0;
        g_scat += gssa / denom_t;
        const double g_tot = gtau + ((total > eps_f) ? (-gssa * scatter / (denom_t * denom_t)) : 0.0);

        if (has_l) {
            const double g_lscat = g_scat + g_gscat * a_l;
            const double g_ltau  = g_tot + g_lscat * s_l;
            const double g_el = g_ltau * (double)c_l;
            const double g_sl = g_lscat * ltau;
            const double g_al = g_gscat * lscat;
            acc_clwp  += g_ltau * e_l;
            acc_reliq += (g_el * de_l + g_sl * ds_l + g_al * da_l) / (double)liq_step;
        }
        if (has_i) {
            const double g_iscat = g_scat + g_gscat * a_i;
            const double g_itau  = g_tot + g_iscat * s_i;
            const double g_ei = g_itau * (double)c_i;
            const double g_si = g_iscat * itau;
            const double g_ai = g_gscat * iscat;
            acc_ciwp  += g_itau * e_i;
            acc_dgice += (g_ei * de_i + g_si * ds_i + g_ai * da_i) / (double)ice_step;
        }
    }

    if (g_clwp)  g_clwp[cell]  += acc_clwp;
    if (g_ciwp)  g_ciwp[cell]  += acc_ciwp;
    if (g_reliq) g_reliq[cell] += acc_reliq;
    if (g_dgice) g_dgice[cell] += acc_dgice;
}
