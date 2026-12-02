// SPDX-License-Identifier: Apache-2.0
// phys_rrtm_sw_spcvrtc.py compiles this entry after the tree's single-g-point source
// (kernels/phys_rrtm_sw_spcvrtc.cu, its kernel renamed swc_one_gpoint), so both paths run
// the same routine over the same g-points in the same order.
extern "C" __global__ void rrtm_sw_spcvrtc_band(
    const float* ssolar, const float* cosz, const float* sntz, const float* albbm,
    const float* albdf, const float* cldfrc, const float* cf1, const float* cf0,
    const float* taug, const float* taur, const float* tauae, const float* ssaae,
    const float* asyae, const float* taucw, const float* ssacw, const float* asycw,
    const float* exp_tbl, float* fxupc, float* fxdnc, float* fxup0, float* fxdn0,
    float* ftoadc, float* ftoauc, float* ftoau0, float* fsfcuc, float* fsfcu0,
    float* fsfcdc, float* fsfcd0, float* sfbmc, float* sfdfc, float* sfbm0,
    float* sfdf0, float* suvbfc, float* suvbf0, const float* sfluxzen,
    int first_jg, int band, int idxsfc, int first, int last,
    int nlay, int nlp1, int jm, int im, int iswmode, int points)
{
    const size_t stride = (size_t) nlay * jm * im;
    for (int g = 0; g < points; ++g) {
        const size_t offset = stride * g;
        swc_one_gpoint(
            ssolar, cosz, sntz, albbm, albdf, cldfrc, cf1, cf0, taug + offset, taur + offset,
            tauae, ssaae, asyae, taucw, ssacw, asycw, exp_tbl,
            fxupc, fxdnc, fxup0, fxdn0, ftoadc, ftoauc, ftoau0, fsfcuc, fsfcu0,
            fsfcdc, fsfcd0, sfbmc, sfdfc, sfbm0, sfdf0, suvbfc, suvbf0, sfluxzen,
            first_jg + g, band, idxsfc, first && g == 0, last && g + 1 == points,
            nlay, nlp1, jm, im, iswmode);
    }
}
