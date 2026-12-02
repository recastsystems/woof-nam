// WOOF-NAM unit dyn-vsound: implicit vertically propagating sound waves (one tridiagonal per column).
//
// NOTICE: NOAA/NCEP NMMB source (US government work, no licence file in the NAM clone).
// The Fortran file has no PROGRAM HISTORY LOG block; its module header is kept here as the notice:
//   module module_dynamics_routines  (NMMB dynamics, nam.v4.2.11)
// Ported to CUDA for WOOF-NAM from nmm/module_DYNAMICS_ROUTINES.F90:3904-4234 (nam.v4.2.11, 83df4e13c1).
//
// Streaming 60-layer solve. See dyn_vsound.cu for the direct Fortran translation.
#include "nmmb_common.cuh"

#define VS_WGHT 0.35f

// Fortran 1-based level access into a [LM,JM,IM] array, and into a [LM] vector.
#define VS_F3(arr, l)  (arr)[IDX3(i0, j0, (l) - 1, IM, JM)]
#define VS_F1(arr, l)  (arr)[(l) - 1]

extern "C" __global__ void vsound_col60(
    const int IM, const int JM, const int LM,
    const float dt,                       // DT   (dynamics step, s)
    const float pt,                       // PT   (pressure at top, Pa)
    const int s_bdy, const int n_bdy,     // BDY flags: task on south / north domain boundary
    const int w_bdy, const int e_bdy,     // BDY flags: task on west / east domain boundary
    const int global_flag,                // 1 = global (boundary override skipped), 0 = regional
    const float* __restrict__ dsg2,       // DSG2  [LM]          in
    const float* __restrict__ pdsg1,      // PDSG1 [LM]          in
    const float* __restrict__ pd,         // PD    [JM,IM]       in
    const float* __restrict__ cw,         // CW    [LM,JM,IM]    in
    const float* __restrict__ q,          // Q     [LM,JM,IM]    in
    const float* __restrict__ rtop,       // RTOP  [LM,JM,IM]    in (rt/p)
    const float* __restrict__ baro,       // BARO  [JM,IM]       in
    float* __restrict__ dwdt,             // DWDT  [LM,JM,IM]    inout
    float* __restrict__ t,                // T     [LM,JM,IM]    inout
    float* __restrict__ w,                // W     [LM,JM,IM]    inout
    float* __restrict__ w_tot,            // W_TOT [LM,JM,IM]    out
    float* __restrict__ pint)             // PINT  [LM+1,JM,IM]  inout
{
    if (LM != 60) return;
    COLUMN_IJ(IM, JM)

    const float r = NMMB_R_D;
    const float g = NMMB_G;
    const float cp = NMMB_CP;
    const float cappa = r / cp;
    const float gdt = g * dt;
    const float gdt2 = gdt * gdt;
    const float ffc = -r * 0.25f / gdt2;
    const float rcph = 0.5f / cp;

    const bool interior = (i0 >= 1 && i0 <= IM - 2 && j0 >= 1 && j0 <= JM - 2);

    if (interior) {
        const size_t c2 = IDX2(i0, j0, IM);
        const float p = pd[c2];

        // VSOUND B, C and D. Row k of the tridiagonal needs the layer k-1
        // and layer k coefficients. Eliminate the row as soon as both exist.
        // Only the data used during back substitution must be kept per layer.
        float pstr[62], rdpp[61], b2[61], b3[61], c0[61];
        pstr[1] = pt;
        float previous_old_pressure = pt;
        float previous_trial_pressure = pt;
        float previous_coefficient = 0.0f;
        float previous_rhs = 0.0f;

        #pragma unroll 1
        for (int k = 1; k <= LM; ++k) {
            const float dppl = VS_F1(dsg2, k) * p + VS_F1(pdsg1, k);
            rdpp[k] = 1.0f / dppl;
            const float dpstr = VS_F3(dwdt, k) * dppl;
            pstr[k + 1] = pstr[k] + dpstr;
            const float pp1 = previous_trial_pressure + dpstr;
            const float old_pressure = VS_F3(pint, k + 1);
            const float dp = (pp1 - old_pressure) * VS_WGHT;
            const float trial_pressure = old_pressure + dp;
            const float tfc = VS_F3(q, k) * 0.608f - VS_F3(cw, k) + 1.0f;
            const float fcc = (1.0f - cappa * tfc) * tfc * ffc;
            const float avg = (previous_trial_pressure + trial_pressure) * 0.5f;
            const float coefficient = VS_F3(t, k) * dppl * fcc / (avg * avg);
            const float rhs = (pstr[k] + pstr[k + 1] - previous_old_pressure - old_pressure) * coefficient;

            if (k >= 2) {
                const float b1 = previous_coefficient + rdpp[k - 1];
                float diagonal = previous_coefficient + coefficient - rdpp[k - 1] - rdpp[k];
                const float upper = coefficient + rdpp[k];
                float residual = -previous_rhs - rhs;
                if (k == LM) diagonal = diagonal + upper;
                if (k >= 3) {
                    const float tmp = -b1 / b2[k - 1];
                    diagonal = b3[k - 1] * tmp + diagonal;
                    residual = c0[k - 1] * tmp + residual;
                }
                b2[k] = diagonal;
                b3[k] = upper;
                c0[k] = residual;
            }
            previous_coefficient = coefficient;
            previous_rhs = rhs;
            previous_old_pressure = old_pressure;
            previous_trial_pressure = trial_pressure;
        }

        // VSOUND E, F and G. Reverse substitution produces the upper pressure
        // for each layer. Carry its already solved lower pressure and pressure
        // increment. Read the old interface value before overwriting it in PINT.
        float chi = c0[LM] / b2[LM];
        float lower_pressure = chi + pstr[LM + 1];
        float lower_increment = lower_pressure - VS_F3(pint, LM + 1);
        VS_F3(pint, LM + 1) = lower_pressure;
        #pragma unroll 1
        for (int k = LM; k >= 1; --k) {
            if (k == 1) chi = 0.0f;
            else if (k < LM) chi = (-b3[k] * chi + c0[k]) / b2[k];
            const float upper_pressure = chi + pstr[k];
            const float upper_increment = k == 1 ? 0.0f : upper_pressure - VS_F3(pint, k);
            VS_F3(pint, k) = upper_pressure;
            VS_F3(t, k) = (upper_increment + lower_increment) * VS_F3(rtop, k) * rcph + VS_F3(t, k);
            const float delp = (lower_pressure - upper_pressure) * rdpp[k];
            VS_F3(w, k) = (delp - VS_F3(dwdt, k)) * gdt + VS_F3(w, k);
            VS_F3(w_tot, k) = VS_F3(w, k) + baro[c2];
            VS_F3(dwdt, k) = delp;
            lower_pressure = upper_pressure;
            lower_increment = upper_increment;
        }
    }

    // [H] regional boundary strips: dwdt = 1 on H points (after the solve, as in Fortran).
    if (!global_flag) {
        const bool s_strip = (s_bdy != 0) && (j0 <= 1);
        const bool n_strip = (n_bdy != 0) && (j0 >= JM - 2);
        const bool w_strip = (w_bdy != 0) && (i0 <= 1);
        const bool e_strip = (e_bdy != 0) && (i0 >= IM - 2);
        if (s_strip || n_strip || w_strip || e_strip) {
            for (int l = 1; l <= LM; ++l) {
                VS_F3(dwdt, l) = 1.0f;
            }
        }
    }
}
