// woof-nam (namgpu.ad): one source for the optional regularised kernels' two builds (experimental, off by default).
// Default build: the reverse tape of namgpu/ad/cuda/ad_rev_tape.cuh (the adjoint).  With -DAD_TL_MODE: a
// float64 forward-mode value with its derivative (the tangent-linear).  The same kernel body compiles to both,
// so the two are each other's transpose; the dot test checks it on captured launches.
// Part of woof-nam, Apache-2.0 (LICENSE).
#pragma once

#ifdef AD_TL_MODE
#ifndef __CUDACC_RTC__
#include <stdint.h>
#include <math.h>
#else
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif

struct AdTapeNode { int32_t i1, i2; double w1, w2; };

struct AdThreadTape {
    bool overflow;
    __device__ __forceinline__ void init(AdTapeNode*, double*, int) { overflow = false; }
    __device__ __forceinline__ int32_t push_leaf() { return 0; }
    __device__ __forceinline__ int32_t push1(int32_t, double) { return 0; }
    __device__ __forceinline__ int32_t push2(int32_t, double, int32_t, double) { return 0; }
    __device__ __forceinline__ void zero_adjs() {}
    __device__ __forceinline__ void seed(int32_t, double) {}
    __device__ __forceinline__ void backward() {}
    __device__ __forceinline__ double grad(int32_t) const { return 0.0; }
};

__device__ static AdThreadTape* g_tl_dummy_tape = nullptr;
__device__ __forceinline__ void ad_set_tape(AdThreadTape* t) { g_tl_dummy_tape = t; }
__device__ __forceinline__ AdThreadTape* ad_get_tape() { return g_tl_dummy_tape; }
__device__ __forceinline__ void ad_bind_tape(AdThreadTape* t) { g_tl_dummy_tape = t; }
__device__ __forceinline__ int _ad_flat_tid() {
    int bid = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
    int bsz = blockDim.x * blockDim.y * blockDim.z;
    int ltid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    return bid * bsz + ltid;
}

struct RevVar {
    double v;
    double d;
    int32_t idx;
    __device__ __forceinline__ RevVar() : v(0.0), d(0.0), idx(0) {}
    __device__ __forceinline__ RevVar(double val) : v(val), d(0.0), idx(0) {}
    __device__ __forceinline__ RevVar(float val) : v((double)val), d(0.0), idx(0) {}
    __device__ __forceinline__ RevVar(int val) : v((double)val), d(0.0), idx(0) {}
    __device__ __forceinline__ RevVar(double val, int32_t) : v(val), d(0.0), idx(0) {}
    __device__ __forceinline__ RevVar(double val, double deriv, int32_t) : v(val), d(deriv), idx(0) {}
    __device__ __forceinline__ static RevVar dual(double val, double deriv) { return RevVar(val, deriv, 0); }
    __device__ __forceinline__ static RevVar input(double val, double deriv = 0.0) { return RevVar(val, deriv, 0); }
    __device__ __forceinline__ RevVar operator-() const { return RevVar(-v, -d, 0); }
    __device__ __forceinline__ RevVar& operator+=(const RevVar& o) { v += o.v; d += o.d; return *this; }
    __device__ __forceinline__ RevVar& operator-=(const RevVar& o) { v -= o.v; d -= o.d; return *this; }
    __device__ __forceinline__ RevVar& operator*=(const RevVar& o) { double nd = d * o.v + v * o.d; v *= o.v; d = nd; return *this; }
    __device__ __forceinline__ RevVar& operator/=(const RevVar& o) { double q = v / o.v; d = (d - q * o.d) / o.v; v = q; return *this; }
};
__device__ __forceinline__ RevVar operator+(const RevVar& a, const RevVar& b) { return RevVar::dual(a.v + b.v, a.d + b.d); }
__device__ __forceinline__ RevVar operator-(const RevVar& a, const RevVar& b) { return RevVar::dual(a.v - b.v, a.d - b.d); }
__device__ __forceinline__ RevVar operator*(const RevVar& a, const RevVar& b) { return RevVar::dual(a.v * b.v, a.d * b.v + a.v * b.d); }
__device__ __forceinline__ RevVar operator/(const RevVar& a, const RevVar& b) { double q = a.v / b.v; return RevVar::dual(q, (a.d - q * b.d) / b.v); }
__device__ __forceinline__ RevVar operator+(const RevVar& a, double b) { return RevVar::dual(a.v + b, a.d); }
__device__ __forceinline__ RevVar operator+(double a, const RevVar& b) { return RevVar::dual(a + b.v, b.d); }
__device__ __forceinline__ RevVar operator-(const RevVar& a, double b) { return RevVar::dual(a.v - b, a.d); }
__device__ __forceinline__ RevVar operator-(double a, const RevVar& b) { return RevVar::dual(a - b.v, -b.d); }
__device__ __forceinline__ RevVar operator*(const RevVar& a, double b) { return RevVar::dual(a.v * b, a.d * b); }
__device__ __forceinline__ RevVar operator*(double a, const RevVar& b) { return RevVar::dual(a * b.v, a * b.d); }
__device__ __forceinline__ RevVar operator/(const RevVar& a, double b) { return RevVar::dual(a.v / b, a.d / b); }
__device__ __forceinline__ RevVar operator/(double a, const RevVar& b) { double q = a / b.v; return RevVar::dual(q, -q * b.d / b.v); }
__device__ __forceinline__ RevVar operator+(const RevVar& a, float b) { return a + (double)b; }
__device__ __forceinline__ RevVar operator+(float a, const RevVar& b) { return (double)a + b; }
__device__ __forceinline__ RevVar operator-(const RevVar& a, float b) { return a - (double)b; }
__device__ __forceinline__ RevVar operator-(float a, const RevVar& b) { return (double)a - b; }
__device__ __forceinline__ RevVar operator*(const RevVar& a, float b) { return a * (double)b; }
__device__ __forceinline__ RevVar operator*(float a, const RevVar& b) { return (double)a * b; }
__device__ __forceinline__ RevVar operator/(const RevVar& a, float b) { return a / (double)b; }
__device__ __forceinline__ RevVar operator/(float a, const RevVar& b) { return (double)a / b; }

__device__ __forceinline__ bool operator<(const RevVar& a, const RevVar& b) { return a.v < b.v; }
__device__ __forceinline__ bool operator<=(const RevVar& a, const RevVar& b) { return a.v <= b.v; }
__device__ __forceinline__ bool operator>(const RevVar& a, const RevVar& b) { return a.v > b.v; }
__device__ __forceinline__ bool operator>=(const RevVar& a, const RevVar& b) { return a.v >= b.v; }
__device__ __forceinline__ bool operator<(const RevVar& a, double b) { return a.v < b; }
__device__ __forceinline__ bool operator<=(const RevVar& a, double b) { return a.v <= b; }
__device__ __forceinline__ bool operator>(const RevVar& a, double b) { return a.v > b; }
__device__ __forceinline__ bool operator>=(const RevVar& a, double b) { return a.v >= b; }
__device__ __forceinline__ bool operator<(const RevVar& a, float b) { return a.v < (double)b; }
__device__ __forceinline__ bool operator<=(const RevVar& a, float b) { return a.v <= (double)b; }
__device__ __forceinline__ bool operator>(const RevVar& a, float b) { return a.v > (double)b; }
__device__ __forceinline__ bool operator>=(const RevVar& a, float b) { return a.v >= (double)b; }
__device__ __forceinline__ bool operator<(double a, const RevVar& b) { return a < b.v; }
__device__ __forceinline__ bool operator<=(double a, const RevVar& b) { return a <= b.v; }
__device__ __forceinline__ bool operator>(double a, const RevVar& b) { return a > b.v; }
__device__ __forceinline__ bool operator>=(double a, const RevVar& b) { return a >= b.v; }
__device__ __forceinline__ bool operator<(float a, const RevVar& b) { return (double)a < b.v; }
__device__ __forceinline__ bool operator<=(float a, const RevVar& b) { return (double)a <= b.v; }
__device__ __forceinline__ bool operator>(float a, const RevVar& b) { return (double)a > b.v; }
__device__ __forceinline__ bool operator>=(float a, const RevVar& b) { return (double)a >= b.v; }

__device__ __forceinline__ RevVar ad_exp(const RevVar& a) { double e = exp(a.v); return RevVar::dual(e, e * a.d); }
__device__ __forceinline__ RevVar ad_log(const RevVar& a) { return RevVar::dual(log(a.v), (a.v > 0.0) ? a.d / a.v : 0.0); }
__device__ __forceinline__ RevVar ad_sqrt(const RevVar& a) { double s = sqrt(a.v); return RevVar::dual(s, (s > 0.0) ? 0.5 * a.d / s : 0.0); }

__device__ __forceinline__ RevVar ad_cbrt(const RevVar& x) {
    double c = cbrt(x.v);
    double dc = (x.v == 0.0) ? 0.0 : (1.0 / (3.0 * c * c));
    return RevVar::dual(c, x.d * dc);
}

__device__ __forceinline__ bool operator!=(const RevVar& a, double b) { return a.v != b; }
__device__ __forceinline__ bool operator==(const RevVar& a, double b) { return a.v == b; }
__device__ __forceinline__ bool operator!=(const RevVar& a, const RevVar& b) { return a.v != b.v; }
__device__ __forceinline__ bool operator==(const RevVar& a, const RevVar& b) { return a.v == b.v; }


__device__ __forceinline__ RevVar ad_pow(const RevVar& a, double p) {
    double r = pow(a.v, p);
    double da = (p != 0.0 && a.v > 0.0) ? p * r / a.v : ((p == 1.0) ? 1.0 : 0.0);
    return RevVar::dual(r, da * a.d);
}
__device__ __forceinline__ RevVar ad_pow(const RevVar& a, const RevVar& b) {
    double r = pow(a.v, b.v);
    double da = (b.v != 0.0 && a.v > 0.0) ? b.v * r / a.v : ((b.v == 1.0) ? 1.0 : 0.0);
    double db = (a.v > 0.0) ? r * log(a.v) : 0.0;
    return RevVar::dual(r, da * a.d + db * b.d);
}
__device__ __forceinline__ RevVar ad_fabs(const RevVar& a) { return RevVar::dual(fabs(a.v), (a.v > 0.0) ? a.d : ((a.v < 0.0) ? -a.d : 0.0)); }
__device__ __forceinline__ RevVar expf(const RevVar& a) { return ad_exp(a); }
__device__ __forceinline__ RevVar logf(const RevVar& a) { return ad_log(a); }
__device__ __forceinline__ RevVar sqrtf(const RevVar& a) { return ad_sqrt(a); }
__device__ __forceinline__ RevVar fabsf(const RevVar& a) { return ad_fabs(a); }
__device__ __forceinline__ RevVar powf(const RevVar& a, double p) { return ad_pow(a, p); }
__device__ __forceinline__ RevVar powf(const RevVar& a, float p) { return ad_pow(a, (double)p); }
__device__ __forceinline__ RevVar powf(const RevVar& a, const RevVar& b) { return ad_pow(a, b); }
__device__ __forceinline__ RevVar fmaxf(const RevVar& a, const RevVar& b) { return (a.v > b.v) ? a : ((a.v < b.v) ? b : RevVar::dual(a.v, 0.5 * (a.d + b.d))); }
__device__ __forceinline__ RevVar fmaxf(const RevVar& a, float b) { return fmaxf(a, RevVar(b)); }
__device__ __forceinline__ RevVar fmaxf(float a, const RevVar& b) { return fmaxf(RevVar(a), b); }
__device__ __forceinline__ RevVar fmax(const RevVar& a, const RevVar& b) { return fmaxf(a, b); }
__device__ __forceinline__ RevVar fminf(const RevVar& a, const RevVar& b) { return (a.v < b.v) ? a : ((a.v > b.v) ? b : RevVar::dual(a.v, 0.5 * (a.d + b.d))); }
__device__ __forceinline__ RevVar fminf(const RevVar& a, float b) { return fminf(a, RevVar(b)); }
__device__ __forceinline__ RevVar fminf(float a, const RevVar& b) { return fminf(RevVar(a), b); }
__device__ __forceinline__ RevVar fmin(const RevVar& a, const RevVar& b) { return fminf(a, b); }
__device__ __forceinline__ RevVar reg_leaf_val(double val, double dval, int32_t) { return RevVar::dual(val, dval); }
__device__ __forceinline__ RevVar reg_input_val(double val, double dval) { return RevVar::dual(val, dval); }
#else
#include "ad_rev_tape.cuh"
__device__ __forceinline__ RevVar reg_leaf_val(double val, double, int32_t id) { return RevVar(val, id); }
__device__ __forceinline__ RevVar reg_input_val(double val, double) { return RevVar::input(val); }
#endif

__device__ __forceinline__ RevVar reg_sigmoid(const RevVar& x) {
    if (x.v >= 0.0) {
        RevVar e = ad_exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        RevVar e = ad_exp(x);
        return e / (1.0 + e);
    }
}
