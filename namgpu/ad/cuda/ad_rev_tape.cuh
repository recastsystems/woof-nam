// woof-nam (namgpu.ad): per-thread reverse-mode tape (RevVar) used by the hand-written adjoint kernels.
// Part of woof-nam, Apache-2.0 (LICENSE). No conversion of an active value to float or double is defined, so
// a kernel that casts one does not compile (its derivative would be dropped).
// GPU Reverse-Mode Wengert Tape & Forward-Mode Dual Header
// For column-independent CUDA physics & dynamics kernels (NVRTC C++17 compatible).
#pragma once
#ifndef __CUDACC_RTC__
#include <math.h>
#include <stdint.h>
#else
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#endif

// ---------------------------------------------------------------------------
// 1. Forward-mode Dual<double>
// ---------------------------------------------------------------------------
struct Dual64 {
    double v;
    double d;
    __device__ __forceinline__ Dual64() : v(0.0), d(0.0) {}
    __device__ __forceinline__ Dual64(double val) : v(val), d(0.0) {}
    __device__ __forceinline__ Dual64(float val) : v((double)val), d(0.0) {}
    __device__ __forceinline__ Dual64(int val) : v((double)val), d(0.0) {}
    __device__ __forceinline__ Dual64(double val, double der) : v(val), d(der) {}
};

// ---------------------------------------------------------------------------
// 2. Per-thread GPU Wengert Tape Reverse-Mode Variable (RevVar)
// ---------------------------------------------------------------------------
struct AdTapeNode {
    int32_t i1;
    int32_t i2;
    double  w1;
    double  w2;
};

struct AdThreadTape {
    AdTapeNode* nodes;
    double*     adjs;
    int32_t     cap;
    int32_t     len;
    int32_t     overflow;

    __device__ __forceinline__ void init(AdTapeNode* nbuf, double* abuf, int32_t capacity) {
        nodes = nbuf;
        adjs = abuf;
        cap = capacity;
        len = 0;
        overflow = 0;
    }

    __device__ __forceinline__ int32_t push_leaf() {
        int32_t id = len++;
        if (id < cap) {
            nodes[id].i1 = -1;
            nodes[id].i2 = -1;
            nodes[id].w1 = 0.0;
            nodes[id].w2 = 0.0;
            return id;
        }
        overflow = 1;
        len = cap;
        return -1;
    }

    __device__ __forceinline__ int32_t push1(int32_t i1, double w1) {
        if (i1 < 0) return -1;
        int32_t id = len++;
        if (id < cap) {
            nodes[id].i1 = i1;
            nodes[id].i2 = -1;
            nodes[id].w1 = w1;
            nodes[id].w2 = 0.0;
            return id;
        }
        overflow = 1;
        len = cap;
        return -1;
    }

    __device__ __forceinline__ int32_t push2(int32_t i1, double w1, int32_t i2, double w2) {
        if (i1 < 0 && i2 < 0) return -1;
        if (i2 < 0) return push1(i1, w1);
        if (i1 < 0) return push1(i2, w2);
        int32_t id = len++;
        if (id < cap) {
            nodes[id].i1 = i1;
            nodes[id].i2 = i2;
            nodes[id].w1 = w1;
            nodes[id].w2 = w2;
            return id;
        }
        overflow = 1;
        len = cap;
        return -1;
    }

    __device__ __forceinline__ void zero_adjs() {
        for (int32_t k = 0; k < len; ++k) adjs[k] = 0.0;
    }

    __device__ __forceinline__ void seed(int32_t idx, double g) {
        if (idx >= 0 && idx < len) adjs[idx] += g;
    }

    __device__ __forceinline__ void backward() {
        for (int32_t k = len - 1; k >= 0; --k) {
            double g = adjs[k];
            if (g == 0.0) continue;
            const AdTapeNode nd = nodes[k];
            if (nd.i1 >= 0) adjs[nd.i1] += g * nd.w1;
            if (nd.i2 >= 0) adjs[nd.i2] += g * nd.w2;
        }
    }

    __device__ __forceinline__ double grad(int32_t idx) const {
        return (idx >= 0 && idx < len) ? adjs[idx] : 0.0;
    }
};

// Each thread finds its tape through a table its block keeps in shared memory, indexed by the thread's
// index inside the block. A block has at most 1,024 threads (the CUDA limit), so the table has no size that
// depends on the launch: a launch of any number of threads gives every thread its own tape. (A table for the
// whole launch, indexed by the flat thread index, handed threads past its end another thread's tape, or
// none, with no error: 8,192 slots in two modules and 65,536 in the rest before 0.3.0.) Binding no tape, or
// from a block larger than the table, stops the kernel (__trap).
#ifndef AD_MAX_BLOCK_THREADS
#define AD_MAX_BLOCK_THREADS 1024
#endif

__shared__ AdThreadTape* _ad_blk_tapes[AD_MAX_BLOCK_THREADS];

__device__ __forceinline__ int _ad_flat_tid() {
    int bx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
    int tx = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    return bx * (blockDim.x * blockDim.y * blockDim.z) + tx;
}

__device__ __forceinline__ int _ad_local_tid() {
    return threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
}

__device__ __forceinline__ void ad_bind_tape(AdThreadTape* t) {
    int ltid = _ad_local_tid();
    if (ltid >= AD_MAX_BLOCK_THREADS || !t) __trap();
    _ad_blk_tapes[ltid] = t;
}

__device__ __forceinline__ AdThreadTape* ad_get_tape() {
    return _ad_blk_tapes[_ad_local_tid()];
}

struct RevVar {
    double  v;
    int32_t idx;

    __device__ __forceinline__ RevVar() : v(0.0), idx(-1) {}
    __device__ __forceinline__ RevVar(double val) : v(val), idx(-1) {}
    __device__ __forceinline__ RevVar(float val) : v((double)val), idx(-1) {}
    __device__ __forceinline__ RevVar(int val) : v((double)val), idx(-1) {}
    __device__ __forceinline__ RevVar(double val, int32_t id) : v(val), idx(id) {}

    __device__ __forceinline__ static RevVar input(double val) {
        return RevVar(val, ad_get_tape()->push_leaf());
    }
    __device__ __forceinline__ static RevVar input(float val) {
        return RevVar((double)val, ad_get_tape()->push_leaf());
    }

    __device__ __forceinline__ RevVar operator-() const {
        return RevVar(-v, ad_get_tape()->push1(idx, -1.0));
    }
    __device__ __forceinline__ RevVar operator+() const { return *this; }

    __device__ __forceinline__ RevVar& operator+=(const RevVar& b) {
        *this = RevVar(v + b.v, ad_get_tape()->push2(idx, 1.0, b.idx, 1.0));
        return *this;
    }
    __device__ __forceinline__ RevVar& operator-=(const RevVar& b) {
        *this = RevVar(v - b.v, ad_get_tape()->push2(idx, 1.0, b.idx, -1.0));
        return *this;
    }
    __device__ __forceinline__ RevVar& operator*=(const RevVar& b) {
        *this = RevVar(v * b.v, ad_get_tape()->push2(idx, b.v, b.idx, v));
        return *this;
    }
    __device__ __forceinline__ RevVar& operator/=(const RevVar& b) {
        double inv = 1.0 / b.v;
        *this = RevVar(v * inv, ad_get_tape()->push2(idx, inv, b.idx, -v * inv * inv));
        return *this;
    }
    __device__ __forceinline__ explicit operator int() const { return (int)v; }
};

// Binary arithmetic operators
__device__ __forceinline__ RevVar operator+(const RevVar& a, const RevVar& b) {
    return RevVar(a.v + b.v, ad_get_tape()->push2(a.idx, 1.0, b.idx, 1.0));
}
__device__ __forceinline__ RevVar operator-(const RevVar& a, const RevVar& b) {
    return RevVar(a.v - b.v, ad_get_tape()->push2(a.idx, 1.0, b.idx, -1.0));
}
__device__ __forceinline__ RevVar operator*(const RevVar& a, const RevVar& b) {
    return RevVar(a.v * b.v, ad_get_tape()->push2(a.idx, b.v, b.idx, a.v));
}
__device__ __forceinline__ RevVar operator/(const RevVar& a, const RevVar& b) {
    double inv = 1.0 / b.v;
    return RevVar(a.v * inv, ad_get_tape()->push2(a.idx, inv, b.idx, -a.v * inv * inv));
}

// Mixed scalar overloads (double, float, int)
#define _AD_MIXED_OP(T) \
__device__ __forceinline__ RevVar operator+(const RevVar& a, T b) { return RevVar(a.v + (double)b, a.idx); } \
__device__ __forceinline__ RevVar operator+(T a, const RevVar& b) { return RevVar((double)a + b.v, b.idx); } \
__device__ __forceinline__ RevVar operator-(const RevVar& a, T b) { return RevVar(a.v - (double)b, a.idx); } \
__device__ __forceinline__ RevVar operator-(T a, const RevVar& b) { return RevVar((double)a - b.v, ad_get_tape()->push1(b.idx, -1.0)); } \
__device__ __forceinline__ RevVar operator*(const RevVar& a, T b) { return RevVar(a.v * (double)b, ad_get_tape()->push1(a.idx, (double)b)); } \
__device__ __forceinline__ RevVar operator*(T a, const RevVar& b) { return RevVar((double)a * b.v, ad_get_tape()->push1(b.idx, (double)a)); } \
__device__ __forceinline__ RevVar operator/(const RevVar& a, T b) { double inv = 1.0 / (double)b; return RevVar(a.v * inv, ad_get_tape()->push1(a.idx, inv)); } \
__device__ __forceinline__ RevVar operator/(T a, const RevVar& b) { double inv = 1.0 / b.v; return RevVar((double)a * inv, ad_get_tape()->push1(b.idx, -(double)a * inv * inv)); } \
__device__ __forceinline__ bool operator<(const RevVar& a, T b) { return a.v < (double)b; } \
__device__ __forceinline__ bool operator<(T a, const RevVar& b) { return (double)a < b.v; } \
__device__ __forceinline__ bool operator<=(const RevVar& a, T b) { return a.v <= (double)b; } \
__device__ __forceinline__ bool operator<=(T a, const RevVar& b) { return (double)a <= b.v; } \
__device__ __forceinline__ bool operator>(const RevVar& a, T b) { return a.v > (double)b; } \
__device__ __forceinline__ bool operator>(T a, const RevVar& b) { return (double)a > b.v; } \
__device__ __forceinline__ bool operator>=(const RevVar& a, T b) { return a.v >= (double)b; } \
__device__ __forceinline__ bool operator>=(T a, const RevVar& b) { return (double)a >= b.v; } \
__device__ __forceinline__ bool operator==(const RevVar& a, T b) { return a.v == (double)b; } \
__device__ __forceinline__ bool operator==(T a, const RevVar& b) { return (double)a == b.v; } \
__device__ __forceinline__ bool operator!=(const RevVar& a, T b) { return a.v != (double)b; } \
__device__ __forceinline__ bool operator!=(T a, const RevVar& b) { return (double)a != b.v; }

_AD_MIXED_OP(double)
_AD_MIXED_OP(float)
_AD_MIXED_OP(int)
#undef _AD_MIXED_OP

__device__ __forceinline__ bool operator<(const RevVar& a, const RevVar& b) { return a.v < b.v; }
__device__ __forceinline__ bool operator<=(const RevVar& a, const RevVar& b) { return a.v <= b.v; }
__device__ __forceinline__ bool operator>(const RevVar& a, const RevVar& b) { return a.v > b.v; }
__device__ __forceinline__ bool operator>=(const RevVar& a, const RevVar& b) { return a.v >= b.v; }
__device__ __forceinline__ bool operator==(const RevVar& a, const RevVar& b) { return a.v == b.v; }
__device__ __forceinline__ bool operator!=(const RevVar& a, const RevVar& b) { return a.v != b.v; }

// Elementary math functions for RevVar
__device__ __forceinline__ RevVar ad_sqrt(const RevVar& a) {
    double s = sqrt(a.v);
    double w = (s > 0.0) ? (0.5 / s) : 0.0;
    return RevVar(s, ad_get_tape()->push1(a.idx, w));
}
__device__ __forceinline__ RevVar ad_rsqrt(const RevVar& a) {
    double r = rsqrt(a.v);
    return RevVar(r, ad_get_tape()->push1(a.idx, -0.5 * r * r * r));
}
__device__ __forceinline__ RevVar ad_cbrt(const RevVar& a) {
    double c = cbrt(a.v);
    double w = (c != 0.0) ? (1.0 / (3.0 * c * c)) : 0.0;
    return RevVar(c, ad_get_tape()->push1(a.idx, w));
}
__device__ __forceinline__ RevVar ad_exp(const RevVar& a) {
    double e = exp(a.v);
    return RevVar(e, ad_get_tape()->push1(a.idx, e));
}
__device__ __forceinline__ RevVar ad_exp2(const RevVar& a) {
    double e = exp2(a.v);
    return RevVar(e, ad_get_tape()->push1(a.idx, e * 0.69314718055994530942));
}
__device__ __forceinline__ RevVar ad_log(const RevVar& a) {
    return RevVar(log(a.v), ad_get_tape()->push1(a.idx, 1.0 / a.v));
}
__device__ __forceinline__ RevVar ad_log10(const RevVar& a) {
    return RevVar(log10(a.v), ad_get_tape()->push1(a.idx, 0.43429448190325182765 / a.v));
}
__device__ __forceinline__ RevVar ad_pow(const RevVar& a, const RevVar& b) {
    double p = pow(a.v, b.v);
    double wa = (a.idx >= 0 && a.v != 0.0) ? (b.v * p / a.v) : 0.0;
    double wb = (b.idx >= 0 && a.v > 0.0) ? (p * log(a.v)) : 0.0;
    return RevVar(p, ad_get_tape()->push2(a.idx, wa, b.idx, wb));
}
__device__ __forceinline__ RevVar ad_pow(const RevVar& a, double b) {
    double p = pow(a.v, b);
    double wa = (a.v != 0.0) ? (b * pow(a.v, b - 1.0)) : 0.0;
    return RevVar(p, ad_get_tape()->push1(a.idx, wa));
}
__device__ __forceinline__ RevVar ad_pow(double a, const RevVar& b) {
    double p = pow(a, b.v);
    double wb = (a > 0.0) ? (p * log(a)) : 0.0;
    return RevVar(p, ad_get_tape()->push1(b.idx, wb));
}
__device__ __forceinline__ RevVar ad_sin(const RevVar& a) {
    return RevVar(sin(a.v), ad_get_tape()->push1(a.idx, cos(a.v)));
}
__device__ __forceinline__ RevVar ad_cos(const RevVar& a) {
    return RevVar(cos(a.v), ad_get_tape()->push1(a.idx, -sin(a.v)));
}
__device__ __forceinline__ RevVar ad_tan(const RevVar& a) {
    double c = cos(a.v);
    return RevVar(tan(a.v), ad_get_tape()->push1(a.idx, 1.0 / (c * c)));
}
__device__ __forceinline__ RevVar ad_atan(const RevVar& a) {
    return RevVar(atan(a.v), ad_get_tape()->push1(a.idx, 1.0 / (1.0 + a.v * a.v)));
}
__device__ __forceinline__ RevVar ad_atan2(const RevVar& y, const RevVar& x) {
    double r2 = x.v * x.v + y.v * y.v;
    double inv = (r2 > 0.0) ? (1.0 / r2) : 0.0;
    return RevVar(atan2(y.v, x.v), ad_get_tape()->push2(y.idx, x.v * inv, x.idx, -y.v * inv));
}
__device__ __forceinline__ RevVar ad_tanh(const RevVar& a) {
    double t = tanh(a.v);
    return RevVar(t, ad_get_tape()->push1(a.idx, 1.0 - t * t));
}
__device__ __forceinline__ RevVar ad_fabs(const RevVar& a) {
    return (a.v >= 0.0) ? a : (-a);
}
__device__ __forceinline__ RevVar ad_fmax(const RevVar& a, const RevVar& b) {
    return (a.v >= b.v) ? a : b;
}
__device__ __forceinline__ RevVar ad_fmax(const RevVar& a, double b) {
    return (a.v >= b) ? a : RevVar(b);
}
__device__ __forceinline__ RevVar ad_fmax(double a, const RevVar& b) {
    return (a >= b.v) ? RevVar(a) : b;
}
__device__ __forceinline__ RevVar ad_fmin(const RevVar& a, const RevVar& b) {
    return (a.v <= b.v) ? a : b;
}
__device__ __forceinline__ RevVar ad_fmin(const RevVar& a, double b) {
    return (a.v <= b) ? a : RevVar(b);
}
__device__ __forceinline__ RevVar ad_fmin(double a, const RevVar& b) {
    return (a <= b.v) ? RevVar(a) : b;
}
__device__ __forceinline__ RevVar ad_fma(const RevVar& a, const RevVar& b, const RevVar& c) {
    return a * b + c;
}
__device__ __forceinline__ RevVar ad_copysign(const RevVar& a, const RevVar& b) {
    double s = (b.v < 0.0) ? -1.0 : 1.0;
    return (a.v < 0.0 ? -a : a) * s;
}
__device__ __forceinline__ RevVar ad_floor(const RevVar& a) { return RevVar(floor(a.v)); }
__device__ __forceinline__ RevVar ad_ceil(const RevVar& a)  { return RevVar(ceil(a.v)); }
__device__ __forceinline__ RevVar ad_trunc(const RevVar& a) { return RevVar(trunc(a.v)); }
__device__ __forceinline__ RevVar ad_round(const RevVar& a) { return RevVar(round(a.v)); }

// Overloaded std-style names so physics code calling sqrtf/expf/logf/powf/fmaxf/fminf/fabsf works directly on RevVar!
__device__ __forceinline__ RevVar sqrtf(const RevVar& a) { return ad_sqrt(a); }
__device__ __forceinline__ RevVar rsqrtf(const RevVar& a) { return ad_rsqrt(a); }
__device__ __forceinline__ RevVar cbrtf(const RevVar& a) { return ad_cbrt(a); }
__device__ __forceinline__ RevVar expf(const RevVar& a) { return ad_exp(a); }
__device__ __forceinline__ RevVar exp2f(const RevVar& a) { return ad_exp2(a); }
__device__ __forceinline__ RevVar logf(const RevVar& a) { return ad_log(a); }
__device__ __forceinline__ RevVar log10f(const RevVar& a) { return ad_log10(a); }
__device__ __forceinline__ RevVar powf(const RevVar& a, const RevVar& b) { return ad_pow(a, b); }
__device__ __forceinline__ RevVar powf(const RevVar& a, double b) { return ad_pow(a, b); }
__device__ __forceinline__ RevVar powf(const RevVar& a, float b) { return ad_pow(a, (double)b); }
__device__ __forceinline__ RevVar powf(double a, const RevVar& b) { return ad_pow(a, b); }
__device__ __forceinline__ RevVar powf(float a, const RevVar& b) { return ad_pow((double)a, b); }
__device__ __forceinline__ RevVar sinf(const RevVar& a) { return ad_sin(a); }
__device__ __forceinline__ RevVar cosf(const RevVar& a) { return ad_cos(a); }
__device__ __forceinline__ RevVar tanf(const RevVar& a) { return ad_tan(a); }
__device__ __forceinline__ RevVar atanf(const RevVar& a) { return ad_atan(a); }
__device__ __forceinline__ RevVar atan2f(const RevVar& y, const RevVar& x) { return ad_atan2(y, x); }
__device__ __forceinline__ RevVar tanhf(const RevVar& a) { return ad_tanh(a); }
__device__ __forceinline__ RevVar fabsf(const RevVar& a) { return ad_fabs(a); }
__device__ __forceinline__ RevVar fmaxf(const RevVar& a, const RevVar& b) { return ad_fmax(a, b); }
__device__ __forceinline__ RevVar fmaxf(const RevVar& a, double b) { return ad_fmax(a, b); }
__device__ __forceinline__ RevVar fmaxf(const RevVar& a, float b) { return ad_fmax(a, (double)b); }
__device__ __forceinline__ RevVar fmaxf(double a, const RevVar& b) { return ad_fmax(a, b); }
__device__ __forceinline__ RevVar fmaxf(float a, const RevVar& b) { return ad_fmax((double)a, b); }
__device__ __forceinline__ RevVar fminf(const RevVar& a, const RevVar& b) { return ad_fmin(a, b); }
__device__ __forceinline__ RevVar fminf(const RevVar& a, double b) { return ad_fmin(a, b); }
__device__ __forceinline__ RevVar fminf(const RevVar& a, float b) { return ad_fmin(a, (double)b); }
__device__ __forceinline__ RevVar fminf(double a, const RevVar& b) { return ad_fmin(a, b); }
__device__ __forceinline__ RevVar fminf(float a, const RevVar& b) { return ad_fmin((double)a, b); }
__device__ __forceinline__ RevVar fmaf(const RevVar& a, const RevVar& b, const RevVar& c) { return ad_fma(a, b, c); }
__device__ __forceinline__ RevVar floorf(const RevVar& a) { return ad_floor(a); }
__device__ __forceinline__ RevVar ceilf(const RevVar& a) { return ad_ceil(a); }
__device__ __forceinline__ RevVar truncf(const RevVar& a) { return ad_trunc(a); }
__device__ __forceinline__ RevVar roundf(const RevVar& a) { return ad_round(a); }
__device__ __forceinline__ RevVar copysignf(const RevVar& a, const RevVar& b) { return ad_copysign(a, b); }
__device__ __forceinline__ RevVar copysignf(const RevVar& a, float b) { return ad_copysign(a, RevVar(b)); }
__device__ __forceinline__ RevVar copysignf(float a, const RevVar& b) { return ad_copysign(RevVar(a), b); }
// Double-precision names too
__device__ __forceinline__ RevVar sqrt(const RevVar& a) { return ad_sqrt(a); }
__device__ __forceinline__ RevVar exp(const RevVar& a) { return ad_exp(a); }
__device__ __forceinline__ RevVar log(const RevVar& a) { return ad_log(a); }
__device__ __forceinline__ RevVar log10(const RevVar& a) { return ad_log10(a); }
__device__ __forceinline__ RevVar pow(const RevVar& a, const RevVar& b) { return ad_pow(a, b); }
__device__ __forceinline__ RevVar pow(const RevVar& a, double b) { return ad_pow(a, b); }
__device__ __forceinline__ RevVar pow(double a, const RevVar& b) { return ad_pow(a, b); }
__device__ __forceinline__ RevVar sin(const RevVar& a) { return ad_sin(a); }
__device__ __forceinline__ RevVar cos(const RevVar& a) { return ad_cos(a); }
__device__ __forceinline__ RevVar tan(const RevVar& a) { return ad_tan(a); }
__device__ __forceinline__ RevVar atan(const RevVar& a) { return ad_atan(a); }
__device__ __forceinline__ RevVar atan2(const RevVar& y, const RevVar& x) { return ad_atan2(y, x); }
__device__ __forceinline__ RevVar tanh(const RevVar& a) { return ad_tanh(a); }
__device__ __forceinline__ RevVar fabs(const RevVar& a) { return ad_fabs(a); }
__device__ __forceinline__ RevVar fmax(const RevVar& a, const RevVar& b) { return ad_fmax(a, b); }
__device__ __forceinline__ RevVar fmax(const RevVar& a, double b) { return ad_fmax(a, b); }
__device__ __forceinline__ RevVar fmax(double a, const RevVar& b) { return ad_fmax(a, b); }
__device__ __forceinline__ RevVar fmin(const RevVar& a, const RevVar& b) { return ad_fmin(a, b); }
__device__ __forceinline__ RevVar fmin(const RevVar& a, double b) { return ad_fmin(a, b); }
__device__ __forceinline__ RevVar fmin(double a, const RevVar& b) { return ad_fmin(a, b); }
__device__ __forceinline__ RevVar floor(const RevVar& a) { return ad_floor(a); }
__device__ __forceinline__ RevVar ceil(const RevVar& a) { return ad_ceil(a); }
