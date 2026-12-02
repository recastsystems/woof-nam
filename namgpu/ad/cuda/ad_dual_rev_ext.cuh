// Cast-safe extension header over ad_dual_rev.cuh for default-suite WOOF-NAM AD.
// Keeps ALL deleted operator double()/float() cast-safety guards in ad_dual_rev.cuh untouched.
// Adds:
//   1. Exact piecewise-linear fmodf(Dual/RevVar, scalar)
//   2. Generation-stamped DualTrackedPtr / RevTrackedPtr for O(1) exact handling of:
//      - write-before-read on global scratch arrays
//      - multi-write to the same element (seeds only final write)
//      - partial / masked / halo writes (zeroes adj ONLY on written indices)
//      - in-place inout updates (zeroes written adj BEFORE tape.reverse() accumulates dJ/din)
//   3. Overflow guard in RevWriteLog::flush_and_seed() (never truncates silently)
//   4. Proxy arithmetic/comparison operators (strictly to Dual<T>/RevVar<T>, NEVER float/double)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ad_dual_rev.cuh"

namespace ad {


// ---- Exact rounded multiply and FMA with identical primal rounding across released CUDA, Dual<T>, and RevVar<T> ----
__device__ __forceinline__ float _ad_fma_raw(float a, float b, float c) { return ::fmaf(a, b, c); }
__device__ __forceinline__ double _ad_fma_raw(double a, double b, double c) { return ::fma(a, b, c); }
__device__ __forceinline__ float _ad_mul_rn_raw(float a, float b) { return ::__fmul_rn(a, b); }
__device__ __forceinline__ double _ad_mul_rn_raw(double a, double b) { return ::__dmul_rn(a, b); }

template <typename T>
__device__ __forceinline__ Dual<T> ad_mul_rn(const Dual<T>& a, const Dual<T>& b) {
    return Dual<T>(_ad_mul_rn_raw(a.v, b.v), a.d * b.v + a.v * b.d);
}
template <typename T>
__device__ __forceinline__ RevVar<T> ad_mul_rn(const RevVar<T>& a, const RevVar<T>& b) {
    T v = _ad_mul_rn_raw(a.v, b.v);
    if (a.idx == AD_NONE && b.idx == AD_NONE) return RevVar<T>(v, AD_NONE, nullptr);
    RevTape<T>* t = a.tape ? a.tape : b.tape;
    return RevVar<T>(v, t->push_binary(a.idx, b.idx, b.v, a.v), t);
}

template <typename T>
__device__ __forceinline__ Dual<T> ad_fma(const Dual<T>& a, const Dual<T>& b, const Dual<T>& c) {
    return Dual<T>(_ad_fma_raw(a.v, b.v, c.v), _ad_fma_raw(a.d, b.v, _ad_fma_raw(a.v, b.d, c.d)));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<T> ad_fma(const Dual<T>& a, const Dual<T>& b, U c) {
    return Dual<T>(_ad_fma_raw(a.v, b.v, static_cast<T>(c)), _ad_fma_raw(a.d, b.v, a.v * b.d));
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<T> ad_fma(U a, const Dual<T>& b, const Dual<T>& c) {
    T ta = static_cast<T>(a);
    return Dual<T>(_ad_fma_raw(ta, b.v, c.v), _ad_fma_raw(ta, b.d, c.d));
}
template <typename T>
__device__ __forceinline__ RevVar<T> ad_fma(const RevVar<T>& a, const RevVar<T>& b, const RevVar<T>& c) {
    T v = _ad_fma_raw(a.v, b.v, c.v);
    if (a.idx == AD_NONE && b.idx == AD_NONE && c.idx == AD_NONE) return RevVar<T>(v, AD_NONE, nullptr);
    RevTape<T>* t = a.tape ? a.tape : (b.tape ? b.tape : c.tape);
    uint32_t p = (a.idx == AD_NONE && b.idx == AD_NONE) ? AD_NONE : t->push_binary(a.idx, b.idx, b.v, a.v);
    if (p == AD_NONE) return RevVar<T>(v, c.idx, t);
    if (c.idx == AD_NONE) return RevVar<T>(v, p, t);
    return RevVar<T>(v, t->push_binary(p, c.idx, T(1), T(1)), t);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> ad_fma(const RevVar<T>& a, const RevVar<T>& b, U c) {
    T v = _ad_fma_raw(a.v, b.v, static_cast<T>(c));
    if (a.idx == AD_NONE && b.idx == AD_NONE) return RevVar<T>(v, AD_NONE, nullptr);
    RevTape<T>* t = a.tape ? a.tape : b.tape;
    return RevVar<T>(v, t->push_binary(a.idx, b.idx, b.v, a.v), t);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> ad_fma(U a, const RevVar<T>& b, const RevVar<T>& c) {
    T ta = static_cast<T>(a);
    T v = _ad_fma_raw(ta, b.v, c.v);
    if (b.idx == AD_NONE && c.idx == AD_NONE) return RevVar<T>(v, AD_NONE, nullptr);
    RevTape<T>* t = b.tape ? b.tape : c.tape;
    return RevVar<T>(v, t->push_binary(b.idx, c.idx, ta, T(1)), t);
}

// ---- Exact piecewise-linear fmodf(x, y) = x - trunc(x/y)*y (derivative dx = 1 a.e.) ----
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ Dual<T> fmodf(const Dual<T>& x, U y) {
    T yt = static_cast<T>(y);
    T q = ::trunc(x.v / yt);
    return Dual<T>(x.v - q * yt, x.d);
}
template <typename T>
__device__ __forceinline__ Dual<T> fmodf(const Dual<T>& x, const Dual<T>& y) {
    T q = ::trunc(x.v / y.v);
    return Dual<T>(x.v - q * y.v, x.d - q * y.d);
}
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type>
__device__ __forceinline__ RevVar<T> fmodf(const RevVar<T>& x, U y) {
    T yt = static_cast<T>(y);
    T q = ::trunc(x.v / yt);
    return RevVar<T>(x.v - q * yt, x.idx, x.tape);
}
template <typename T>
__device__ __forceinline__ RevVar<T> fmodf(const RevVar<T>& x, const RevVar<T>& y) {
    T q = ::trunc(x.v / y.v);
    if (x.idx == AD_NONE && y.idx == AD_NONE) return RevVar<T>(x.v - q * y.v, AD_NONE, nullptr);
    RevTape<T>* t = x.tape ? x.tape : y.tape;
    return RevVar<T>(x.v - q * y.v, t->push_binary(x.idx, y.idx, T(1), -q), t);
}

// ============================================================================
// Generation-stamped Tracked Pointers for TL (Dual) and AD (RevVar)
// ============================================================================

template <typename T>
struct DualTrackSlot {
    uint32_t* gen;
    T* val;
    T* dval;
};

template <typename T>
struct DualTrackedRef {
    const T* vin;
    const T* din;
    T* vout;
    T* dout;
    DualTrackSlot<T> slot;
    uint32_t cur_gen;
    size_t idx;

    __device__ __forceinline__ Dual<T> load() const {
        if (slot.gen && slot.gen[idx] == cur_gen) {
            return Dual<T>(slot.val[idx], slot.dval[idx]);
        }
        return Dual<T>(vin ? vin[idx] : T(0), din ? din[idx] : T(0));
    }
    __device__ __forceinline__ operator Dual<T>() const { return load(); }
    __device__ __forceinline__ explicit operator int() const { return static_cast<int>(load().v); }

    __device__ __forceinline__ Dual<T> operator=(const Dual<T>& x) const {
        if (slot.gen) {
            slot.gen[idx] = cur_gen;
            slot.val[idx] = x.v;
            slot.dval[idx] = x.d;
        }
        if (vout) vout[idx] = x.v;
        if (dout) dout[idx] = x.d;
        return x;
    }
    __device__ __forceinline__ Dual<T> operator=(const DualTrackedRef<T>& other) const {
        return (*this = other.load());
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ Dual<T> operator=(U s) const {
        return (*this = Dual<T>(s));
    }
    __device__ __forceinline__ Dual<T> operator+=(const Dual<T>& x) const { return (*this = (load() + x)); }
    __device__ __forceinline__ Dual<T> operator-=(const Dual<T>& x) const { return (*this = (load() - x)); }
    __device__ __forceinline__ Dual<T> operator*=(const Dual<T>& x) const { return (*this = (load() * x)); }
    __device__ __forceinline__ Dual<T> operator/=(const Dual<T>& x) const { return (*this = (load() / x)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ Dual<T> operator+=(U s) const { return (*this = (load() + Dual<T>(s))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ Dual<T> operator-=(U s) const { return (*this = (load() - Dual<T>(s))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ Dual<T> operator*=(U s) const { return (*this = (load() * Dual<T>(s))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ Dual<T> operator/=(U s) const { return (*this = (load() / Dual<T>(s))); }
};

template <typename T>
struct DualTrackedPtr {
    const T* vin;
    const T* din;
    T* vout;
    T* dout;
    DualTrackSlot<T> slot;
    uint32_t cur_gen;
    size_t base_off;

    __device__ __forceinline__ DualTrackedRef<T> operator[](size_t i) const {
        return DualTrackedRef<T>{vin, din, vout, dout, slot, cur_gen, base_off + i};
    }
    __device__ __forceinline__ DualTrackedPtr operator+(size_t off) const {
        return DualTrackedPtr{vin, din, vout, dout, slot, cur_gen, base_off + off};
    }
};

struct WriteLogEntry {
    uint32_t slot_id;
    uint32_t pad;
    uint64_t elem_idx;
};

template <typename T>
struct RevTrackSlot {
    uint32_t* gen;
    uint32_t* node;
    T* val;
    T* adj;
};

template <typename T>
struct RevWriteLog {
    WriteLogEntry* entries;
    size_t base;
    uint32_t count;
    uint32_t cap;
    int* overflow;
    RevTrackSlot<T>* slots;
    uint32_t cur_gen;
    RevTape<T>* tape;

    __device__ __forceinline__ void record_write(uint32_t slot_id, uint64_t elem_idx) {
        if (count < cap) {
            entries[base + count] = WriteLogEntry{slot_id, 0u, elem_idx};
            count++;
        } else if (overflow) {
            atomicExch(overflow, 1);
        }
    }

    __device__ __forceinline__ void flush_and_seed() {
        if ((tape && tape->overflow && *tape->overflow) || (overflow && *overflow)) {
            return;
        }
        for (uint32_t w = 0; w < count; ++w) {
            const WriteLogEntry& e = entries[base + w];
            RevTrackSlot<T>& s = slots[e.slot_id];
            T g = s.adj ? s.adj[e.elem_idx] : T(0);
            if (s.adj) s.adj[e.elem_idx] = T(0);
            uint32_t nidx = s.node[e.elem_idx];
            if (nidx != AD_NONE && g != T(0)) {
                tape->seed(nidx, g);
            }
        }
    }
};

// Destructor order in C++ is LIFO: declare _ad_guard FIRST, _ad_track_guard SECOND.
// On return/exit: _ad_track_guard.~() flushes & zeroes written adj & seeds tape,
// THEN _ad_guard.~() runs tape.reverse() to accumulate dJ/din into grad_inputs.
template <typename T>
struct RevTrackGuard {
    RevWriteLog<T>* log;
    __device__ __forceinline__ ~RevTrackGuard() {
        if (log) log->flush_and_seed();
    }
};

template <typename T>
struct RevTrackedRef {
    const T* vin;
    T* vout;
    RevWriteLog<T>* wlog;
    uint32_t slot_id;
    uint32_t arr_id;
    size_t idx;

    __device__ __forceinline__ RevVar<T> load() const {
        RevTrackSlot<T>& s = wlog->slots[slot_id];
        if (s.gen[idx] == wlog->cur_gen) {
            return RevVar<T>(s.val[idx], s.node[idx], s.node[idx] != AD_NONE ? wlog->tape : nullptr);
        }
        if (arr_id != AD_NONE && vin) {
            return wlog->tape->input(arr_id, (uint64_t)idx, vin[idx]);
        }
        return RevVar<T>(vin ? vin[idx] : T(0), AD_NONE, nullptr);
    }
    __device__ __forceinline__ operator RevVar<T>() const { return load(); }
    __device__ __forceinline__ explicit operator int() const { return static_cast<int>(load().v); }

    __device__ __forceinline__ RevVar<T> operator=(const RevVar<T>& x) const {
        RevTrackSlot<T>& s = wlog->slots[slot_id];
        if (s.gen[idx] != wlog->cur_gen) {
            s.gen[idx] = wlog->cur_gen;
            wlog->record_write(slot_id, (uint64_t)idx);
        }
        s.node[idx] = x.idx;
        s.val[idx] = x.v;
        if (vout) vout[idx] = x.v;
        return x;
    }
    __device__ __forceinline__ RevVar<T> operator=(const RevTrackedRef<T>& other) const {
        return (*this = other.load());
    }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator=(U s) const {
        return (*this = RevVar<T>(s));
    }
    __device__ __forceinline__ RevVar<T> operator+=(const RevVar<T>& x) const { return (*this = (load() + x)); }
    __device__ __forceinline__ RevVar<T> operator-=(const RevVar<T>& x) const { return (*this = (load() - x)); }
    __device__ __forceinline__ RevVar<T> operator*=(const RevVar<T>& x) const { return (*this = (load() * x)); }
    __device__ __forceinline__ RevVar<T> operator/=(const RevVar<T>& x) const { return (*this = (load() / x)); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator+=(U s) const { return (*this = (load() + RevVar<T>(s))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator-=(U s) const { return (*this = (load() - RevVar<T>(s))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator*=(U s) const { return (*this = (load() * RevVar<T>(s))); }
    template <typename U, typename = typename enable_if<is_arith<U>::value>::type>
    __device__ __forceinline__ RevVar<T> operator/=(U s) const { return (*this = (load() / RevVar<T>(s))); }
};

template <typename T>
struct RevTrackedPtr {
    const T* vin;
    T* vout;
    RevWriteLog<T>* wlog;
    uint32_t slot_id;
    uint32_t arr_id;
    size_t base_off;

    __device__ __forceinline__ RevTrackedRef<T> operator[](size_t i) const {
        return RevTrackedRef<T>{vin, vout, wlog, slot_id, arr_id, base_off + i};
    }
    __device__ __forceinline__ RevTrackedPtr operator+(size_t off) const {
        return RevTrackedPtr{vin, vout, wlog, slot_id, arr_id, base_off + off};
    }
};

// ============================================================================
// Binary & Unary Operators for Ref Proxies
// ============================================================================
#define AD_DEFINE_REF_OPS(RefT, ValT) \
template <typename T> __device__ __forceinline__ ValT<T> operator-(const RefT<T>& a) { return -ValT<T>(a); } \
template <typename T> __device__ __forceinline__ ValT<T> operator+(const RefT<T>& a) { return +ValT<T>(a); } \
template <typename T> __device__ __forceinline__ ValT<T> operator+(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) + ValT<T>(b); } \
template <typename T> __device__ __forceinline__ ValT<T> operator-(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) - ValT<T>(b); } \
template <typename T> __device__ __forceinline__ ValT<T> operator*(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) * ValT<T>(b); } \
template <typename T> __device__ __forceinline__ ValT<T> operator/(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) / ValT<T>(b); } \
template <typename T> __device__ __forceinline__ ValT<T> operator+(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) + b; } \
template <typename T> __device__ __forceinline__ ValT<T> operator-(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) - b; } \
template <typename T> __device__ __forceinline__ ValT<T> operator*(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) * b; } \
template <typename T> __device__ __forceinline__ ValT<T> operator/(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) / b; } \
template <typename T> __device__ __forceinline__ ValT<T> operator+(const ValT<T>& a, const RefT<T>& b) { return a + ValT<T>(b); } \
template <typename T> __device__ __forceinline__ ValT<T> operator-(const ValT<T>& a, const RefT<T>& b) { return a - ValT<T>(b); } \
template <typename T> __device__ __forceinline__ ValT<T> operator*(const ValT<T>& a, const RefT<T>& b) { return a * ValT<T>(b); } \
template <typename T> __device__ __forceinline__ ValT<T> operator/(const ValT<T>& a, const RefT<T>& b) { return a / ValT<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> operator+(const RefT<T>& a, U b) { return ValT<T>(a) + b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> operator-(const RefT<T>& a, U b) { return ValT<T>(a) - b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> operator*(const RefT<T>& a, U b) { return ValT<T>(a) * b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> operator/(const RefT<T>& a, U b) { return ValT<T>(a) / b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> operator+(U a, const RefT<T>& b) { return a + ValT<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> operator-(U a, const RefT<T>& b) { return a - ValT<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> operator*(U a, const RefT<T>& b) { return a * ValT<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> operator/(U a, const RefT<T>& b) { return a / ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator<(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) < ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator<=(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) <= ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator>(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) > ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator>=(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) >= ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator==(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) == ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator!=(const RefT<T>& a, const RefT<T>& b) { return ValT<T>(a) != ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator<(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) < b; } \
template <typename T> __device__ __forceinline__ bool operator<=(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) <= b; } \
template <typename T> __device__ __forceinline__ bool operator>(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) > b; } \
template <typename T> __device__ __forceinline__ bool operator>=(const RefT<T>& a, const ValT<T>& b) { return ValT<T>(a) >= b; } \
template <typename T> __device__ __forceinline__ bool operator<(const ValT<T>& a, const RefT<T>& b) { return a < ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator<=(const ValT<T>& a, const RefT<T>& b) { return a <= ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator>(const ValT<T>& a, const RefT<T>& b) { return a > ValT<T>(b); } \
template <typename T> __device__ __forceinline__ bool operator>=(const ValT<T>& a, const RefT<T>& b) { return a >= ValT<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator<(const RefT<T>& a, U b) { return ValT<T>(a) < b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator<=(const RefT<T>& a, U b) { return ValT<T>(a) <= b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator>(const RefT<T>& a, U b) { return ValT<T>(a) > b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator>=(const RefT<T>& a, U b) { return ValT<T>(a) >= b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator==(const RefT<T>& a, U b) { return ValT<T>(a) == b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator!=(const RefT<T>& a, U b) { return ValT<T>(a) != b; } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator<(U a, const RefT<T>& b) { return a < ValT<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator<=(U a, const RefT<T>& b) { return a <= ValT<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator>(U a, const RefT<T>& b) { return a > ValT<T>(b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ bool operator>=(U a, const RefT<T>& b) { return a >= ValT<T>(b); } \
template <typename T> __device__ __forceinline__ ValT<T> sqrtf(const RefT<T>& a) { return sqrt(ValT<T>(a)); } \
template <typename T> __device__ __forceinline__ ValT<T> expf(const RefT<T>& a) { return exp(ValT<T>(a)); } \
template <typename T> __device__ __forceinline__ ValT<T> logf(const RefT<T>& a) { return log(ValT<T>(a)); } \
template <typename T> __device__ __forceinline__ ValT<T> fabsf(const RefT<T>& a) { return fabs(ValT<T>(a)); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> powf(const RefT<T>& a, U b) { return pow(ValT<T>(a), b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> fmaxf(const RefT<T>& a, U b) { return fmax(ValT<T>(a), b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> fminf(const RefT<T>& a, U b) { return fmin(ValT<T>(a), b); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> fmaxf(U a, const RefT<T>& b) { return fmax(a, ValT<T>(b)); } \
template <typename T, typename U, typename = typename enable_if<is_arith<U>::value>::type> __device__ __forceinline__ ValT<T> fminf(U a, const RefT<T>& b) { return fmin(a, ValT<T>(b)); } \
template <typename T> __device__ __forceinline__ ValT<T> fmaxf(const RefT<T>& a, const ValT<T>& b) { return fmax(ValT<T>(a), b); } \
template <typename T> __device__ __forceinline__ ValT<T> fminf(const RefT<T>& a, const ValT<T>& b) { return fmin(ValT<T>(a), b); } \
template <typename T> __device__ __forceinline__ ValT<T> fmaxf(const ValT<T>& a, const RefT<T>& b) { return fmax(a, ValT<T>(b)); } \
template <typename T> __device__ __forceinline__ ValT<T> fminf(const ValT<T>& a, const RefT<T>& b) { return fmin(a, ValT<T>(b)); } \
template <typename T> __device__ __forceinline__ ValT<T> fmaxf(const RefT<T>& a, const RefT<T>& b) { return fmax(ValT<T>(a), ValT<T>(b)); } \
template <typename T> __device__ __forceinline__ ValT<T> fminf(const RefT<T>& a, const RefT<T>& b) { return fmin(ValT<T>(a), ValT<T>(b)); }

AD_DEFINE_REF_OPS(DualInOutRef, Dual)
AD_DEFINE_REF_OPS(RevInOutRef, RevVar)
AD_DEFINE_REF_OPS(DualTrackedRef, Dual)
AD_DEFINE_REF_OPS(RevTrackedRef, RevVar)

#undef AD_DEFINE_REF_OPS

template <typename T> __device__ __forceinline__ long lroundf(const Dual<T>& x) { return ::lround((double)x.v); }
template <typename T> __device__ __forceinline__ long lroundf(const RevVar<T>& x) { return ::lround((double)x.v); }
template <typename T> __device__ __forceinline__ long lroundf(const DualTrackedRef<T>& x) { return ::lround((double)x.load().v); }
template <typename T> __device__ __forceinline__ long lroundf(const RevTrackedRef<T>& x) { return ::lround((double)x.load().v); }
template <typename T> __device__ __forceinline__ long lroundf(const DualInOutRef<T>& x) { return ::lround((double)Dual<T>(x).v); }
template <typename T> __device__ __forceinline__ long lroundf(const RevInOutRef<T>& x) { return ::lround((double)RevVar<T>(x).v); }

} // namespace ad
