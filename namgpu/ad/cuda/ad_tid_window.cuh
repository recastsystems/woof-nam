// Thread windows for the reverse-mode column kernels of the NAM default suite (namgpu/ad/kernels/nam_default).
// SPDX-License-Identifier: Apache-2.0 (original woof-nam code)
//
// A per-thread tape is sized per thread, so a launch over a large domain may need more tape than a card holds.
// The launcher then runs the same launch several times, each time over one window of consecutive threads
// [ad_tid_base, ad_tid_base + _ad_tape_max_threads): threads outside the window return at once, and a thread
// inside it uses tape slot (flat thread id - ad_tid_base). One window covering every thread is the plain launch.
// The loader puts `if (!ad::ad_in_tid_window(_ad_tape_max_threads)) return;` before each kernel's tape and uses
// ad::ad_window_tid() where the kernel took ad::ad_flat_tid() for its tape and write log; it refuses to load a
// kernel file where it does not find exactly those two places per kernel.
#pragma once

extern "C" {
__device__ unsigned long long ad_tid_base = 0ULL;
__device__ unsigned long long ad_frame_scratch = 0ULL;
}

namespace ad {
__device__ __forceinline__ size_t ad_window_tid() {
    return ad_flat_tid() - (size_t)ad_tid_base;
}
// A kernel's frame: the arrays that were locals of its column routine, kept in pool scratch (one frame per thread
// of the window, at ad_frame_scratch) so the driver does not reserve them on every thread's stack. As locals the
// active arrays were default-constructed at every launch (value 0, no tape node); the scratch holds what the last
// launch left. construct() writes that default into every active element, so an element read before it is written
// is what it was on the stack. THE BREAKAGE WITHOUT IT: a stale element carries another launch's tape index, and an
// operation on it records a derivative into that node of this launch's tape.
template <typename FrameT>
__device__ __forceinline__ FrameT* ad_window_frame() {
    FrameT* f = reinterpret_cast<FrameT*>(ad_frame_scratch) + ad_window_tid();
    f->construct();
    return f;
}
// construct() of a frame whose first n_bytes are arrays of ElemT and nothing else
template <typename ElemT>
__device__ __forceinline__ void ad_frame_construct(void* frame, size_t n_bytes) {
    ElemT* p = reinterpret_cast<ElemT*>(frame);
    const ElemT z;
    const size_t n = n_bytes / sizeof(ElemT);
    for (size_t i = 0; i < n; ++i) p[i] = z;
}
__device__ __forceinline__ bool ad_in_tid_window(size_t n_window) {
    const size_t t = ad_flat_tid();
    return t >= (size_t)ad_tid_base && t < (size_t)ad_tid_base + n_window;
}
}  // namespace ad
