"""A known pattern behind every array on the card, looked at when the array is given back and at the end of the run.

    WOOF_NAM_CARD_GUARD=found.jsonl NAMGPU_CUDA_GRAPHS=0 PYTHONPATH=tools/card_guard woof-nam nest ...

Python loads this file by its name (sitecustomize) in the command and in every process it starts. A kernel that writes past
the end of an array changes the 4 KiB behind it: found.jsonl then gets one line with the array's size, the source lines that
asked for it and the first byte that changed. The last line of each process counts the arrays taken and looked at. Without
the variable nothing is loaded. The run is slower (the card is waited for at every array) and its forecast is unchanged.
CUDA graphs are off, because a graph being recorded cannot wait for the card. tests/test_card_array_guard_gpu.py runs it."""
import os

if os.environ.get("WOOF_NAM_CARD_GUARD"):
    import atexit, json, sys, weakref
    import numpy as np
    import cupy as cp
    from cupy.cuda import memory as cm, runtime as rt
    G, PAT, OUT = 4096, 0xA5, os.environ["WOOF_NAM_CARD_GUARD"]
    want = np.full(G, PAT, np.uint8); live = weakref.WeakSet(); n = dict(taken=0, looked=0, hit=0, not_looked=0)

    def where():
        f, out = sys._getframe(2), []
        while f is not None and len(out) < 7:
            p = f.f_code.co_filename
            if "/namgpu/" in p or "/gpuwm/" in p: out.append(f"{p.split('/namgpu/')[-1].split('/gpuwm/')[-1]}:{f.f_lineno} {f.f_code.co_name}")
            f = f.f_back
        return out

    class Mem(cm.BaseMemory):
        def __init__(self, inner, size):
            self.inner, self.ptr, self.size, self.device_id, self.at = inner, inner.ptr, size, inner.device_id, where()
            live.add(self)

        def look(self, when):
            host = np.empty(G, np.uint8)
            try: rt.deviceSynchronize(); rt.memcpy(host.ctypes.data, self.ptr + self.size, G, rt.memcpyDeviceToHost)
            except Exception: n["not_looked"] += 1; return
            n["looked"] += 1
            if not np.array_equal(host, want):
                n["hit"] += 1; bad = np.flatnonzero(host != want)
                with open(OUT, "a") as f: f.write(json.dumps(dict(past_end_of=int(self.size), first=int(bad[0]), bytes=int(bad.size), taken_at=self.at, seen=when)) + "\n")
                try: rt.memset(self.ptr + self.size, PAT, G)
                except Exception: pass

        def __del__(self):
            try: self.look(where()[:3])
            except Exception: pass
            self.inner = None

    def wrap(malloc):
        if malloc is None or getattr(malloc, "guarded", False): return malloc
        def guarded(size):
            if not size: return malloc(size)
            p = malloc(size + G); n["taken"] += 1
            try: rt.deviceSynchronize(); rt.memset(p.ptr + size, PAT, G)
            except Exception: return p
            return cm.MemoryPointer(Mem(p, size), 0)
        guarded.guarded = True; guarded.plain = malloc
        return guarded
    real_set, real_using = cp.cuda.set_allocator, cp.cuda.using_allocator
    def set_allocator(a=None): return real_set(wrap(a))
    def using_allocator(a=None): return real_using(wrap(a))
    cp.cuda.set_allocator, cp.cuda.using_allocator = set_allocator, using_allocator
    set_allocator(cp.get_default_memory_pool().malloc)

    @atexit.register
    def end():
        for m in list(live): m.look("end")
        if n["taken"]:
            with open(OUT, "a") as f: f.write(json.dumps({"summary": n, "argv": " ".join(sys.argv)[:120]}) + "\n")

    # the forecast's process ends with os._exit, which skips atexit: its arrays are looked at first
    real_exit = os._exit
    def _exit(code):
        try: end()
        finally: real_exit(code)
    os._exit = _exit
