# SPDX-License-Identifier: Apache-2.0
"""One tile's device storage for a serial pass over equal-width column suites.

A scheme can retain an array from construction and check its identity on every
call. Allocate the arrays at stable addresses, then exchange their contents in
stream order. Each tile has its own host image of the columns carried between
steps. Small fields (surface, soil, static data) stay on the card.
"""
from __future__ import annotations

import contextlib
import weakref

from namgpu import mapped


def _aligned(size):
    return (size + 255) & ~255


class _Lease:
    """The tile's arrays keep this object alive, including any views."""

    def __init__(self, block):
        self.block = block


class TileStore:
    def __init__(self, cp, width, levels):
        self.cp = cp
        self.width = width
        self.levels = levels
        self.host_bytes = 0
        self.slots = {}
        self.images = {}
        self.load = []
        self.save = []
        self.targets = {}
        self._owners = {}
        self._transient = set()

    @contextlib.contextmanager
    def build(self, shared):
        """Share equal-size column allocations across constructors, never within one.

        Blocks are indexed by allocation size and occurrence within this tile.
        A different allocation order changes no tile's image or layout.
        """
        cp = self.cp
        allocate = cp.cuda.get_allocator()
        stride = self.width * 4
        face = self.levels * (self.width + 1) * 4
        counts = {}
        leases = {}
        device = cp.cuda.runtime.getDevice()

        def reserve(size):
            if not size or size < (self.levels - 1) * stride or (size % stride and size != face):
                return allocate(size)
            index = counts.get(size, 0)
            counts[size] = index + 1
            key = size, index
            if key not in shared:
                shared[key] = allocate(size)
            block = shared[key]
            owner = _Lease(block)
            leases[block.ptr] = (weakref.ref(owner), size)
            memory = cp.cuda.UnownedMemory(block.ptr, size, owner, device)
            return cp.cuda.MemoryPointer(memory, 0)

        with cp.cuda.using_allocator(reserve):
            yield
        # Construction can replace several full fields or discard temporary
        # arrays. Skip those copies, but retain every live block even if its
        # original array is later replaced in the driver's first step.
        for ptr, (ref, size) in leases.items():
            owner = ref()
            if owner is not None:
                self.slots[ptr] = (owner.block, size)
                self._owners[ptr] = ref

    def bind(self, seam, *, keep_outputs=True):
        """Take a private copy, excluding inputs overwritten in full by phase one."""
        state = seam._state
        fresh = (*seam._species_buffers.values(), *seam._in.values(), state.w, state.alt, state.php,
                 seam._gf_rthdynten, seam._gf_rqvdynten)
        overwritten = {(x.data.ptr, x.nbytes) for x in fresh if x.flags.c_contiguous}
        outputs = {(x.data.ptr, x.nbytes) for x in seam._out.values() if x.flags.c_contiguous}
        keep = {x.data.mem.ptr for x in seam._restart_manifest().values() if isinstance(x, self.cp.ndarray)}
        persistent = [(ptr, size) for ptr, (_, size) in self.slots.items()
                      if (ptr, size) not in overwritten or ptr in keep]
        if not keep_outputs:
            # Phase one writes every output, including zeros for absent rates.
            # The caller consumes all of them before the next tile. They are
            # part of a restart archive even though integration never reads
            # the preceding call's values. Preserve them for archive users.
            self._transient = {p for p, n in persistent if (p, n) in outputs}
            persistent = [(p, n) for p, n in persistent if p not in self._transient]
        # One allocation per tile. Preserve the device alignment for typed views.
        self.host_bytes = sum(_aligned(size) for _, size in persistent)
        storage = mapped.empty(self.host_bytes, dtype="uint8")
        offset = 0
        for ptr, size in persistent:
            host = storage[offset:offset + size]
            offset += _aligned(size)
            self.images[ptr] = host
            self.save.append((host.data.ptr, ptr, size))
            if (ptr, size) not in overwritten and (ptr, size) not in outputs:
                self.load.append((ptr, host.data.ptr, size))

        # The driver replaces these dataclasses when their scheme runs. Reuse
        # the dedicated stacks it allocated for them at construction. Several
        # inactive components can alias one zero block. Leave those alone.
        arrays = {}
        for name in ("pbl_tendencies", "cumulus_tendencies", "radiation_tendencies"):
            rates = getattr(seam._driver, name, None)
            if rates is not None:
                for key, x in vars(rates).items():
                    if isinstance(x, self.cp.ndarray) and x.data.mem.ptr in self.images:
                        arrays.setdefault(x.data.mem.ptr, []).append((name, key, x))
        for group in arrays.values():
            if len(group) == 1:
                name, key, x = group[0]
                if x.flags.c_contiguous and x.nbytes == self.images[x.data.mem.ptr].size:
                    self.targets[name, key] = x
        self._copy(self.save)

    def _copy(self, copies):
        runtime = self.cp.cuda.runtime
        stream = self.cp.cuda.get_current_stream().ptr
        for dest, src, size in copies:
            runtime.memcpyAsync(dest, src, size, runtime.memcpyDefault, stream)

    @contextlib.contextmanager
    def active(self, seam, *, restoring=False):
        """Restore this tile just before its turn, save before reusing the buffers."""
        self._copy(self.load)
        yield
        if not restoring:
            for (name, key), target in self.targets.items():
                rates = getattr(seam._driver, name)
                src = getattr(rates, key, None)
                if src is not None and src.shape == target.shape and src.dtype == target.dtype and src is not target:
                    target[...] = src
                    setattr(rates, key, target)
        if self._owners:
            # First use may replace constructor defaults with persistent scheme
            # arrays. No array or subview can refer to a dead lease, even if
            # another tile is still using the same backing allocation.
            dead = {ptr for ptr, ref in self._owners.items() if ref() is None}
            self.load = [op for op in self.load if op[0] not in dead]
            self.save = [op for op in self.save if op[1] not in dead]
            self._owners.clear()
        self._copy(self.save)

    def view(self, array):
        """Expose this tile's private copy, including subviews, for restart writers."""
        if not isinstance(array, self.cp.ndarray):
            return array
        if array.data.mem.ptr in self._transient:
            raise ValueError("cold forecast tile does not retain phase-one outputs for restart")
        host = self.images.get(array.data.mem.ptr)
        if host is None:
            return array
        offset = array.data.ptr - array.data.mem.ptr
        return self.cp.ndarray(array.shape, array.dtype, memptr=host.data + offset, strides=array.strides)


def memory_rows(sc):
    """Named allocations at a step boundary, counted once across aliases and tiles.

    The device column uses the memory object's size (which can include allocator
    rounding). The host column counts pinned images including alignment. A
    shared device stack can have many different host images. Excludes the NMMB
    state, scheme tables, borrowed arena and transient work during the step.
    """
    rows, seen, staged = {}, set(), set()

    def add(name, ptr, size, store=None):
        host = 0
        if store is not None and ptr in store.images:
            image = store.images[ptr]
            if image.data.ptr not in staged:
                staged.add(image.data.ptr)
                host = _aligned(image.nbytes)
        if ptr in seen and not host:
            return
        row = rows.setdefault(name, dict(array=name, copies=0, device_bytes=0, host_bytes=0))
        if ptr not in seen:
            seen.add(ptr)
            row["copies"] += 1
            row["device_bytes"] += int(size)
        row["host_bytes"] += int(host)

    def arrays(prefix, fields, store=None):
        for key, value in fields.items():
            mem = getattr(getattr(value, "data", None), "mem", None)
            if mem is not None and mem.size:
                add(f"{prefix}/{key}", mem.ptr, mem.size, store)

    for name in ("a", "snap", "_dh"):
        arrays("adapter/" + name, getattr(sc.col, name))
    arrays("adapter", vars(sc.col))
    arrays("adapter/vertical", dict(enumerate(sc.col._vc)))
    arrays("shade", sc._shadows or {})
    arrays("shade", {"terrain": getattr(sc, "_ground", None)})
    for seam, store in zip(sc.seams, sc.stores):
        arrays("suite", seam._restart_manifest(), store)
        arrays("suite/input", seam._in, store)
        arrays("suite/species", seam._species_buffers, store)
        arrays("suite/scalar", seam._scalar_out, store)
        arrays("suite/work", seam._state._scratch, store)
        arrays("suite/state", vars(seam._state), store)
        arrays("suite/driver", vars(seam._driver), store)
        arrays("suite", vars(seam), store)
        if store is not None:
            for ptr, (_, size) in store.slots.items():
                add("suite/reserved", ptr, size, store)
    return sorted(rows.values(), key=lambda row: (-row["device_bytes"], row["array"]))


def write_report(sc, path):
    """Write the optional, first-call allocation report without replacing older data."""
    import json
    from pathlib import Path

    rows = memory_rows(sc)
    receipt = dict(call=int(sc.calls), step=int(sc.ctx.ntimestep), grid=[sc.im, sc.jm, sc.nz],
                   tiles=sc.receipt["tiles"], arena_bytes=int(sc.arena), rows=rows,
                   upload_bytes=sum(n for t in sc.stores if t for _, _, n in t.load),
                   download_bytes=sum(n for t in sc.stores if t for _, _, n in t.save),
                   device_bytes=sum(r["device_bytes"] for r in rows),
                   host_bytes=sum(r["host_bytes"] for r in rows))
    try:
        with Path(path).open("x", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
            f.write("\n")
    except FileExistsError:
        print(f"phys-column-suite: keeping existing memory report {path}", flush=True)
