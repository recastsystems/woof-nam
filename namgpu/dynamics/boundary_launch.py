"""Launch geometry for the regional ADV1 and ADV2 boundary strips.

With the fast kernels (on by default from 0.3.2; ``NAMGPU_FAST_KERNELS=0`` runs the rectangle) the three boundary kernels are launched over the
boundary strips only (``lnsad + 2`` cells wide on each side) instead of the whole (i, j, l) rectangle. Each thread
still does one point's work with the kernel's own predicates, so the result is the same; at 954 x 835 x 60 with
lnsad = 7 a launch issues 1,920,000 threads where the rectangle issues 48,384,000. Unset (the default), every
launch is the rectangle it always was.
"""
from namgpu import kernels, slab
from namgpu.kernels import FAST_KERNELS_ENV, fast_kernels  # noqa: F401  (the shared switch; tests read both)


def launch_shape(ctx, lnsad):
    im, jm, lm = int(ctx.grid.im), int(ctx.grid.jm), int(ctx.grid.lm)
    # The V-grid north/east strips start one cell farther in than the H-grid strips.
    width = lnsad + 2
    # A recorded forward launch supplies the adjoint's rectangular grid. A row
    # slab can contain global boundary rows at a different local offset.
    if (not fast_kernels() or kernels.LAUNCH_HOOK is not None or slab.get(ctx) is not None or width <= 0
            or 2 * width >= min(im, jm)):
        return kernels.grid_2d(im, jm, lm), kernels.BLOCK_2D
    cells = 2 * width * (im + jm - 2 * width)
    threads = 128
    return ((cells + threads - 1) // threads, 1, lm), (threads, 1, 1)
