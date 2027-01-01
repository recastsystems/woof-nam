"""The suite's process: the released arithmetic unless a test asks otherwise.

THE BREAKAGE THIS PREVENTS. The card tests hold the fast kernels to the released kernels word for word
(NAMGPU_FAST_KERNELS against =0). From 0.3.3 the binary32 physics (NAMGPU_FAST_MATH level 1) is the default and moves
the words, so with it on those tests would read its rounding as a defect in the fast kernels. A test of the default
itself clears the variable (tests/test_fast_math_switch.py, tests/test_fast_profile.py); the real-state test runs
the default in its own process (tests/test_fast_paths_real_state_gpu.py). An operator who sets the variable keeps it.
"""
import os

os.environ.setdefault("NAMGPU_FAST_MATH", "0")

# a script for a card, run by hand; its name fits pytest and it asks for the card on import
collect_ignore = ["run_swrad_test.py"]
