# SPDX-License-Identifier: Apache-2.0
"""The released kernels are still what the proof mode and the adjoint compile. CPU only.

Every kernel file the 0.3.2 fast paths touch carries them in marked blocks (``#ifdef D`` / ``#else  // D`` /
``#endif  // D`` for NAMGPU_FAST_KERNELS, NAMGPU_FAST_MATH, FER_NODSS): with those defines off the compiler reads the
0.3.1 text of the file byte for byte (namgpu.kernels.default_text). That is the text of NAMGPU_FAST_KERNELS=0, of a
step namgpu.ad records, and the text the generated adjoint kernels pin.

What it prevents: a fast-path edit that leaks into the released kernels (the proof mode or the adjoint would then run
code nobody checked against 0.3.1), and a block written in a form default_text cannot strip.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("WOOF_NAM_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(ROOT))

import namgpu  # noqa: E402
from namgpu import kernels  # noqa: E402

KDIR = Path(namgpu.__file__).resolve().parent / "kernels"

#: sha256 of default_text(file) as released in recast-woof-nam 0.3.1, for every file the fast paths of 0.3.2 touch
RELEASED_031 = {
    "bnd_bocoh_blend.cu": "0b8dcefecd614e562ae2f4cff74337d804797dfda9a1985718234db851e2c3e1",
    "drv_rdtemp.cu": "3196773bad71cd77259d704aba41fc5b7aa3712e54a891c696d69936d20185b4",
    "drv_tqadjust.cu": "8a1ff5711d26056365e1126ad2541c18236c3dd0e04208c002f0bf5810f8dfc3",
    "dyn_adv1_coriolis.cu": "6d4db6904cba87f0eb8121102bdd7466689c3e4091e9c60b212fb21fc701253f",
    "dyn_adv1_horiz_uv.cu": "0618c49fb26c92330bd773bef44349b9f24f2b27b95764bef5f74724959911a3",
    "dyn_adv1_vert_t.cu": "c5be410873f6473e216b18f22a7129675720d13e61a3cff88c13711bcd79ea26",
    "dyn_adv1_vert_uv.cu": "225acef726048a5f2c109621386bc4c707d943ea42c23c74806c0ce623205b1b",
    "dyn_adv2_horiz.cu": "e8144cb99423a939b527854106ccb67a3c468b4470d59a69bfc6cd46a7056124",
    "dyn_adv2_q2_mid.cu": "65daec657e8bed4744e6d1ac52ca082d1a5f6091fc8fd2861bdeaf1ab4f52fbf",
    "dyn_adv2_vert.cu": "f6669f9a8e10416c995a0f97b4933c205931b1af9f314424d7f00d60e9189980",
    "dyn_mono_fix.cu": "219f6d61872edd79933e3a0343382b4d0c543e32cbc2e1114b7d28a66f9dfbe7",
    "dyn_mono_global_sum.cu": "a50a0f25d239d282d1847fd23b1e9d31df9459237e8b62a56b73bb781c1a7912",
    "dyn_updates.cu": "53616a9dab9ba5ab8759906ed8949ddd3baafe7cf19ea9a17492036a05c68bbe",
    "dyn_hdiff_apply.cu": "d0128f5555aa696727a29b7c12bdb0ce6ebd5b319cc7495543f169da3fdcfa34",
    "dyn_pgforce_geopot.cu": "efcc0887c3072e9ac09c305668b455672852c2f44df69129cc2dcc9a7fe54936",
    "dyn_pgforce_uvupdate.cu": "09356cc98df41b337d3bab6a2c1b96f3d7f37366520f5ae7aeaedc01d6dd27e7",
    "phys_bmj_bmjdrv.cu": "6e6d7ac2caa95821ce6dc6298314835e0f680fed86a3068da029bcb4d962365d",   # NAMGPU_PINNED_FMA
    "phys_fer_column.cuh":"25620f719819b37de848e0a94d8e6d5daa3472fca6bf05a7fbfff97041593a8a",
    "phys_fer_condense.cu": "802c4477e0393f75a2b147d80df187598e22cb2a7f8dc30c56e0a13e2e6ef11b",
    "phys_fer_deposit.cu": "07c4fd882a7330042e739bddb085fe048b4bfa7e0512fe5dae970220928f6a26",
    "phys_gf_gf.cu": "7dc6b7901ea11d0df54065a07ceae80d4a57c8825ba049f7f0d1b7521ac052e1",
    "phys_gwd_col.cuh": "bafc6e078b03b93fdc0dcf2f81daf21b787bbac1b838fc49da6f99d0c83dd3a3",
    "phys_gwd_col_blocking.cu": "4560012fc2b85b8e65539e2d70f4f86210230cef60649d63d4e87aaa6d33569d",
    "phys_gwd_col_wave.cu": "02ed5f1fa64e2c2b4bf7c1f659679013f88f8faba000c81d3927948e8b4190d0",
    "phys_gwd_driver.cu": "c7dc80ba9cb372875847aa547e6269ba59ba8f9894051d376e849f5761383c41",
    "phys_rrtm_aer_property.cu": "000f6edb483129477e0b26bb90445f8d1f21313ff2a0a6d8a246c8d4963f4bd4",
    "phys_rrtm_driver_call.cu": "c8e44f2cce6290b40cd023aeb1750d6d2afea76921427fb87b9b20ff657660dc",
    "phys_rrtm_lw_lwrad.cu": "816c7936a35b6189b7ff7d6f9a3c0c03fca23b2add1730dcc38affc86ca8aae4",
    "phys_rrtm_lw_taugb07.cu": "f5ce112d47bb5d2acf64c73ad835a8aefc3eff1095e721a57ce35c0ff3a319f3",
    "phys_rrtm_sw_spcvrtc.cu": "eadd8b60ca68a39b4613ac65e0bd6834c52ce1dbdda009cd83e1cdd645f52773",
    "phys_rrtm_sw_swrad.cu": "abd3ed0726dc39593bef4c0e00cc320eccc18c238221a406dedd812be52e551d",
    "phys_sfclayrev.cu": "b97681ea13a8f91b94c2e08bd8e137e82eb8ec4aa92653ac8a3de6915e35d4c8",
    "phys_ugwp_oro.cu": "7b9e03ea9f0696cb0a5abba5016ec32a901103256a3d706c5afffa1afffb53d4",
    "phys_ysu_column.cu": "72316cf83a0913fb4fbd5fb005f23ccc703aae7693edf982c8800db74db273f3",
    "rrtm_lw_rtrnmr_bands.cu": "23c299c3c89332651a66e6677ac95c237d67c5aa81f57c26baa98ee061db1f0f",
    "rrtm_sw_spcvrtc_bands.cuh": "318f67a28bc5bdd123a30fde46f0e690c003b2c42dae8498bfd8c12e60eab672",
    "rrtm_sw_transpose.cu": "0f6b5169292f2c5ddb89dd645946fe895943b54516e91744bca3ceddba572262",
}

#: files that only a fast switch compiles (each names its switch in its first lines or its loader)
FAST_ONLY = ("phys_fer_fer_hires_fast.cu", "phys_myj_myjpbl_fm.cu", "phys_bmj_bmjdrv_fm.cu", "phys_bmj_column_fm.cuh",
             "suite_column_bridge.cu")


@pytest.mark.parametrize("name", sorted(RELEASED_031))
def test_fast_defines_off_read_the_031_text(name):
    text = (KDIR / name).read_bytes().decode("utf-8")
    got = hashlib.sha256(kernels.default_text(text).encode("utf-8")).hexdigest()
    assert got == RELEASED_031[name], f"{name}: with the fast defines off the compiler would read other text than 0.3.1's"


def test_every_kernel_file_is_well_formed():
    for p in sorted(KDIR.glob("*.cu*")):
        kernels.default_text(p.read_bytes().decode("utf-8"))      # raises on a marked block left open


def test_marked_blocks_name_their_close():
    """A fast block closes with its own name: a bare #endif would end it where default_text cannot see."""
    for p in sorted(KDIR.glob("*.cu*")):
        lines = [ln.strip() for ln in p.read_bytes().decode("utf-8").splitlines()]
        for d in ("NAMGPU_FAST_KERNELS", "NAMGPU_FAST_MATH"):
            opened = sum(1 for s in lines if s == f"#ifdef {d}")
            closed = sum(1 for s in lines if s == f"#endif  // {d}")
            assert opened == closed, (p.name, d, opened, closed)
            assert not any(s.startswith(f"#ifndef {d}") for s in lines), (p.name, d)


def test_fast_only_files_are_not_released_kernels():
    for name in FAST_ONLY:
        assert (KDIR / name).exists(), name
        assert name not in RELEASED_031
