"""CPU check: the memory plan of every door knows the suites that run ArWen's columns (hrrrv5, rapv5, hrrr_next).

Found 30 Dec 2026: a hrrrv5 nest beside its live parent stopped with OutOfMemoryError in its second physics call, at a cap of
4.7 GB that held the NAM physics only, with most of the card free.
"""
import pytest

from namgpu.nest import domain

# suite, im, jm, NAMGPU_SUITE_TILE: the pool's high mark in GiB (RTX 5090, 60 levels, 30 Dec 2026)
MEASURED_SUITE_POOL_GIB = [
    ("hrrrv5", 95, 111, 100000, 2.443), ("hrrrv5", 95, 111, 3600, 1.722), ("hrrrv5", 95, 111, 1800, 1.647),
    ("hrrrv5", 189, 221, 100000, 6.306), ("hrrrv5", 189, 221, 11000, 4.291),
    ("rapv5", 189, 221, 100000, 9.034), ("rapv5", 189, 221, 11000, 5.046),
    # RTX 4090, the high mark inside a call: 0.2 to 0.4 GiB above what a call leaves in use
    ("hrrr_next", 95, 111, 100000, 2.56), ("hrrr_next", 95, 111, 3600, 1.59), ("hrrr_next", 189, 221, 100000, 4.89),
    ("hrrr_next", 189, 221, 11000, 4.41), ("hrrr_next", 189, 221, 5500, 3.70)]


@pytest.fixture(autouse=True)
def _fit(monkeypatch):
    monkeypatch.delenv(domain.TILE_ENV, raising=False)
    monkeypatch.setattr(domain, "memory_path", lambda index=None: {"path": "fit"})
    monkeypatch.setattr(domain, "sm_threads", lambda index=None: 170 * 2048)


@pytest.mark.parametrize("suite,im,jm,tile,measured", MEASURED_SUITE_POOL_GIB)
def test_the_cap_holds_what_was_measured(monkeypatch, suite, im, jm, tile, measured):
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", suite)
    e = domain.vram_estimate({"im": im, "jm": jm}, 8, tile=tile)
    room = domain.VRAM_PATH["fit"]["pool_headroom_gib"]
    plan = e["state_gib"] + e["rrtm_gib"]                 # the cap adds the headroom, and is never below what the init needs
    assert measured <= plan + room <= e["pool_limit_gib"] + 0.02 and plan <= 1.35 * measured


def test_a_nest_beside_its_live_parent(monkeypatch):
    """The run that stopped at a cap of 4.7 GB: an 1,800 km parent and a 330 km nest, 5.30 GiB held in whole tiles; in tiles
    of 4,000 columns the plan is below that cap."""
    from namgpu.nest import twoway_door
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", "hrrrv5")
    grids = [{"im": 129, "jm": 151}, {"im": 95, "jm": 111}]
    plan = {t: twoway_door._combined_pool([domain.vram_estimate(g, 8, tile=t) for g in grids])[1] for t in (100000, 4000)}
    assert 5.30 <= plan[100000] <= 1.35 * 5.30 and plan[4000] < 4.72


def test_a_smaller_card_gets_smaller_tiles(monkeypatch):
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", "rapv5")
    g = {"im": 400, "jm": 400}
    picks = [domain.preflight(g, free=f)["pick"] for f in (60.0, 24.0, 18.0)]
    tiles = [p["suite_tile"] for p in picks]
    assert tiles[0] == domain.SUITE_TILES[0] and tiles[0] > tiles[1] > tiles[2]
    assert domain.pick_env(picks[2])[domain.TILE_ENV] == str(tiles[2])
    assert domain.pick_words(picks[2]) == f"NAMGPU_SUITE_TILE {tiles[2]}"
    monkeypatch.setenv(domain.TILE_ENV, "5000")            # the caller's word is the only one tried
    assert [c["tile"] for c in domain.choices()] == [5000]


def test_the_other_suites_plan_as_before(monkeypatch):
    for s in ("nam", "woof-nam-next-12km"):
        monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", s)
        assert domain.choices() == [{"rows": r} for r in domain.RRTM_ROW_CHOICES]
        e = domain.vram_estimate({"im": 189, "jm": 221}, 100)
        assert "suite_tile" not in e and domain.pick_env(e) == {"NAMGPU_RRTM_ROWS": "100"}


def test_the_plan_holds_storms_in_every_column_of_a_tile(monkeypatch):
    """The microphysics' work grows with the columns that hold cloud and rain: the plan has room for all of a tile's, up to the
    most the suite lets it take."""
    monkeypatch.setenv("NAMGPU_PHYSICS_SUITE", "hrrr_next")
    su, g = domain.column_suite(), {"im": 343, "jm": 400}
    block = lambda n: min(n * su["work_column_kb"] / 2**20, su["work_most_gib"])
    small, whole = (domain.vram_estimate(g, 8, tile=t)["rrtm_gib"] for t in (9200, 200000))
    per = lambda n: (min(n, 11000) * su["per_tile_column_kb"] + (n - min(n, 11000)) * su["past_batch_kb"]) / 2**20
    assert block(137200) == 1.0
    assert whole - small == pytest.approx(per(137200) + 1.0 - per(9147) - block(9147), abs=0.02)
