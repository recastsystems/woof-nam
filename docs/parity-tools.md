# Parity and receipt tools (development, from a checkout)

Four scripts in `tools/` compare two runs or two test receipts. They are not in the wheel and change nothing in a
forecast. `tests/test_parity_tools.py` runs them on the CPU.

## `tools/parity_history.py`: raw hourly histories, word for word

```sh
python tools/parity_history.py BASELINE_RUN_DIR CANDIDATE_RUN_DIR --start 2025-03-14_18:00:00 --frames 4 \
    --output parity-history.json
```

- Pairs the `wrfout_d01_*` files of two run folders by valid time and expects `--frames` consecutive hourly frames
  (7 by default) from `--start` (or the earliest frame). A missing, extra or duplicated hour fails, and so does a
  file whose `Times` record disagrees with its name.
- Reads every variable with NetCDF masking, scaling and character conversion off, so each stored word is compared
  as it is on disk: fill words, signed zeros and NaN payloads included. Compression settings may differ.
- Reads each array in pieces (`--chunk-mib`, 16 MiB by default). The pieces bound the tool's own arrays, not
  netCDF's chunk cache (64 MiB per variable by default, held until the file closes): on a 328 x 330 x 60 nest's
  4-frame pair the process peaked at about 1.0 GiB, and at about 0.13 GiB with the cache set to 0.
- Also checks shape, dtype, dimension names and the attributes that change how a value decodes
  (`_FillValue`, `missing_value`, `scale_factor`, `add_offset`, ...).
- The JSON gives per-hour and per-field counts and the first differing index with both stored values and raw hex
  words. Exit 0 only when every word of every frame is equal.
- Only `wrfout_d01_*` files at whole hours are paired. Other domains' files in the folder are not read, and a
  frame at a time between the hours fails as an unexpected time.

`tools/parity_history_selftest.py` runs 8 synthetic cases and both exit codes; its output must equal
`tools/parity_history_selftest_receipt.json`.

## `tools/parity_compare.py`: native end states, bit for bit

```sh
python tools/parity_compare.py BASELINE_STATE CANDIDATE_STATE [--extra FIELD ...] --output parity-state.json
```

- Each side is a folder of `NAME.npy` arrays (memory-mapped) or one `.npz` archive, holding the native fields at
  the same completed step.
- Requires T, U, V, W, Q, PINT and/or PD, and the full native reflectivity (REFL_10CM or REFL); a pressure or
  reflectivity field present on one side must be on both. `--extra` adds more float fields.
- A field passes only when it is finite on both sides and every element has the same bits (a signed-zero change
  fails). The JSON gives per field the element count, NaN and infinity counts, elements with different bits,
  largest and RMS difference, and a SHA-256 of each side in C order. Exit 0 only when every field passes.
- The package does not write such snapshots itself; whoever runs the comparison saves them.

`tools/parity_selftest.py` runs 9 synthetic cases; its output must equal `tools/parity_selftest_receipt.json`.

## `tools/suite-compare.py` and `tools/suite-receipt.py`: test receipts

- `suite-compare.py A.xml B.xml --output cmp.json` lists, between two pytest JUnit receipts, the new failures,
  the failures in both, every status change, and the tests added and removed. It refuses a receipt with a
  duplicated or no test case. It always exits 0: read the counts it prints.
- `suite-receipt.py environment DIR` writes `DIR/suite-environment.json` (the `NAMGPU_`, `WOOF_NAM_` and
  `CUPY_CACHE_` settings, leaving out any name with TOKEN, KEY or PASS, and the CUDA, Python and thread
  settings). `suite-receipt.py merge DIR` joins `pytest-main.xml`, `pytest-no-card.xml` and any `pytest-ad-*.xml`
  in DIR into `DIR/pytest.xml`. `suite-receipt.py replay pytest.xml` prints the node ids of the failed, errored and
  skipped tests, for a rerun (leaving out `test_ad_nam_default_gpu` and `test_products_no_card`, which run in
  their own processes).
