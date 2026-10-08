# tcat-design

tcat-design: model-based design of the next experiment from a fit's posterior (D, Ds, E criteria on a reduced full-rank information matrix with a proper box prior).

A **tool spoke**: one CLI, `tcat-design`, implementing the declared tool `tcat-design` in [`tcat-tool-standard`](https://github.com/TransientCatalysis/tcat-tool-standard). Its identity is `tcat-design@<version>+<digest8>` -- the contract version plus a digest of this package's source and its declared libraries -- and `tcat-design --version` prints it, which is what a campaign record pins.

## Install

```bash
pip install "git+https://github.com/TransientCatalysis/tcat-data-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-tool-standard.git@main"   # private: token
pip install "git+https://github.com/TransientCatalysis/tcat-kinetics.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-fit.git@main"
pip install -e ".[fit,dev]"
```

```bash
tcat-design --version
tcat-conform tcat-design --as tcat-design   # the gate
```

## Where it came from

Extracted from [`tcat-campaign-coox`](https://github.com/TransientCatalysis/tcat-campaign-coox) on
2026-09-09 with its history (`git filter-repo`, so `git log --follow` reaches the commits that
wrote each module under `tcat_coox/`). The CO-oxidation campaign that exercises it stays there,
as the first **campaign** repository; the measurements that shaped this code are in that
repository's history and in the project's `LESSONS.md`.

## Bounds tables

A design runs inside a named table (`--bounds`), hashed into the artifact id so that designs
under different rig envelopes stay distinguishable. Two exist, and a table is added, never
edited:

| name | what it is |
|---|---|
| `prototype-2026-08-25` | inferred from the envelope of PSU's 2025 runs (186-240 C, CO 1-3.5%, 1-12 s bits); the default, kept so every design made under it re-mints. |
| `rioux-2026-10-08` | the rig as PSU described it on 2026-10-08 (Dataerai `experimental_data/PSU/RIG.md`): two premixed streams each movable by half, the 1 s valve floor, a furnace of 25-500 C, and two **response constraints** read on each candidate's predicted CO2 trace (plateau above the MS floor of 1e-4, conversion at or under the 10% isothermal rule), plus a **schedule** (20 min per 10 K heating, 30 cooling, sublinear; run; refit). |

Under the rig table the temperature grid is cut from the window where a reference waveform
satisfies both constraints (`src/tcat_design/rig.py`), candidates are enumerated over the two
stream flows (compositions and total flow derive from them, and the O2 fraction dips while the
pulse is open), a refused candidate is reported with its reason and never costs a Jacobian, and
with `--rig-temperature-K` the ranking is **information per wall-clock hour** (log gain over
ramp + run + refit) rather than gain alone. `n_candidates` thins the grid by an even stride,
never by taking its head. Sampling a subset of masses is refused by name: no calibration can
consume it (tcat-calibrate-ms#8). `criterion=max-discrimination` runs on the prototype grid only.

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. Versioning: the `version` in `pyproject.toml` and
`src/tcat_design/__init__.py` is the **contract** version -- bump it only when the invocable
surface changes; a code change re-hashes on its own through the digest. Re-run
`tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
