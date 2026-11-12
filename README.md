# tcat-design

tcat-design: model-based design of the next experiment from a fit's posterior (D, Ds, E criteria on a reduced full-rank information matrix with a proper box prior).

A **tool spoke**: one CLI, `tcat-design`, implementing the declared tool `tcat-design` in [`tcat-tool-standard`](https://github.com/TransientCatalysis/tcat-tool-standard). Its identity is `tcat-design@<version>+<digest8>` -- the contract version plus a digest of this package's source and its declared libraries -- and `tcat-design --version` prints it, which is what a campaign record pins.

## Install

```bash
pip install "git+https://github.com/TransientCatalysis/tcat-data-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-tool-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-kinetics.git@main"
pip install -e ".[dev]"
```

```bash
tcat-design --version
tcat-conform tcat-design --as tcat-design   # the gate
```

## Where it came from

Extracted on 2026-09-09, with its history (`git filter-repo`, so `git log --follow` reaches
the commits that wrote each module under `tcat_coox/`), from the CO-oxidation campaign
repository it was developed in. That campaign is private; the measurements that shaped this
code stay with it.

## What it reads from the fit

`tcat-design --in <fit>` reads the fit artifact whole and re-derives nothing the fit decided:

- **The forward model is the fit's.** Candidates are integrated with the fit's solver and time
  step (its provenance parameters; a solver the fit did not name is its path's default) and
  scored on the fit's observed species (its report's `observed_species`, or CO2, the channel
  tcat-fit fits, when the report records none). There is no `dt` parameter. A mechanism without
  that gas, and a rig table whose `response_constraints.product` is another species, are
  refused by name.
- **The free set is the fit's.** Per run, `geometry.free` is what is designed on; `pinned`,
  `geometry.refused_by_guard`, and any parameter or direction with zero variance in the fit's
  guarded covariance are HELD at their values and reported as held, with the reason. The
  covariance's zero means "held", not "known exactly", so the prior is formed on the subspace
  the fit determined (`criteria.determined_basis`), plus each parameter's box.
- **One degree of freedom is designed on as one.** Two free constants that are one degree of
  freedom -- a two-constant flat direction in the fit's geometry, or a fitted correlation of at
  least 0.95 -- become one coordinate, their identifiable combination (for example
  `log10(k1/k_1)`, the log of the equilibrium constant), and the partner along the ridge is
  reported as unresolved. Nothing is pinned to make a ridge invertible.
- **One temperature, one posterior.** A per-temperature fit predicts only the temperatures it
  fitted, so candidates are enumerated only at fitted temperatures inside the rig table's
  temperature box, and each is scored against its own temperature's run (where two runs share a
  temperature, the one whose fit determined the most directions, then the best R^2).
- **Ranked by each criterion's own gain, per dimension**: `ds_gain_per_target` for ds-optimal,
  `d_gain_per_parameter` for d-optimal, `e_gain` for e-optimal, so blocks whose free sets differ
  in size compare; with `--rig-temperature-k`, that same gain per wall-clock hour. Ds targets are
  the worst-determined third of each block's coordinates.

### design-report.json (per-temperature posterior)

| field | |
|---|---|
| `forward_model` | `solver`, `dt_s`, `observed_species` and where the species was read from |
| `blocks[]` | one per designed temperature: `run`, `temperature_K`, `other_runs_at_this_temperature`, `free`, `held` (`name`, `value`, `reason`), `combinations` (`name`, `coefficients`, `unresolved`, `from`), `coordinates`, `ds_targets`, `residual_variance`, `free_set_from`, `prior_box` |
| `temperature_grid` | the fitted temperatures, those designed at, and any outside the table's box |
| `ranking[]` | per candidate: `run`, the conditions, `ds_gain`, `ds_gain_per_target`, `d_gain_per_parameter`, `e_gain`, the three minimised criteria, `dir_ratio`, `response`, `schedule_min`, `information_rate_per_h` |
| `prior`, `ranked_by`, `bounds`, `bounds_name`, counts, `refusals`, `caveats` | as before |

Changed in this version: `pinned` (the former fix-and-design pins) is gone, replaced by each
block's `held`; the top-level `ds_targets` and the per-parameter `prior` box moved into
`blocks[]`; the ranking reads per-dimension gains. A joint (thermodynamic) posterior's report
and the max-discrimination report gain `forward_model`; max-discrimination's `observables` are
the channels actually scored (the fits' observable and the dosed species).

## Refusals

Besides the rig-table refusals below: an unknown `--param` (at planning, so a dry run cannot hand
out an id the run would refuse); `protocol` other than `prbs`; a second `--in` outside
`criterion=max-discrimination`; `--rig-temperature-k` under max-discrimination; two competitors
integrated at different time steps or observing different species; a fit integrated under a
solver that is not a marching integrator. `design_budget_s` is read from the command line (it is
deliberately not hashed) and bounds the joint path's scoring.

## The rig table

A design is enumerated inside a **rig table**: what the instrument can do, as a JSON object
the campaign supplies.

```bash
tcat-design --in FIT --bounds pipeline/rig/my-rig.json      # the campaign's table
tcat-design --in FIT --bounds generic-example               # built in; every number invented
```

The table belongs to the campaign, not to this tool, so no laboratory's numbers are built in.
`generic-example` is the one built-in table: round, invented values for trying the tool, never
for designing a real experiment. There is no default: `--dry-run` plans without a table, and a
run without one is refused.

**What is hashed is the table's content, never its path.** The file is read, validated and
normalised (numbers as floats, keys sorted), and that object enters the artifact id and the
provenance record. One table at two paths mints one id; any changed entry, a `derivation`
sentence included, mints another, because the whole table is written into the design report.
`--param bounds=<the JSON object>` is accepted for the same reason: a run replayed from its
provenance, or sent to another machine, needs no file.

A table takes one of two shapes. Every table has:

| field | meaning |
|---|---|
| `name` | recorded in the report as `bounds_name` |
| `_provenance` | where the numbers come from; written into the designed protocol's notes |
| `bit_period_s` `{low, high}` | seconds; the grid holds the periods 1, 2, 4, 8, 12 s that fall inside |
| `register_length` `{low, high}` | LFSR register lengths, 3 to 10 |
| `duration_s_max` `{value}` | a (period, register) pair longer than this is pruned |
| `temperature_K` `{low, high}` | the furnace range |
| `base_conditions` `{pressure_kPa}` | stamped on every candidate |

A **box** table bounds a pulsed mole fraction at a fixed total flow:

| field | meaning |
|---|---|
| `base_conditions` adds `total_flow_sccm`, `feed_mol_frac` | the fixed flow, and the steady co-feed as `{gas: fraction}` |
| `high_mol_frac` `{low, high, grid?}` | the pulse's high level: the `grid` values, or three evenly spaced levels |
| `low_mol_frac` `{low, high}` | the pulse returns to `low` |

Its temperature grid is four points across `temperature_K`.

A **streams** table describes two premixed streams, one continuous and one pulsed:

| field | meaning |
|---|---|
| `streams.continuous`, `streams.pulsed` | each `{composition, nominal_sccm, low_sccm, high_sccm, name?}`; a composition sums to 1 |
| `streams.grid_sccm` `{continuous, pulsed}` | the flows enumerated, each inside its stream's range |
| `response_constraints` (optional) | `{product, plateau_fraction, plateau_min_mol_frac, conversion_max}`, read on each candidate's predicted product trace |
| `temperature_grid_points` `{value}` | required with `response_constraints`: how many temperatures span the admissible window |

Either shape may carry a `schedule` `{heat_min_per_10K, cool_min_per_10K, ramp_exponent,
run_overhead_min, refit_min}` and a `noise_model` (any object; reported, not read by the
scorer). Any block may carry a `derivation` string saying where its numbers come from. A field
not listed here is refused by name, as is a missing or out-of-range one: the whole table is
hashed, and an entry that is hashed and never read is a limit the design would claim without
applying. `rig.validate_table` is the normative statement.

Under a streams table, candidates are enumerated over the two stream flows (compositions and
total flow derive from them, and the continuous stream's gases dip while the pulse is open).
With response constraints, the temperature grid is cut from the window where a reference
waveform satisfies both (`src/tcat_design/rig.py`), and a refused candidate is reported with
its reason and never costs a Jacobian. With a schedule and `--rig-temperature-k`, the ranking is
**information per wall-clock hour** (log gain over ramp + run + refit) rather than gain alone.
`n_candidates` (default 240) caps the candidates scored, thinning the grid by an even stride,
never by taking its head (per oxygen level under max-discrimination). Sampling a subset of
masses is refused by name: no calibration can consume it (tcat-calibrate-ms#8).
`criterion=max-discrimination` runs on a box table only, and contrasts the table's oxygen
co-feed with zero oxygen.

Through version 0.2.0 of this tool `bounds` was a name selecting a table built in. A table
that describes one laboratory's instrument now travels with the campaigns that use it, and a
former name is refused with how to pass a file (0.3.0; contract 0.10.0 in the hub's changelog).

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. Versioning: the `version` in `pyproject.toml` and
`src/tcat_design/__init__.py` is the **contract** version -- bump it only when the invocable
surface changes; a code change re-hashes on its own through the digest. Re-run
`tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
