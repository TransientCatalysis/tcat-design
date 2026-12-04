"""The rig table: what an instrument can do, and what a candidate has to satisfy.

A design is enumerated inside a RIG TABLE, a JSON object the campaign supplies
(`--bounds <file.json>`). The table is an input, not part of this tool: the numbers
that describe one laboratory's instrument belong to the campaign that uses it. One
table is built in, `generic-example`, whose every number is invented; it exists so
the tool can be tried and tested, never to design a real experiment.

What is hashed is the table's CONTENT (`load_table` returns it validated, with
numbers and key order normalised), so one table read from two paths mints one id,
any changed entry mints another, and the path never enters the hash. The whole
table is written into the design report.

A table takes one of two shapes (`validate_table` states every field):

* A BOX table bounds a pulsed mole fraction at a fixed total flow, with a fixed
  temperature box.
* A STREAMS table describes two premixed streams (one continuous, one pulsed), and
  may carry response constraints and a schedule. Three things change shape with it:

  - A furnace range is the wrong object for the temperature grid when the practical
    limits are PREDICTIONS the scorer already makes for every candidate -- the
    product must clear the detector's floor, and the conversion must stay near the
    isothermal rule. Those are `response_constraints`, tested on each candidate's
    predicted product trace, and the temperature grid is cut from the window where
    a reference waveform satisfies both (`temperature_window`).
  - A candidate names the two flows and every composition derives from them;
    opening the pulsed stream also raises the total flow, so the continuous
    stream's gases DIP on every pulse (`forcing`). The gradientless model sees
    composition only, so the residence-time side of a flow change is scored only
    by an axial bed model, which is not in this loop.
  - An experiment costs wall-clock time that the posterior does not know about
    (`schedule`): heating and cooling at their own rates, sublinear in the jump,
    plus the run and the refit. With the rig's current temperature given, the
    ranking is information per hour; without it, the schedule is reported and the
    ranking is by gain alone.

Refused rather than modelled: sampling a subset of masses faster. A closure
calibration normalises over every mass, the inert tracer reconstructs the inlet and
the reactant corrects the product channel, so no calibration exists for a reduced
set (tcat-calibrate-ms#8).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tcat_kinetics import waveform

#: The carrier gas of every candidate. It is left out of a candidate's
#: `feed_mol_frac` (the balance), and is never read as the pulsed species.
CARRIER = "He"

#: The bit periods a grid may hold, in seconds; a table's `bit_period_s` box selects
#: among them.
BIT_PERIODS_S = (1.0, 2.0, 4.0, 8.0, 12.0)

#: The one built-in table. EVERY NUMBER IS INVENTED: round values that are plausible
#: for a laboratory PRBS rig with a mass spectrometer, describing no real instrument.
#: It shows the STREAMS shape with every optional block, so the tool can be tried and
#: its tests can run. A real design passes its own rig's table as a file.
GENERIC_EXAMPLE = {
    "name": "generic-example",
    "_provenance": (
        "INVENTED example values for a generic laboratory PRBS rig. No number in "
        "this table was measured on, or taken from, a real instrument. Supply your "
        "own rig's table as a JSON file to design a real experiment."
    ),
    "bit_period_s": {
        "low": 2.0, "high": 8.0,
        "derivation": "invented: a switching valve that settles within 2 s; the upper "
                      "end is a choice, not an equipment limit.",
    },
    "register_length": {
        "low": 4, "high": 6,
        "derivation": "invented: sequences of 15 to 63 bits; duration_s_max prunes.",
    },
    "duration_s_max": {
        "value": 300.0,
        "derivation": "invented: five minutes of pulses per run.",
    },
    "temperature_K": {
        "low": 290.0, "high": 750.0,
        "derivation": "invented: a tube furnace from just below room temperature to "
                      "750 K. Deliberately wider than the gas thermochemistry tables "
                      "at both ends, so the example shows the window being cut to what "
                      "the model can evaluate. The PRACTICAL window is cut by "
                      "response_constraints, not by these numbers.",
    },
    "temperature_grid_points": {
        "value": 5,
        "derivation": "invented: how many temperatures the grid spans across the "
                      "admissible window.",
    },
    "base_conditions": {
        "pressure_kPa": 101.325,
        "derivation": "one standard atmosphere, by definition.",
    },
    "streams": {
        "continuous": {
            "name": "O2/He", "composition": {"O2": 0.10, "He": 0.90},
            "nominal_sccm": 80.0, "low_sccm": 60.0, "high_sccm": 100.0,
        },
        "pulsed": {
            "name": "CO/Ar/He", "composition": {"CO": 0.20, "Ar": 0.02, "He": 0.78},
            "nominal_sccm": 20.0, "low_sccm": 10.0, "high_sccm": 30.0,
        },
        "grid_sccm": {"continuous": [60.0, 80.0, 100.0], "pulsed": [10.0, 20.0, 30.0]},
        "derivation": "invented: two premixed cylinders on mass-flow controllers, each "
                      "movable by a quarter to a half around its nominal flow.",
    },
    "response_constraints": {
        "product": "CO2",
        "plateau_fraction": 0.8,
        "plateau_min_mol_frac": 2.0e-5,
        "conversion_max": 0.15,
        "derivation": "invented: a detector floor of 2e-5 in the product, low enough "
                      "that a catalyst converting well under one percent still clears it, and a "
                      "conversion ceiling of 15% so the bed can be treated as "
                      "isothermal. Both are tested on the PREDICTED product trace "
                      "where the pulsed feed is within plateau_fraction of its high.",
    },
    "noise_model": {
        "form": "sigma^2 = c * mean",
        "c": 1.0e-5,
        "derivation": "invented: variance linear in the signal, as for counting. "
                      "Reported, not used by the scorer, which takes the fit's own "
                      "residual variance.",
    },
    "schedule": {
        "heat_min_per_10K": 15.0,
        "cool_min_per_10K": 25.0,
        "ramp_exponent": 0.7,
        "run_overhead_min": 2.0,
        "refit_min": 5.0,
        "derivation": "invented: heating 10 K and stabilising takes 15 min, cooling "
                      "25; a larger jump costs less than proportionally more. Run "
                      "overhead is the baseline before the first pulse and the tail.",
    },
}

#: The tables this tool ships, by name. Rig-specific tables are files.
BUILTIN_TABLES = {"generic-example": GENERIC_EXAMPLE}


# ------------------------------------------------------------------ the table


class TableError(ValueError):
    """A rig table that cannot be used, with the offending field named."""


def load_table(value) -> dict:
    """The validated rig table behind what `--bounds` was given.

    `value` is a built-in name, a path to a JSON file, or the table itself as an
    object (what provenance records, so a replayed or dispatched call needs no
    file). All three return the same normalised object for the same content, and
    that object is what is hashed.
    """
    if isinstance(value, dict):
        return validate_table(value, source="the inline table")
    if not isinstance(value, str) or not value:
        raise TableError(
            f"`bounds` must be a built-in name, a path to a JSON rig table, or the table "
            f"itself as an object; got {value!r}")
    if value in BUILTIN_TABLES:
        return validate_table(BUILTIN_TABLES[value], source=f"built-in table {value!r}")
    path = Path(value).expanduser()
    if not path.is_file():
        raise TableError(
            f"no rig table {value!r}: it is not a built-in name (built in: "
            f"{sorted(BUILTIN_TABLES)}) and no file is at that path. Rig-specific tables "
            "are no longer built into this tool: a table that an earlier version selected "
            "by name is now a JSON file the campaign supplies. Pass it as "
            "`--bounds path/to/rig-table.json` (structure: README, 'The rig table').")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TableError(f"rig table file {path.name} is not valid JSON: {exc}") from None
    return validate_table(document, source=f"rig table file {path.name}")


class _Reader:
    """Read fields out of a table, refusing by dotted field name."""

    def __init__(self, source: str):
        self.source = source

    def fail(self, field: str, problem: str):
        raise TableError(f"{self.source}: `{field}` {problem}")

    def obj(self, parent: dict, key: str, path: str, *, required=(), optional=()) -> dict:
        field = f"{path}.{key}" if path else key
        if key not in parent:
            self.fail(field, "is missing")
        value = parent[key]
        if not isinstance(value, dict):
            self.fail(field, f"must be an object, got {value!r}")
        self.keys(value, field, required=required, optional=optional)
        return value

    def keys(self, value: dict, field: str, *, required=(), optional=()):
        for name in required:
            if name not in value:
                self.fail(f"{field}.{name}" if field else name, "is missing")
        allowed = set(required) | set(optional) | {"derivation"}
        for name in value:
            if name not in allowed:
                # Refused, not ignored: the whole table is hashed, and an entry
                # this tool hashes and never reads is how a design comes to claim
                # a limit it did not apply.
                self.fail(f"{field}.{name}" if field else name,
                          f"is not a field this tool reads (it reads {sorted(allowed)} here)")
        if "derivation" in value and not isinstance(value["derivation"], str):
            self.fail(f"{field}.derivation", "must be a string")

    def text(self, parent: dict, key: str, path: str) -> str:
        field = f"{path}.{key}" if path else key
        value = parent.get(key)
        if not isinstance(value, str) or not value.strip():
            self.fail(field, f"must be a non-empty string, got {value!r}")
        return value

    def number(self, parent: dict, key: str, path: str, *, above=None, at_least=None,
               at_most=None) -> float:
        field = f"{path}.{key}" if path else key
        value = parent.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            self.fail(field, f"must be a finite number, got {value!r}")
        if above is not None and not value > above:
            self.fail(field, f"must be greater than {above}, got {value!r}")
        if at_least is not None and not value >= at_least:
            self.fail(field, f"must be at least {at_least}, got {value!r}")
        if at_most is not None and not value <= at_most:
            self.fail(field, f"must be at most {at_most}, got {value!r}")
        return float(value)

    def integer(self, parent: dict, key: str, path: str, *, at_least=None, at_most=None) -> int:
        field = f"{path}.{key}" if path else key
        value = parent.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
            self.fail(field, f"must be a whole number, got {value!r}")
        if at_least is not None and value < at_least:
            self.fail(field, f"must be at least {at_least}, got {value!r}")
        if at_most is not None and value > at_most:
            self.fail(field, f"must be at most {at_most}, got {value!r}")
        return int(value)

    def numbers(self, parent: dict, key: str, path: str, *, low: float, high: float) -> list:
        field = f"{path}.{key}" if path else key
        value = parent.get(key)
        if not isinstance(value, list) or not value:
            self.fail(field, f"must be a non-empty list of numbers, got {value!r}")
        out = []
        for i, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not np.isfinite(item):
                self.fail(f"{field}[{i}]", f"must be a finite number, got {item!r}")
            if not low <= item <= high:
                self.fail(f"{field}[{i}]", f"is {item!r}, outside the table's own range "
                                           f"[{low}, {high}]")
            out.append(float(item))
        return out

    def box(self, table: dict, key: str, *, above=None, at_least=None, at_most=None,
            optional=()) -> dict:
        entry = self.obj(table, key, "", required=("low", "high"), optional=optional)
        low = self.number(entry, "low", key, above=above, at_least=at_least, at_most=at_most)
        high = self.number(entry, "high", key, at_least=low, at_most=at_most)
        return {**entry, "low": low, "high": high}

    def composition(self, parent: dict, path: str) -> dict:
        entry = parent.get("composition")
        field = f"{path}.composition"
        if not isinstance(entry, dict) or not entry:
            self.fail(field, f"must be an object of gas: mole fraction, got {entry!r}")
        out = {str(gas): self.number(entry, gas, field, at_least=0.0, at_most=1.0) for gas in entry}
        if abs(sum(out.values()) - 1.0) > 1e-6:
            self.fail(field, f"must sum to 1, got {sum(out.values()):.6g}")
        return out


_COMMON = ("name", "_provenance", "bit_period_s", "register_length", "duration_s_max",
           "temperature_K", "base_conditions")
_OPTIONAL = ("schedule", "noise_model")
_BOX_ONLY = ("high_mol_frac", "low_mol_frac")
_STREAMS_ONLY = ("streams",)
_STREAMS_OPTIONAL = ("response_constraints", "temperature_grid_points")
_SCHEDULE = ("heat_min_per_10K", "cool_min_per_10K", "ramp_exponent", "run_overhead_min",
             "refit_min")


def validate_table(document, *, source: str = "rig table") -> dict:
    """The table, checked field by field and normalised; refuses by field name.

    Every table (all required):

    - `name`: what the report records as `bounds_name`.
    - `_provenance`: where the numbers come from; written into the designed protocol.
    - `bit_period_s` {low, high}: seconds; the grid holds the periods of
      `BIT_PERIODS_S` inside it.
    - `register_length` {low, high}: LFSR register lengths, 3 to 10.
    - `duration_s_max` {value}: a (period, register) pair longer than this is pruned.
    - `temperature_K` {low, high}: the furnace range.
    - `base_conditions` {pressure_kPa}: stamped on every candidate. A box table adds
      `total_flow_sccm` and `feed_mol_frac` (the steady co-feed, gas: fraction).

    A BOX table adds `high_mol_frac` {low, high, grid?} (the pulse's high level: the
    `grid` values, or three evenly spaced levels across the box) and `low_mol_frac`
    {low, high} (the pulse returns to `low`). Its temperature grid is four points
    across `temperature_K`.

    A STREAMS table adds `streams` {continuous, pulsed, grid_sccm}: each stream has
    `composition` (summing to 1), `nominal_sccm`, `low_sccm`, `high_sccm` and an
    optional `name`; `grid_sccm` {continuous, pulsed} lists the flows enumerated,
    each inside its stream's range. The pulsed species is the largest component of
    the pulsed stream other than the carrier. Optional with streams:
    `response_constraints` {product, plateau_fraction, plateau_min_mol_frac,
    conversion_max}, which needs `temperature_grid_points` {value}.

    Optional in either shape: `schedule` {heat_min_per_10K, cool_min_per_10K,
    ramp_exponent, run_overhead_min, refit_min} and `noise_model` (any object;
    reported, not read by the scorer). Any block may carry a `derivation` string.
    A field not listed here is refused: the whole table is hashed, and an entry
    that is hashed and never read is a limit the design would claim without applying.

    Numbers are returned as floats (register lengths and grid points as integers)
    and keys in sorted order, so two files that say the same thing are the same table
    whatever their formatting -- `1` and `1.0` would otherwise hash differently.
    """
    r = _Reader(source)
    if not isinstance(document, dict):
        raise TableError(f"{source}: a rig table is a JSON object, got {type(document).__name__}")
    streams_shape = "streams" in document
    shape = _STREAMS_ONLY + _STREAMS_OPTIONAL if streams_shape else _BOX_ONLY
    r.keys(document, "", required=_COMMON + (_STREAMS_ONLY if streams_shape else _BOX_ONLY),
           optional=_OPTIONAL + shape)
    if "derivation" in document:
        r.fail("derivation", "belongs inside a block; the table's own source goes in `_provenance`")
    out: dict = {"name": r.text(document, "name", ""),
                 "_provenance": r.text(document, "_provenance", "")}

    out["bit_period_s"] = r.box(document, "bit_period_s", above=0.0)
    periods = _periods(out)
    if not periods:
        r.fail("bit_period_s", f"[{out['bit_period_s']['low']}, {out['bit_period_s']['high']}] "
                               f"holds none of the periods this tool enumerates {list(BIT_PERIODS_S)}")
    entry = r.obj(document, "register_length", "", required=("low", "high"))
    low = r.integer(entry, "low", "register_length", at_least=3, at_most=10)
    out["register_length"] = {**entry, "low": low,
                              "high": r.integer(entry, "high", "register_length",
                                                at_least=low, at_most=10)}
    entry = r.obj(document, "duration_s_max", "", required=("value",))
    out["duration_s_max"] = {**entry, "value": r.number(entry, "value", "duration_s_max", above=0.0)}
    if min(periods) * (2 ** low - 1) > out["duration_s_max"]["value"]:
        r.fail("duration_s_max.value",
               f"is {out['duration_s_max']['value']} s, shorter than the shortest sequence the "
               f"table allows ({min(periods)} s x {2 ** low - 1} bits): the grid would be empty")
    out["temperature_K"] = r.box(document, "temperature_K", above=0.0)

    base_extra = () if streams_shape else ("total_flow_sccm", "feed_mol_frac")
    entry = r.obj(document, "base_conditions", "", required=("pressure_kPa",) + base_extra)
    base = {**entry, "pressure_kPa": r.number(entry, "pressure_kPa", "base_conditions", above=0.0)}
    if not streams_shape:
        base["total_flow_sccm"] = r.number(entry, "total_flow_sccm", "base_conditions", above=0.0)
        feed = entry["feed_mol_frac"]
        if not isinstance(feed, dict):
            r.fail("base_conditions.feed_mol_frac", f"must be an object of gas: mole fraction, got {feed!r}")
        base["feed_mol_frac"] = {
            str(gas): r.number(feed, gas, "base_conditions.feed_mol_frac", at_least=0.0, at_most=1.0)
            for gas in feed}
        if CARRIER in base["feed_mol_frac"]:
            r.fail(f"base_conditions.feed_mol_frac.{CARRIER}",
                   "is the carrier, which is the balance and is not stated")
    out["base_conditions"] = base

    if streams_shape:
        out["streams"] = _validate_streams(r, document)
        if "response_constraints" in document:
            entry = r.obj(document, "response_constraints", "",
                          required=("product", "plateau_fraction", "plateau_min_mol_frac",
                                    "conversion_max"))
            out["response_constraints"] = {
                **entry,
                "product": r.text(entry, "product", "response_constraints"),
                "plateau_fraction": r.number(entry, "plateau_fraction", "response_constraints",
                                             above=0.0, at_most=1.0),
                "plateau_min_mol_frac": r.number(entry, "plateau_min_mol_frac",
                                                 "response_constraints", at_least=0.0, at_most=1.0),
                "conversion_max": r.number(entry, "conversion_max", "response_constraints",
                                           above=0.0, at_most=1.0),
            }
            if "temperature_grid_points" not in document:
                r.fail("temperature_grid_points",
                       "is missing: with `response_constraints` the temperature grid spans the "
                       "admissible window, and this says with how many points")
        if "temperature_grid_points" in document:
            entry = r.obj(document, "temperature_grid_points", "", required=("value",))
            out["temperature_grid_points"] = {
                **entry, "value": r.integer(entry, "value", "temperature_grid_points", at_least=1)}
            if "response_constraints" not in document:
                r.fail("temperature_grid_points",
                       "is read only with `response_constraints` (without them the grid is "
                       "four points across `temperature_K`)")
    else:
        high = r.box(document, "high_mol_frac", above=0.0, at_most=1.0, optional=("grid",))
        if "grid" in high:
            high["grid"] = r.numbers(high, "grid", "high_mol_frac", low=high["low"], high=high["high"])
        out["high_mol_frac"] = high
        out["low_mol_frac"] = r.box(document, "low_mol_frac", at_least=0.0, at_most=1.0)
        if out["low_mol_frac"]["high"] >= high["low"]:
            r.fail("low_mol_frac.high", f"is {out['low_mol_frac']['high']}, not below "
                                        f"`high_mol_frac.low` ({high['low']}): the pulse would have no step")

    if "schedule" in document:
        entry = r.obj(document, "schedule", "", required=_SCHEDULE)
        out["schedule"] = {**entry, **{k: r.number(entry, k, "schedule", at_least=0.0)
                                       for k in _SCHEDULE}}
    if "noise_model" in document:
        if not isinstance(document["noise_model"], dict):
            r.fail("noise_model", f"must be an object, got {document['noise_model']!r}")
        out["noise_model"] = document["noise_model"]
    try:
        # Sorted keys, and proof the table is plain JSON: the report prints it, so
        # its bytes must not depend on the order a file happened to list its keys in.
        return json.loads(json.dumps(out, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise TableError(f"{source}: the table is not plain JSON ({exc})") from None


def _validate_streams(r: _Reader, document: dict) -> dict:
    entry = r.obj(document, "streams", "", required=("continuous", "pulsed", "grid_sccm"))
    out = dict(entry)
    for which in ("continuous", "pulsed"):
        stream = r.obj(entry, which, "streams",
                       required=("composition", "nominal_sccm", "low_sccm", "high_sccm"),
                       optional=("name",))
        path = f"streams.{which}"
        low = r.number(stream, "low_sccm", path, above=0.0)
        high = r.number(stream, "high_sccm", path, at_least=low)
        out[which] = {**stream, "composition": r.composition(stream, path),
                      "low_sccm": low, "high_sccm": high,
                      "nominal_sccm": r.number(stream, "nominal_sccm", path,
                                               at_least=low, at_most=high)}
        if "name" in stream:
            out[which]["name"] = r.text(stream, "name", path)
    if not any(x > 0 for gas, x in out["pulsed"]["composition"].items() if gas != CARRIER):
        r.fail("streams.pulsed.composition",
               f"holds nothing but the carrier ({CARRIER}): there is no species to pulse")
    grid = r.obj(entry, "grid_sccm", "streams", required=("continuous", "pulsed"))
    out["grid_sccm"] = {
        **grid,
        **{which: r.numbers(grid, which, "streams.grid_sccm", low=out[which]["low_sccm"],
                            high=out[which]["high_sccm"]) for which in ("continuous", "pulsed")}}
    return out


def _periods(table: dict) -> list[float]:
    box = table["bit_period_s"]
    return [p for p in BIT_PERIODS_S if box["low"] <= p <= box["high"]]


def pulsed_species(streams: dict) -> str:
    """The gas the pulsed stream modulates: its largest component other than the carrier."""
    composition = {g: x for g, x in streams["pulsed"]["composition"].items() if g != CARRIER}
    return max(composition, key=composition.get)


# ------------------------------------------------------------------ streams


def on_state(streams: dict, continuous_sccm: float, pulsed_sccm: float) -> dict:
    """Composition and total flow with the pulsed stream OPEN, from the two flows."""
    total = continuous_sccm + pulsed_sccm
    frac: dict[str, float] = {}
    for stream, sccm in ((streams["continuous"], continuous_sccm),
                         (streams["pulsed"], pulsed_sccm)):
        for gas, x in stream["composition"].items():
            frac[gas] = frac.get(gas, 0.0) + x * sccm / total
    return {"total_flow_sccm": total, "mol_frac": frac}


def candidate_grid_streams(bounds: dict, temperatures_K, *, seed: int = 1) -> list[dict]:
    """Every (temperature, bit period, register, continuous flow, pulsed flow) inside the table.

    Compositions derive from the flows. `feed_mol_frac` is the OFF state (the continuous
    stream alone, which is what the schema calls the baseline feed); `high_mol_frac` and
    the on-state O2 are in `streams`, and `forcing` builds the trace from both.
    """
    streams = bounds["streams"]
    off = on_state(streams, 1.0, 0.0)["mol_frac"]
    species = pulsed_species(streams)
    periods = _periods(bounds)
    pressure_kPa = float(bounds["base_conditions"]["pressure_kPa"])
    registers = range(bounds["register_length"]["low"], bounds["register_length"]["high"] + 1)
    out = []
    for temperature in temperatures_K:
        for period in periods:
            for register in registers:
                n_bits = 2 ** register - 1
                if period * n_bits > bounds["duration_s_max"]["value"]:
                    continue
                for c in streams["grid_sccm"]["continuous"]:
                    for p in streams["grid_sccm"]["pulsed"]:
                        on = on_state(streams, c, p)
                        out.append({
                            "protocol": "prbs",
                            "parameters": {
                                "species": species,
                                "low_mol_frac": 0.0,
                                "high_mol_frac": on["mol_frac"][species],
                                "waveform": {
                                    "form": "lfsr",
                                    "register_length": register,
                                    "taps": waveform.default_taps(register),
                                    "seed": seed,
                                    "bit_period_s": period,
                                    "n_bits": n_bits,
                                },
                            },
                            "base_conditions": {
                                "temperature_K": float(temperature),
                                "pressure_kPa": pressure_kPa,
                                "total_flow_sccm": on["total_flow_sccm"],
                                "carrier": CARRIER,
                                "feed_mol_frac": {g: x for g, x in off.items() if g != CARRIER},
                                "streams": {
                                    "continuous": {"sccm": c, "composition": streams["continuous"]["composition"]},
                                    "pulsed": {"sccm": p, "composition": streams["pulsed"]["composition"]},
                                    "on_state_mol_frac": {g: x for g, x in on["mol_frac"].items() if g != CARRIER},
                                },
                            },
                        })
    return out


def forcing(mech, candidate: dict, dt: float) -> np.ndarray:
    """The driving array for a candidate: the kinetics library's PRBS, plus the O2 dip.

    With two streams the pulsed one adds to the total flow, so every continuous-stream
    gas is diluted by c / (c + p s(t)) while the pulse is open; the kinetics library's
    `synthesize` holds every unmodulated gas at its feed value, which is the off state.
    A box-table candidate (no `streams`) is passed through unchanged.
    """
    y = waveform.synthesize(mech, candidate["parameters"], candidate["base_conditions"], dt)
    streams = candidate["base_conditions"].get("streams")
    if not streams:
        return y
    species = candidate["parameters"].get("species", "CO")
    high = float(candidate["parameters"]["high_mol_frac"])
    c, p = float(streams["continuous"]["sccm"]), float(streams["pulsed"]["sccm"])
    s = y[:, mech.gas.index(species)] / high if high > 0 else np.zeros(len(y))
    dilution = c / (c + p * s)
    y = np.array(y, copy=True)
    for gas, x in streams["continuous"]["composition"].items():
        if gas in mech.gas and gas != species:
            y[:, mech.gas.index(gas)] = x * dilution
    return y


def thin(grid: list, n: int) -> list:
    """At most `n` candidates, spread evenly over the grid, deterministically.

    Taking the HEAD of a temperature-major grid is not a budget but a decision: a cap
    of a tenth of the grid once scored a single temperature and two bit periods, and the
    design reported the coldest, shortest candidate as the posterior's verdict. An even
    stride keeps every axis represented; the first and last candidates are always kept.
    """
    if n >= len(grid) or n <= 0:
        return list(grid)
    idx = np.unique(np.round(np.linspace(0, len(grid) - 1, n)).astype(int))
    return [grid[i] for i in idx]


# ------------------------------------------------------------------ response constraints


def response(bounds: dict, candidate: dict, y: np.ndarray, prediction: np.ndarray,
             gas_names) -> dict:
    """What the candidate's predicted product trace says against the table's constraints.

    `prediction` is the scorer's observable, the predicted CO2 mole fraction at the
    outlet (scale x production, the fit's own convention), on the same grid as `y`. The
    plateau is where the pulsed feed sits within `plateau_fraction` of its high; the
    conversion there is CO2 made over CO fed, the lab's steady-state conversion.
    """
    rc = bounds.get("response_constraints")
    if not rc:
        return {"admissible": True, "refusal": None, "checked": False}
    species = candidate["parameters"].get("species", "CO")
    feed = np.asarray(y[:, list(gas_names).index(species)], dtype=float)
    pred = np.asarray(prediction, dtype=float)
    high = float(feed.max())
    plateau = feed >= rc["plateau_fraction"] * high
    if high <= 0 or plateau.sum() == 0:
        return {"admissible": False, "refusal": "no plateau in the pulsed feed", "checked": True}
    plateau_product = float(np.mean(pred[plateau]))
    conversion = float(np.mean(pred[plateau] / feed[plateau]))
    reasons = []
    if not np.isfinite(plateau_product) or not np.isfinite(conversion):
        reasons.append("prediction not finite")
    if plateau_product < rc["plateau_min_mol_frac"]:
        reasons.append(f"predicted {rc['product']} plateau {plateau_product:.2e} below the "
                       f"MS floor {rc['plateau_min_mol_frac']:.1e}")
    if conversion > rc["conversion_max"]:
        reasons.append(f"predicted plateau conversion {conversion:.3f} over the isothermal "
                       f"rule {rc['conversion_max']:.2f}")
    return {
        "admissible": not reasons,
        "refusal": "; ".join(reasons) or None,
        "checked": True,
        "plateau_product_mol_frac": plateau_product,
        "plateau_conversion": conversion,
    }


def temperature_window(bounds: dict, metrics_at, *, tolerance_K: float = 1.0,
                       evaluable_K=None) -> dict:
    """The temperatures where a reference waveform satisfies both response constraints.

    `metrics_at(T_K)` returns (plateau product, plateau conversion) at the point estimate.
    Both rise with temperature for an oxidation on this model, so the floor crossing is
    the lower edge and the conversion crossing the upper, each found by bisection inside
    the furnace range -- intersected with `evaluable_K`, the range the MODEL can be
    asked about at all (the gas thermochemistry tables cover a finite range, which a
    furnace may exceed, and the kinetics library refuses to extrapolate them).
    Monotonicity is ASSUMED and then checked at the edges found: a window whose edges
    do not satisfy the constraints is reported as empty with the metrics that show it,
    rather than used.
    """
    rc = bounds["response_constraints"]
    furnace = (float(bounds["temperature_K"]["low"]), float(bounds["temperature_K"]["high"]))
    lo, hi = furnace
    if evaluable_K is not None:
        lo, hi = max(lo, float(evaluable_K[0])), min(hi, float(evaluable_K[1]))
    floor, cap = float(rc["plateau_min_mol_frac"]), float(rc["conversion_max"])

    def bisect(test, a, b):
        # test(T) is False at a and True at b (or already True at a).
        if test(a):
            return a
        if not test(b):
            return None
        while b - a > tolerance_K:
            m = 0.5 * (a + b)
            if test(m):
                b = m
            else:
                a = m
        return b

    cache: dict[float, tuple[float, float]] = {}

    def at(T):
        if T not in cache:
            cache[T] = tuple(float(v) for v in metrics_at(T))
        return cache[T]

    t_low = bisect(lambda T: at(T)[0] >= floor, lo, hi)
    t_high = bisect(lambda T: at(T)[1] > cap, lo, hi)
    t_high = hi if t_high is None else max(lo, t_high - tolerance_K)
    out = {
        "low_K": t_low, "high_K": t_high,
        "furnace_K": list(furnace),
        "evaluable_K": None if evaluable_K is None else [float(evaluable_K[0]), float(evaluable_K[1])],
        "bracket_K": [lo, hi],
        "floor_mol_frac": floor, "conversion_max": cap,
        "evaluated": {f"{T:.1f}": {"plateau_product": m[0], "plateau_conversion": m[1]}
                      for T, m in sorted(cache.items())},
        "assumption": "product and conversion both rise with temperature; checked at the edges",
    }
    if t_low is None or t_high <= t_low:
        out["empty"] = True
        out["why"] = ("the product never clears the floor inside the furnace range" if t_low is None
                      else "the conversion cap is reached before the product clears the floor")
        return out
    lo_m, hi_m = at(t_low), at(t_high)
    out["empty"] = not (lo_m[0] >= floor and lo_m[1] <= cap and hi_m[0] >= floor and hi_m[1] <= cap)
    if out["empty"]:
        out["why"] = "the edges found do not both satisfy the constraints (non-monotone response)"
    return out


def evaluable_temperatures(gas_names) -> tuple[float, float]:
    """The temperatures at which the kinetics library's gas tables cover every gas."""
    from tcat_kinetics import thermo

    lo, hi = -np.inf, np.inf
    for gas in gas_names:
        ranges = thermo.SPECIES[gas]["shomate"]
        lo = max(lo, min(c["t_low_K"] for c in ranges))
        hi = min(hi, max(c["t_high_K"] for c in ranges))
    return float(lo), float(hi)


def window_temperatures(window: dict, n: int) -> list[float]:
    if window.get("empty"):
        return []
    return [float(t) for t in np.linspace(window["low_K"], window["high_K"], int(n))]


# ------------------------------------------------------------------ schedule


def schedule(bounds: dict, candidate: dict, rig_temperature_k: float | None) -> dict:
    """Wall-clock cost of running this candidate next, in minutes, from the table's rates.

    The ramp is charged from the rig's CURRENT temperature when it is given, heating and
    cooling at their own rates and sublinear in the jump; the run is the sequence plus
    the overhead; the refit is a table constant. Without the rig temperature the ramp is
    unknown and left out, and the caller must not rank by time.
    """
    sc = bounds.get("schedule")
    wave = candidate["parameters"]["waveform"]
    run_min = wave["n_bits"] * float(wave["bit_period_s"]) / 60.0
    if not sc:
        return {"run_min": run_min, "ramp_min": None, "refit_min": None, "total_min": None}
    run_min += float(sc["run_overhead_min"])
    ramp = None
    if rig_temperature_k is not None:
        dT = float(candidate["base_conditions"]["temperature_K"]) - float(rig_temperature_k)
        per10 = sc["heat_min_per_10K"] if dT >= 0 else sc["cool_min_per_10K"]
        ramp = float(per10 * (abs(dT) / 10.0) ** sc["ramp_exponent"])
    total = None if ramp is None else ramp + run_min + float(sc["refit_min"])
    return {"run_min": run_min, "ramp_min": ramp, "refit_min": float(sc["refit_min"]),
            "total_min": total}


def information_rate(gain: float, total_min: float | None) -> float | None:
    """log(gain) per hour: the quantity a time-aware ranking maximises.

    A Ds gain is a ratio, so what accumulates over a session is its logarithm; dividing
    by the hours the run costs makes two candidates at different temperatures comparable.
    """
    if total_min is None or total_min <= 0 or not np.isfinite(gain) or gain <= 0:
        return None
    return float(np.log(gain) / (total_min / 60.0))
