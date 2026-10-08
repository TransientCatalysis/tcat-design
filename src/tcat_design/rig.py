"""The rig as the people who run it described it, and what a candidate has to satisfy.

Two design-bounds tables exist and both are hashed by NAME (`--bounds`), so a design
computed under either stays distinguishable: `prototype-2026-08-25` (design.py) was
inferred from the 2025 runs; `rioux-2026-10-08` is the envelope PSU described on
2026-10-08 (Dataerai `experimental_data/PSU/RIG.md`) with two numbers measured from the
September 2026 runs (tcat-campaign-coox-metals `pipeline/rig_envelope.py`).

What changed shape with the second table, and why it is not a bounds swap:

* The furnace spans room temperature to 500 C, so a fixed temperature box is the wrong
  object. The practical limits PSU named are both PREDICTIONS the scorer already makes
  for every candidate -- the product must clear the mass spectrometer's floor, and the
  conversion must stay near the isothermal rule -- so they are `response_constraints`
  tested on each candidate's predicted CO2 trace, and the temperature grid is cut from
  the window where a reference waveform satisfies both (`temperature_window`).
* The rig's knobs are two premixed STREAMS (a continuous O2/He stream and a pulsed
  CO/Ar/He stream), each movable by half, not a CO mole fraction at a fixed total flow.
  A candidate names the two flows and every composition derives from them; opening the
  pulsed stream also raises the total flow, so the O2 fraction DIPS on every pulse
  (`forcing`). The gradientless model sees composition only, so the residence-time side
  of a flow change is scored only by the axial bed, which is not in this loop.
* An experiment costs wall-clock time that the posterior does not know about
  (`schedule`): heating 20 min per 10 K and cooling 30, sublinear in the jump, plus the run
  and the refit. With the rig's current temperature given, the ranking is information
  per hour; without it, the schedule is reported and the ranking is by gain alone.

Refused rather than modelled: sampling a subset of masses faster. The closure
calibration normalises over all five masses, argon reconstructs the inlet and CO corrects
the CO2 channel, so no calibration exists for a reduced set (tcat-calibrate-ms#8).
"""

from __future__ import annotations

import numpy as np

from tcat_kinetics import waveform

#: PSU's PRBS rig, as described 2026-10-08. Every number names its source.
RIOUX_BOUNDS = {
    "_provenance": (
        "Rioux group, PSU, 2026-10-08 (Alireza and Rob; Dataerai "
        "experimental_data/PSU/RIG.md). Floor and noise measured from the 44 "
        "September 2026 runs (tcat-campaign-coox-metals pipeline/rig_envelope.py)."
    ),
    "bit_period_s": {
        "low": 1.0, "high": 12.0,
        "derivation": "lower: the valve dynamics (PSU); upper: no equipment limit, "
                      "GT's choice carried over from the prototype table.",
    },
    "register_length": {
        "low": 4, "high": 7,
        "derivation": "GT's choice, as in the prototype table; duration_s_max prunes.",
    },
    "duration_s_max": {
        "value": 400.0,
        "derivation": "GT's choice: the September runs are ~200 s of pulses; no rig limit.",
    },
    "temperature_K": {
        "low": 298.15, "high": 773.15,
        "derivation": "the furnace: room temperature to 500 C (PSU); 25 C rather than 20 "
                      "because the gas thermochemistry (NIST Shomate) starts at 298 K and "
                      "the kinetics library refuses to extrapolate it. The PRACTICAL window "
                      "is cut by response_constraints, not by these numbers.",
    },
    "temperature_grid_points": {
        "value": 6,
        "derivation": "how many temperatures the grid spans across the admissible window.",
    },
    "streams": {
        "continuous": {
            "name": "O2/He", "composition": {"O2": 0.20, "He": 0.80},
            "nominal_sccm": 100.0, "low_sccm": 50.0, "high_sccm": 150.0,
        },
        "pulsed": {
            "name": "CO/Ar/He", "composition": {"CO": 0.50, "Ar": 0.05, "He": 0.45},
            "nominal_sccm": 10.0, "low_sccm": 5.0, "high_sccm": 15.0,
        },
        "grid_sccm": {"continuous": [50.0, 100.0, 150.0], "pulsed": [5.0, 10.0, 15.0]},
        "derivation": "premixed cylinders and the usual flows (PSU); each stream movable "
                      "up to 50% in an active-learning session; which stream is pulsed "
                      "cannot change within a session. The September runs' CO high of "
                      "4.5% is exactly 0.5 x 10 / 110, so the valve delivers the full step.",
    },
    "response_constraints": {
        "product": "CO2",
        "plateau_fraction": 0.9,
        "plateau_min_mol_frac": 1.0e-4,
        "conversion_max": 0.10,
        "derivation": "plateau_min: PSU's working floor ('about 1e-4'); measured baseline "
                      "sigma on CO2 is 1.6e-5 (8e-6 to 2.0e-5 over 47 runs) and the "
                      "plateau sigma at 1e-4 is 2.4e-5, so 1e-4 is a 4-6 sigma signal. "
                      "conversion_max: PSU keeps CO conversion near 10% so the bed stays "
                      "isothermal; every September run sits under it on the plateau "
                      "(max 5.6%). Both are tested on the PREDICTED CO2 trace where the "
                      "CO feed is within plateau_fraction of its high.",
    },
    "noise_model": {
        "form": "sigma^2 = c * mean",
        "c": 5.96e-6,
        "derivation": "plateau scatter against plateau mean over the 47 calibrated runs "
                      "(r2 0.76): variance linear in the signal, as for counting. "
                      "Reported, not yet used by the scorer, which takes the fit's own "
                      "residual variance.",
    },
    "schedule": {
        "heat_min_per_10K": 20.0,
        "cool_min_per_10K": 30.0,
        "ramp_exponent": 0.5,
        "run_overhead_min": 1.0,
        "refit_min": 10.0,
        "derivation": "PSU: heating 10 K and stabilising takes 20 min, cooling 30; a larger "
                      "jump takes longer but 'closer to 20 than 40' for 20 K, hence the "
                      "square root (28 min for 20 K) -- an assumption to confirm. Run "
                      "overhead is the baseline before the first pulse and the tail. "
                      "Refit: a joint fit across a catalyst's runs (GT, 2026-10).",
    },
}


def bounds_table(name: str) -> dict:
    """The table a design runs under, by the hashed name. Refuses an unknown one."""
    from .design import PROTOTYPE_BOUNDS

    tables = {"prototype-2026-08-25": PROTOTYPE_BOUNDS, "rioux-2026-10-08": RIOUX_BOUNDS}
    if name not in tables:
        raise ValueError(
            f"no design-bounds table named {name!r}; the tables are {sorted(tables)}. "
            "A table is hashed by name so that designs under different rig envelopes "
            "stay distinguishable -- add one, never edit one."
        )
    return tables[name]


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
    pulsed_species = max(streams["pulsed"]["composition"], key=streams["pulsed"]["composition"].get)
    periods = [p for p in (1.0, 2.0, 4.0, 8.0, 12.0)
               if bounds["bit_period_s"]["low"] <= p <= bounds["bit_period_s"]["high"]]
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
                                "species": pulsed_species,
                                "low_mol_frac": 0.0,
                                "high_mol_frac": on["mol_frac"][pulsed_species],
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
                                "pressure_kPa": 107.4,
                                "total_flow_sccm": on["total_flow_sccm"],
                                "carrier": "He",
                                "feed_mol_frac": {g: x for g, x in off.items() if g != "He"},
                                "streams": {
                                    "continuous": {"sccm": c, "composition": streams["continuous"]["composition"]},
                                    "pulsed": {"sccm": p, "composition": streams["pulsed"]["composition"]},
                                    "on_state_mol_frac": {g: x for g, x in on["mol_frac"].items() if g != "He"},
                                },
                            },
                        })
    return out


def forcing(mech, candidate: dict, dt: float) -> np.ndarray:
    """The driving array for a candidate: the kinetics library's PRBS, plus the O2 dip.

    With two streams the pulsed one adds to the total flow, so every continuous-stream
    gas is diluted by c / (c + p s(t)) while the pulse is open; the kinetics library's
    `synthesize` holds every unmodulated gas at its feed value, which is the off state.
    A prototype-table candidate (no `streams`) is passed through unchanged.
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

    Taking the HEAD of a temperature-major grid is not a budget but a decision: with
    24 of 240 the published metals designs scored one temperature and two bit periods and
    reported 'go cold, 2 s bits' as the posterior's verdict (2026-10-08). An even stride
    keeps every axis represented; the first and last candidates are always kept.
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
    conversion there is CO2 made over CO fed, PSU's steady-state conversion.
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
    asked about at all (the gas thermochemistry tables stop at 700 K for O2, short of
    the 773 K furnace, and the kinetics library refuses to extrapolate them).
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


def schedule(bounds: dict, candidate: dict, rig_temperature_K: float | None) -> dict:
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
    if rig_temperature_K is not None:
        dT = float(candidate["base_conditions"]["temperature_K"]) - float(rig_temperature_K)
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
