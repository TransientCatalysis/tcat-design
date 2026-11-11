"""`tcat-design`: the CLI of the declared tool `tcat-design`.

    tcat-design --in FIT --bounds <rig-table.json> [--param KEY=VALUE ...]   -> protocol

Checked black-box against the hub's declaration:

    tcat-conform tcat-design --as tcat-design

The contract obligations -- exactly one artifact id on stdout, deterministic
ids, `--dry-run` that writes nothing, atomic commit, a provenance record -- are
carried by the SDK's `Tool`. What is left here is the three things only this
tool knows: its flags, which of them enter the hash, and what to write.

The rig table (`--bounds`) is the one thing read from a path. It is a parameter,
not an input artifact: what enters the hash and the provenance record is the
table's content (`rig.load_table`), so the id means the same on every machine,
and a recorded run can be replayed from its provenance with no file at all.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from tcat_design import __version__  # noqa: E402
from tcat_tool.sdk.contract import RunContext, Tool, ToolError, entry_point
from . import design as design_mod
from . import rig
from tcat_kinetics import mechanism as mech_mod
from tcat_kinetics._cli import _short_name  # noqa: F401

#: This repository, stamped into every record this tool writes (not hashed:
#: the identity is the source digest; this says where that source lives).
SPOKE = "tcat-design"
from tcat_kinetics.thermo_model import JOINT_PARAMETERISATIONS, build_from_spec
from .criteria import BOX_PRIOR_Z, DesignBudgetExceeded, greedy_campaign, predicted_divergence, score_candidates
from .posterior import Posterior


def _design_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--criterion", default="ds-optimal",
                   help="design criterion from the hub's `design-criteria` registry")
    p.add_argument("--protocol", default="prbs",
                   help="protocol family to design over")
    p.add_argument("--n-candidates", type=int, default=240,
                   help="grid size cap; the enumerated grid is truncated to this")
    p.add_argument("--dt", type=float, default=0.05,
                   help="integration timestep for candidate simulation")
    p.add_argument("--bounds", default=None, metavar="TABLE",
                   help="the rig table the candidates are enumerated inside: a path to a "
                        "JSON file the campaign supplies (structure in the README), or the "
                        "built-in `generic-example`, whose numbers are invented. Required "
                        "to run; there is no default rig. The table's CONTENT is hashed, "
                        "never its path")
    p.add_argument("--seed", type=int, default=1,
                   help="LFSR seed proposed for every candidate")
    p.add_argument("--rig-temperature-k", type=float, default=None,
                   help="the rig's CURRENT temperature; with it the ranking is information "
                        "per wall-clock hour (ramp + run + refit), without it by gain alone")


def _design_hashed(args, params: dict) -> dict:
    """Everything that changes which experiment is proposed.

    `bounds` is hashed by CONTENT: what was passed (a file path, a built-in
    name, or the table itself) is resolved here to the validated table, and the
    table is what enters the hash. So one table read from two paths is one
    computation, any changed entry is another, and a path -- meaningful on one
    machine only -- never reaches an id. The whole table is hashed, prose
    included, because the whole table is written into the report and an id
    promises its bytes. Absent it stays absent: `--dry-run` can plan, and the
    run refuses, because no rig is a defensible default for somebody else's.

    `design_budget_s` is the one deliberate EXCLUSION, joining `--resume-from`
    as a parameter that cannot change what a committed artifact says. It is a
    wall-clock ceiling that makes scoring REFUSE rather than truncate, so a run
    either produces the whole design or produces nothing; two budgets that both
    complete produce byte-identical output. Hashing it would split one result
    across as many ids as people had patience, which is the opposite of what
    content addressing is for. Its cost is real and stated: raising it is how a
    slow posterior gets designed for, and the refusal message says so.
    """
    out = {k: v for k, v in params.items() if k != "design_budget_s"}
    out.setdefault("criterion", args.criterion)
    out.setdefault("protocol", args.protocol)
    out.setdefault("n_candidates", args.n_candidates)
    out.setdefault("dt", args.dt)
    value = out.get("bounds", args.bounds)
    if value is None:
        out.pop("bounds", None)
    else:
        try:
            out["bounds"] = rig.load_table(value)
        except rig.TableError as exc:
            raise ToolError(str(exc)) from None
    out.setdefault("seed", args.seed)
    # The rig temperature changes the RANKING (it sets every ramp), so it is hashed;
    # absent it is canonicalised away, and the design ranks by gain alone.
    if args.rig_temperature_k is not None:
        out.setdefault("rig_temperature_k", args.rig_temperature_k)
    return out


#: Every parameter this tool reads. An unknown one is refused rather than hashed and
#: ignored (a hashed parameter must be READ), and the refusal names the
#: one case someone will try: a reduced mass set, which no calibration can consume
#: (tcat-calibrate-ms#8).
KNOWN_PARAMETERS = frozenset({
    "criterion", "protocol", "n_candidates", "dt", "bounds", "seed",
    "design_budget_s", "rig_temperature_k",
})


def _check_parameters(ctx: RunContext) -> None:
    unknown = sorted(set(ctx.parameters) - KNOWN_PARAMETERS)
    if not unknown:
        return
    hint = ""
    if any(k in ("masses", "sampling_masses", "mass_subset", "dwell_ms", "sampling_period_s")
           for k in unknown):
        hint = (" Sampling a subset of masses faster is refused by design: the closure "
                "calibration normalises over all five masses, argon reconstructs the inlet "
                "and CO corrects the CO2 channel, so no calibration exists for a reduced "
                "set (tcat-calibrate-ms#8).")
    raise ToolError(f"unknown parameter(s) {unknown}; this tool reads "
                    f"{sorted(KNOWN_PARAMETERS)}.{hint}")


def _rig_temperature(ctx: RunContext):
    value = ctx.parameters.get("rig_temperature_k")
    return None if value is None else float(value)


#: What a run without a rig table is told. There is deliberately no default table:
#: a design under limits nobody chose would look like one under limits somebody did.
NO_TABLE = (
    "no rig table: pass `--bounds path/to/rig-table.json`, the JSON table of the rig the "
    "experiment will run on (structure: README, 'The rig table'), or `--bounds "
    "generic-example` to try the tool on invented numbers. There is no default rig.")


def _table(ctx: RunContext):
    """(name, table) for this run. The table arrives validated from `_design_hashed`;
    it is validated again here, which costs nothing and means a hand-built context
    cannot bring an unchecked one."""
    value = ctx.parameters.get("bounds")
    if value is None:
        raise ToolError(NO_TABLE)
    try:
        table = rig.load_table(value)
    except rig.TableError as exc:
        raise ToolError(str(exc)) from None
    return table["name"], table


def _grid_for(table, *, temperatures_K, seed):
    """The candidate grid under a table: over the two stream flows where the table has
    streams, else the box enumeration over the table's own temperature box."""
    if "streams" in table:
        return rig.candidate_grid_streams(table, temperatures_K, seed=seed)
    return design_mod.candidate_grid(bounds=table, seed=seed)


def _window(ctx, table, metrics_at, *, log, gas_names):
    """The admissible temperature window under a table with response constraints, or
    None for a table without them (its own temperature box is the grid)."""
    if "response_constraints" not in table:
        return None
    window = rig.temperature_window(table, metrics_at,
                                    evaluable_K=rig.evaluable_temperatures(gas_names))
    if window.get("empty"):
        raise ToolError(
            "no temperature satisfies the rig's response constraints at this posterior: "
            f"{window['why']}. Evaluated: {json.dumps(window['evaluated'])}")
    log(f"admissible window {window['low_K'] - 273.15:.0f}-{window['high_K'] - 273.15:.0f} C "
        f"(CO2 plateau >= {window['floor_mol_frac']:.0e}, conversion <= {window['conversion_max']:.2f})")
    return window


def _reference_candidate(table, temperature_K, seed):
    """One waveform at nominal flows, used only to cut the temperature window.

    Its period, register and length are fixed here rather than taken from the table,
    so the window does not move with a table's waveform ranges; the duration cap is
    lifted for it, since it is never proposed."""
    streams = table["streams"]
    cands = rig.candidate_grid_streams(
        {**table, "streams": {**streams, "grid_sccm": {
            "continuous": [streams["continuous"]["nominal_sccm"]],
            "pulsed": [streams["pulsed"]["nominal_sccm"]]}},
         "bit_period_s": {"low": 2.0, "high": 2.0},
         "register_length": {"low": 5, "high": 5},
         "duration_s_max": {"value": float("inf")}},
        [temperature_K], seed=seed)
    assert len(cands) == 1
    return cands[0]


def _rank_rows(rows, table, rig_temperature_k):
    """Attach the schedule and the information rate to ranking rows, in place."""
    for row in rows:
        sched = rig.schedule(table, row["_candidate"], rig_temperature_k)
        row["schedule_min"] = {k: v for k, v in sched.items()}
        row["information_rate_per_h"] = rig.information_rate(row["_gain"], sched["total_min"])
    return rows


def _design_name(_args, inputs) -> str:
    stem = inputs[0].split("-20")[0] if inputs else "design"
    parts = [p for p in stem.split("-") if p not in ("fit", "conc", "canon")]
    return _short_name("-".join(parts) + "-next") if parts else "design"


CRITERION_KEYS = {
    "d-optimal": "log_det_v_post",
    "ds-optimal": "ds_log_det_v_targets",
    "e-optimal": "e_max_eig_v",
}


def _design(ctx: RunContext) -> None:
    """Rank candidate experiments against the current posterior.

    Reads the fit artifact whole: the ensemble for the parameter estimate, the
    report for the covariance and residual scale, and the model document for
    the mechanism it cites -- then resolves that mechanism through the store.
    Design needs the forward model, and the declaration deliberately does not
    pass it: the provenance chain already records which mechanism produced this
    posterior, and re-deriving it from the chain is what keeps a design from
    being computed against a mechanism the fit never used.
    """
    _check_parameters(ctx)
    _table(ctx)   # refuse a run with no rig table before reading anything
    criterion = ctx.parameters.get("criterion", "ds-optimal")
    if criterion == "max-discrimination":
        _design_discriminate(ctx)
        return
    if criterion not in CRITERION_KEYS:
        raise ToolError(
            f"this spoke implements {sorted(CRITERION_KEYS)} plus "
            f"max-discrimination (two fit inputs), not {criterion!r}. "
            "eig needs a SAMPLED posterior and is declared in the hub but "
            "not implemented here."
        )

    fit_dir = ctx.input_path(0)
    ensemble = _read_named(fit_dir, "parameter_names")
    report = json.loads((fit_dir / "report.json").read_text(encoding="utf-8"))
    model = json.loads((fit_dir / "model.json").read_text(encoding="utf-8"))

    if report.get("reactor") is not None:
        # Refuse rather than design with the wrong forward model: the candidate
        # simulator in design.py is the GRADIENTLESS predictor (scale x
        # production), and scoring axial-posterior candidates through it would
        # rank experiments for a reactor the fit did not use. Silent wrongness
        # in a designed experiment costs a beam run, not a warning.
        raise ToolError(
            "this fit was made under an axially-dispersed reactor "
            f"({report['reactor'].get('kind')}), and the design candidate "
            "simulator is differential. Designing against an axial posterior "
            "needs an axial score_candidate, which is not implemented."
        )


    mech = _resolve_mechanism(ctx, model)
    ctx.log(f"designing against mechanism {mech.spec_id}")

    if report.get("parameterisation") in JOINT_PARAMETERISATIONS:
        _design_thermo(ctx, mech, report, criterion)
        return

    names = list(ensemble["parameter_names"])
    estimate = np.asarray(ensemble["point_estimate"], dtype=float)
    anchor = max(report["runs"], key=lambda r: r["temperature_K"])
    covariance = np.asarray(anchor["covariance"], dtype=float)
    if covariance.shape[0] != len(names):
        raise ToolError(
            f"the ensemble names {len(names)} parameters but the report's "
            f"covariance is {covariance.shape[0]}x{covariance.shape[0]}; refusing "
            "to design against a mismatched posterior"
        )

    # FIX AND DESIGN. Pin what the fit could not separate, then design for what
    # is left -- which is also what makes the information matrix invertible on
    # the determined subspace without a manual sensitivity pre-screen.
    pins = design_mod.select_pins(covariance, names)
    pinned = {p.index for p in pins}
    free_indices = [i for i in range(len(names)) if i not in pinned]
    if not free_indices:
        raise ToolError("every parameter was pinned; nothing left to design for")
    for pin in pins:
        ctx.log(f"pinned {pin.name}: {pin.reason}")

    free_cov = covariance[np.ix_(free_indices, free_indices)]

    # Ds targets: the worst-determined survivors, which is the whole point of
    # targeted design -- an all-parameter criterion spends its budget on
    # constants that are already pinned down.
    marginals = np.sqrt(np.clip(np.diag(free_cov), 0.0, None))
    order = np.argsort(marginals)[::-1]
    targets = sorted(order[: max(1, len(order) // 3)].tolist())
    ctx.log("Ds targets: " + ", ".join(names[free_indices[t]] for t in targets))

    sigma2 = _residual_variance(report)
    bounds = design_mod.parameter_bounds(mech)
    seed = int(ctx.parameters.get("seed", 1))
    dt = float(ctx.parameters.get("dt", 0.05))
    table_name, table = _table(ctx)
    rig_T = _rig_temperature(ctx)

    def score(candidate):
        return design_mod.score_candidate(
            mech, candidate,
            free_estimate=estimate, prior_covariance=free_cov,
            free_indices=free_indices, target_positions=targets,
            sigma2=sigma2, dt=dt, bounds=bounds, table=table)

    window = None
    if "response_constraints" in table:
        # A per-temperature posterior has no model of a rate constant at an unvisited
        # temperature: score_candidate holds the constants while the closure re-derives
        # the reverse ones, so a window cut from THAT model runs from room temperature
        # to the gas tables' edge and says nothing. The grid keeps the temperatures the
        # fit saw; each candidate is still held to the floor and the cap there.
        temps = sorted({float(r["temperature_K"]) for r in report["runs"]})
        window = {"note": "per-temperature posterior: the grid holds the fitted "
                          "temperatures; temperature is a design variable only under a "
                          "joint (thermodynamic) posterior", "temperatures_K": temps}
    else:
        temps = list(np.linspace(table["temperature_K"]["low"], table["temperature_K"]["high"], 4))
    full_grid = _grid_for(table, temperatures_K=temps, seed=seed)
    grid = rig.thin(full_grid, int(ctx.parameters.get("n_candidates", 240)))
    ctx.log(f"scoring {len(grid)} of {len(full_grid)} candidates under {table_name} "
            f"(sigma^2 = {sigma2:.3e})")

    scores = []
    for i, candidate in enumerate(grid):
        scores.append(score(candidate))
        if (i + 1) % 40 == 0:
            ctx.log(f"  {i + 1}/{len(grid)}")

    refused = [s for s in scores if s.response and not s.response["admissible"]]
    admitted = [s for s in scores if not (s.response and not s.response["admissible"])]
    if not admitted:
        raise ToolError(
            f"every one of {len(scores)} candidates was refused by the rig table "
            f"{table_name}: " + "; ".join(sorted({s.response["refusal"] for s in refused})[:3]))
    key = CRITERION_KEYS[criterion]
    ranked = sorted(admitted, key=lambda s: getattr(s, key))
    ranked_by = f"{criterion} ({key})"
    if rig_T is not None:
        # Information per hour: the gain's log over the ramp + run + refit. The Ds gain
        # is the ratio every criterion here reduces to for a time-aware comparison.
        def rate(s):
            r = rig.information_rate(s.ds_gain, rig.schedule(table, s.candidate, rig_T)["total_min"])
            return -r if r is not None else float("inf")
        ranked = sorted(admitted, key=rate)
        ranked_by = f"information rate per hour from the rig at {rig_T - 273.15:.0f} C"
    best = ranked[0]

    winner = dict(best.candidate)
    winner["notes"] = (
        f"DESIGNED by tcat-design under {criterion}, against the posterior "
        f"in {ctx.inputs[0]}. Ds gain {best.ds_gain:.3f}x on targets "
        + ", ".join(names[free_indices[t]] for t in targets)
        + f"; dynamic information ratio {best.dir_ratio:.1f}. "
        + ("PINNED for this design: "
           + "; ".join(f"{p.name} ({p.reason})" for p in pins)
           if pins else "No parameters needed pinning.")
        + f" Bounds table {table_name}: {table['_provenance']}"
        + f" Ranked by {ranked_by}."
    )
    from tcat_data import validate_protocol
    check = validate_protocol(winner)
    if not check.ok:
        raise ToolError(
            f"the designed protocol does not validate; refusing to propose an "
            f"experiment nobody can ingest:\n{check.render()}"
        )

    (ctx.workdir / "protocol.json").write_text(
        json.dumps(winner, indent=2) + "\n", encoding="utf-8")

    inert = [s for s in admitted if s.dir_ratio < 1.0]
    rows = _rank_rows([{
        "rank": i + 1,
        "temperature_C": s.candidate["base_conditions"]["temperature_K"] - 273.15,
        "bit_period_s": s.candidate["parameters"]["waveform"]["bit_period_s"],
        "register_length": s.candidate["parameters"]["waveform"]["register_length"],
        "high_mol_frac": s.candidate["parameters"]["high_mol_frac"],
        "streams_sccm": _streams_of(s.candidate),
        "log_det_v_post": s.log_det_v_post,
        "ds_log_det_v_targets": s.ds_log_det_v_targets,
        "e_max_eig_v": s.e_max_eig_v,
        "ds_gain": s.ds_gain,
        "dir_ratio": s.dir_ratio,
        "response": s.response,
        "_candidate": s.candidate, "_gain": s.ds_gain,
    } for i, s in enumerate(ranked[:20])], table, rig_T)
    (ctx.workdir / "design-report.json").write_text(json.dumps({
        "criterion": criterion,
        "spec_id": mech.spec_id,
        "posterior_from": ctx.inputs[0],
        "parameters": names,
        "pinned": [{"name": p.name, "reason": p.reason} for p in pins],
        "ds_targets": [names[free_indices[t]] for t in targets],
        "residual_variance": sigma2,
        # What the Ds gains are ratios against. Recorded so a consumer that
        # re-derives a gain (a campaign's closed DoE loop) can use the same prior
        # instead of a second opinion -- see design.bayesian_prior.
        "prior": {
            "form": "fit-covariance-plus-box",
            "box_z": BOX_PRIOR_Z,
            "free_parameters": [names[i] for i in free_indices],
            "lower": [float(bounds[0][i]) for i in free_indices],
            "upper": [float(bounds[1][i]) for i in free_indices],
        },
        "bounds_name": table_name,
        "bounds": table,
        "temperature_window": window,
        "rig_temperature_k": rig_T,
        "ranked_by": ranked_by,
        "n_candidates": len(scores),
        "n_candidates_in_grid": len(full_grid),
        "n_refused": len(refused),
        "refusals": _refusal_counts(s.response for s in refused),
        "n_inert_candidates": len(inert),
        "inert_note": (
            "A candidate whose predicted observable never moves more than ~1 "
            "sigma cannot identify anything, whatever its determinant says. "
            "Counted here as a triage check on the grid, not silently dropped."
        ),
        "ranking": [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows],
        "caveats": (
            "Local design at the current estimate: the information matrix is "
            "evaluated where the fit landed, so a design is only as good as that "
            "estimate. The loop is self-correcting in the usual way -- design, "
            "measure, refit, redesign -- but a single round proves nothing on its "
            "own. Validate with predicted-vs-actual information gain (a closed "
            "design-measure-refit loop) before trusting a ranking."
        ),
    }, indent=2) + "\n", encoding="utf-8")

    ctx.log(f"best: {best.candidate['base_conditions']['temperature_K'] - 273.15:.0f} C, "
            f"bit period {best.candidate['parameters']['waveform']['bit_period_s']} s, "
            f"Ds gain {best.ds_gain:.3f}x, DIR {best.dir_ratio:.1f}")
    if len(inert) == len(scores):
        ctx.log("WARNING: every candidate is inert (DIR < 1) -- the grid cannot "
                "inform this posterior")


def _read_named(directory, marker):
    for candidate in sorted(directory.glob("*.json")):
        document = json.loads(candidate.read_text(encoding="utf-8"))
        if marker in document:
            return document
    raise ToolError(f"no document with {marker!r} in {directory.name}")


def _resolve_mechanism(ctx, model):
    ref = (model.get("architecture") or {}).get("mechanism_ref")
    if not ref:
        raise ToolError(
            "the fit's model document cites no mechanism_ref, so the mechanism "
            "it used cannot be recovered. Re-run the fit with a registered "
            "specification."
        )
    spec_id = ref.removeprefix("art://")
    try:
        spec_dir = Path(ctx.store.get(spec_id))
    except Exception as exc:
        raise ToolError(
            f"the mechanism {spec_id} is not in this store: {exc}. Design needs "
            "the forward model, so the specification must travel with the fit."
        ) from None
    return mech_mod.from_document(_read_named(spec_dir, "spec_id"))


def _residual_variance(report):
    """Noise scale implied by the fit, since no channel states one.

    Pooled residual sum of squares over degrees of freedom. Honest but weak: it
    conflates model error with measurement error, so a design computed from it
    inherits that conflation. The alternative -- assuming a sigma -- would be
    worse and less visible.
    """
    total_rss = sum(r["residual_sum_of_squares"] for r in report["runs"])
    total_n = sum(r["n_points"] for r in report["runs"])
    dof = max(total_n - report["n_free_constants"] - 1, 1)
    return float(total_rss / dof)


def _streams_of(candidate):
    streams = candidate["base_conditions"].get("streams")
    if not streams:
        return None
    return {"continuous": streams["continuous"]["sccm"], "pulsed": streams["pulsed"]["sccm"]}


def _refusal_counts(responses):
    counts: dict[str, int] = {}
    for r in responses:
        for reason in (r.get("refusal") or "").split("; "):
            # Keep the reason's kind, not its numbers, so the counts aggregate.
            kind = "below the MS floor" if "below the MS floor" in reason else (
                "over the isothermal rule" if "isothermal" in reason else reason)
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def _thermo_response(model, result, table, candidate, dt):
    """`rig.response` for one candidate under a joint posterior, forward model only."""
    import jax.numpy as jnp
    from tcat_kinetics import integrate as _int
    from tcat_kinetics import thermo
    from tcat_kinetics.thermo_model import _effective_gas

    _integrate, production = model.integrator()
    clean = _int.clean_surface(model.mech)
    iscale = model.slices()[4]
    t_K = float(candidate["base_conditions"]["temperature_K"])
    gas = np.array([thermo.gas_gibbs(name, t_K) for name in model.mech.gas])
    gas_term = _effective_gas(model) @ gas
    y_np = rig.forcing(model.mech, candidate, dt)
    y = jnp.asarray(y_np)
    theta = jnp.asarray(result.theta)
    k = 10.0 ** model.log10_constants(theta, t_K, gas_term)
    pred = np.asarray(10.0 ** theta[iscale] * production(k, y, dt, clean, "CO2"))
    return rig.response(table, candidate, y_np, pred, model.mech.gas)


class _TemperatureStub:
    """A run knowing only its temperature -- what build_from_spec needs when
    reconstructing a fitted model from a report rather than from data."""

    def __init__(self, temperature_K):
        self.temperature_K = temperature_K


def _posterior_from_report(mech, report):
    """Rebuild the (model, result) pair a joint fit's report describes."""
    stubs = [_TemperatureStub(t) for t in report["run_temperatures_K"]]
    model = build_from_spec(mech, stubs)
    result = Posterior.from_report(report)
    return model, result


def _design_discriminate(ctx: RunContext) -> None:
    """Design the experiment two fitted posteriors DISAGREE about most.

    Why this exists, concretely: the joint fit has two basins -- textbook
    thermochemistry, and a better-fitting bound-pinned corner -- and no
    parameter-precision criterion can choose between them, because each sees
    one posterior at a time. Worse, the experiment that would settle the CO
    adsorption thermochemistry (dose CO in binary pulses with NO oxygen and
    watch the uptake) is invisible to every CO2-scored criterion: with no O2
    both hypotheses predict an identically zero CO2 trace, so the candidate
    scores zero information. The discriminating signal lives in the CO
    OUTLET, which only a criterion comparing two hypotheses' predicted
    outlets can see. This is the in-situ version of 'get an independent CO
    adsorption measurement'.
    """
    if len(ctx.inputs) != 2:
        raise ToolError(
            "criterion=max-discrimination takes exactly two fit artifacts "
            f"(the competing hypotheses); got {len(ctx.inputs)} inputs. "
            "Pass the two fits as --in <fit A> --in <fit B>."
        )
    competitors = []
    for index in range(2):
        directory = ctx.input_path(index)
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if report.get("parameterisation") not in JOINT_PARAMETERISATIONS:
            raise ToolError(
                f"{ctx.inputs[index]} is not a joint detailed-balance "
                "fit. Discrimination candidates sweep temperature, so both "
                "competitors must be posteriors that can PREDICT any "
                "candidate temperature; a per-temperature fit cannot."
            )
        model_doc = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        mech = _resolve_mechanism(ctx, model_doc)
        model, result = _posterior_from_report(mech, report)
        sigma2_eff = (report["rss"]
                      / max(report["n_points"] - len(report["theta"]), 1))
        competitors.append((model, result, sigma2_eff,
                            float(report["tau_samples"])))
        ctx.log(f"competitor {index}: {mech.spec_id}, "
                f"start {report.get('start_label', '?')}, "
                f"rss {report['rss']:.3e}")

    n_cap = int(ctx.parameters.get("n_candidates", 240))
    dt = float(ctx.parameters.get("dt", 0.05))
    seed = int(ctx.parameters.get("seed", 1))
    table_name, table = _table(ctx)
    if "streams" in table:
        raise ToolError(
            f"criterion=max-discrimination runs on a box table only; under "
            f"{table_name}, which has `streams`, the zero-O2 contrast is not a flow fixed "
            "premixed cylinders can deliver in a session, and a discrimination grid over "
            "the two streams is not written. Pass a rig table without `streams` (one that "
            "bounds `high_mol_frac` at a fixed total flow).")
    feed = table["base_conditions"]["feed_mol_frac"]
    if not feed.get("O2"):
        raise ToolError(
            f"criterion=max-discrimination contrasts the table's oxygen co-feed with zero "
            f"oxygen, and {table_name} states none: `base_conditions.feed_mol_frac.O2` is "
            "absent or zero.")
    # The table's co-feed AND zero oxygen. The zero-O2 half is the point: it is
    # the candidate family every CO2-information criterion scores at zero.
    grid = []
    for contrast in (feed, {**feed, "O2": 0.0}):
        grid.extend(rig.thin(design_mod.candidate_grid(
            bounds=table, seed=seed, feed_mol_frac=contrast), n_cap))
    n_fed = sum(1 for c in grid if c["base_conditions"]["feed_mol_frac"].get("O2"))
    ctx.log(f"scoring {len(grid)} candidates ({n_fed} at feed O2, "
            f"{len(grid) - n_fed} at zero O2) on CO2 + CO outlets")

    scored = predicted_divergence(competitors, grid, dt=dt)
    best = scored[0]
    if best["z2_total"] <= 0:
        raise ToolError(
            "no candidate separates the two posteriors: every predicted "
            "divergence is zero. The competitors may be the same optimum."
        )

    winner = dict(best["candidate"])
    winner["notes"] = (
        "DESIGNED by tcat-design (max-discrimination) between "
        f"{ctx.inputs[0]} and {ctx.inputs[1]}. Predicted separation "
        f"z2={best['z2_total']:.0f} ("
        + ", ".join(f"{k}: {v:.0f}" for k, v in best["z2_by_channel"].items())
        + "). The run whose outcome the two hypotheses disagree about most."
    )
    from tcat_data import validate_protocol
    check = validate_protocol(winner)
    if not check.ok:
        raise ToolError(
            "the designed protocol does not validate; refusing to propose an "
            f"experiment nobody can ingest:\n{check.render()}")
    (ctx.workdir / "protocol.json").write_text(
        json.dumps(winner, indent=2) + "\n", encoding="utf-8")

    def _row(rank, s):
        cand = s["candidate"]
        return {
            "rank": rank,
            "temperature_C": cand["base_conditions"]["temperature_K"] - 273.15,
            "o2_mol_frac": cand["base_conditions"]["feed_mol_frac"].get("O2", 0.0),
            "bit_period_s": cand["parameters"]["waveform"]["bit_period_s"],
            "register_length": cand["parameters"]["waveform"]["register_length"],
            "high_mol_frac": cand["parameters"]["high_mol_frac"],
            "z2_total": s["z2_total"],
            "z2_by_channel": s["z2_by_channel"],
        }

    (ctx.workdir / "design-report.json").write_text(json.dumps({
        "criterion": "max-discrimination",
        "competitors": list(ctx.inputs),
        "observables": ["CO2", "CO"],
        "n_candidates": len(scored),
        "ranking": [_row(i + 1, s) for i, s in enumerate(scored[:20])],
        "best_at_feed_o2": next(
            (_row(i + 1, s) for i, s in enumerate(scored)
             if s["candidate"]["base_conditions"]["feed_mol_frac"].get("O2")),
            None),
        "best_at_zero_o2": next(
            (_row(i + 1, s) for i, s in enumerate(scored)
             if not s["candidate"]["base_conditions"]["feed_mol_frac"].get("O2")),
            None),
        "caveats": (
            "Predictions are at each posterior's point estimate -- local, like "
            "every design here. The CO outlet is modelled as feed + scale * "
            "net production, the same convention the CO2 fit uses; using it as "
            "a fitted observable requires the designed run to log its valve "
            "schedule, which a designed protocol does by construction. The O2 "
            "contrast is binary {feed, 0}; intermediate levels were not swept."
        ),
    }, indent=2) + "\n", encoding="utf-8")

    top = _row(1, best)
    ctx.log(f"best: {top['temperature_C']:.0f} C, O2={top['o2_mol_frac']:.2f}, "
            f"{top['bit_period_s']} s bits, z2={top['z2_total']:.0f} "
            + str({k: round(v) for k, v in top['z2_by_channel'].items()}))


def _design_thermo(ctx: RunContext, mech, report, criterion) -> None:
    """Design over the PHYSICAL parameters, with temperature a design variable.

    Under the per-temperature parameterisation, a candidate at an unvisited
    temperature was not even in the model. Here (log10A, Ea, dH, dS) predict
    every temperature, and dH/dS are separated by the SLOPE of dG against T --
    so where in T the next run goes matters more than its waveform, and the
    Ds targets default to the thermochemistry block, because those constants
    are the deliverable.
    """
    if criterion != "ds-optimal":
        raise ToolError(
            "the thermodynamically consistent design implements ds-optimal "
            f"over the (dH, dS) block, not {criterion!r} -- the physical "
            "constants are the target, so an all-parameter criterion would "
            "spend the budget on pre-exponentials nobody asked about."
        )

    model, result = _posterior_from_report(mech, report)
    tau = float(report["tau_samples"])
    seed = int(ctx.parameters.get("seed", 1))
    dt = float(ctx.parameters.get("dt", 0.05))
    table_name, table = _table(ctx)
    rig_T = _rig_temperature(ctx)

    if "response_constraints" in table:
        def metrics_at(T):
            ref = _reference_candidate(table, T, seed)
            resp = _thermo_response(model, result, table, ref, dt)
            return resp.get("plateau_product_mol_frac", float("nan")), resp.get("plateau_conversion", float("nan"))
        window = _window(ctx, table, metrics_at, log=ctx.log, gas_names=model.mech.gas)
        temps = rig.window_temperatures(window, table["temperature_grid_points"]["value"])
    else:
        window = None
        temps = list(np.linspace(table["temperature_K"]["low"], table["temperature_K"]["high"], 4))
    full_grid = _grid_for(table, temperatures_K=temps, seed=seed)
    grid = rig.thin(full_grid, int(ctx.parameters.get("n_candidates", 240)))
    targets = [i for i, n in enumerate(model.names)
               if n.startswith(("dH_", "dS_"))]
    ctx.log(f"scoring {len(grid)} of {len(full_grid)} candidates under {table_name} over "
            f"the thermochemistry block (tau={tau:.1f})")

    # A wall-clock budget that REFUSES rather than truncates. Truncating would
    # make the artifact's content depend on machine speed while its id did not,
    # which is exactly what content addressing is for. So this decides whether
    # an artifact is committed at all -- and is therefore NOT hashed, because it
    # cannot change what a committed artifact says.
    try:
        scored, prior_sd, reduction = score_candidates(
            model, result, grid, targets=targets, tau=tau, dt=dt,
            budget_s=float(ctx.parameters.get("design_budget_s", 900.0)),
            log=ctx.log, table=table)
    except DesignBudgetExceeded as exc:
        raise ToolError(str(exc)) from exc
    refused = [s for s in scored if s.get("response") and not s["response"]["admissible"]]
    admitted = [s for s in scored if s not in refused]
    if not admitted:
        raise ToolError(
            f"every one of {len(scored)} candidates was refused by the rig table "
            f"{table_name}: " + "; ".join(sorted({s["response"]["refusal"] for s in refused})[:3]))
    sequence, final_sd = greedy_campaign(
        result, admitted, targets=targets, tau=tau, n_runs=3,
        free=reduction["free"], f_prior=reduction["f_prior"])
    ranked = list(admitted)  # score_candidates sorts by gain
    ranked_by = "ds gain per target"
    if rig_T is not None:
        def rate(s):
            r = rig.information_rate(s["ds_gain_per_target"],
                                     rig.schedule(table, s["candidate"], rig_T)["total_min"])
            return -r if r is not None else float("inf")
        ranked = sorted(admitted, key=rate)
        ranked_by = f"information rate per hour from the rig at {rig_T - 273.15:.0f} C"
    best = ranked[0]

    winner = dict(best["candidate"])
    winner["notes"] = (
        f"DESIGNED by tcat-design ({report.get('parameterisation')} posterior, "
        f"ds-optimal over the thermochemistry block) against {ctx.inputs[0]}. "
        f"Ds gain per target {best['ds_gain_per_target']:.2f}x; ranked by {ranked_by}. "
        "Temperature is a design variable under this parameterisation. "
        f"Bounds table {table_name}: {table['_provenance']}"
    )
    from tcat_data import validate_protocol
    check = validate_protocol(winner)
    if not check.ok:
        raise ToolError(
            "the designed protocol does not validate; refusing to propose an "
            f"experiment nobody can ingest:\n{check.render()}")
    (ctx.workdir / "protocol.json").write_text(
        json.dumps(winner, indent=2) + "\n", encoding="utf-8")

    usable = [i for i in targets
              if np.isfinite(prior_sd[i]) and prior_sd[i] > 1e-15]
    (ctx.workdir / "design-report.json").write_text(json.dumps({
        "criterion": "ds-optimal",
        "parameterisation": report.get("parameterisation"),
        "spec_id": mech.spec_id,
        "posterior_from": ctx.inputs[0],
        "parameters": list(model.names),
        "ds_targets": [model.names[i] for i in usable],
        "tau_samples": tau,
        "bounds_name": table_name,
        "bounds": table,
        "temperature_window": window,
        "rig_temperature_k": rig_T,
        "ranked_by": ranked_by,
        "n_candidates": len(scored),
        "n_candidates_in_grid": len(full_grid),
        "n_refused": len(refused),
        "refusals": _refusal_counts(s["response"] for s in refused),
        # What the criterion RESTS ON, beside what it recommends. `held` is the
        # leave-out set the estimates are biased by; `bounded_by_box_not_data`
        # names the parameters the data has not located inside their own
        # admissible range, so the prior that bounds them is the specification's
        # box rather than any measurement. A reader deciding whether to believe
        # a gain needs both.
        "held_at_current_values": reduction["held"],
        "bounded_by_box_not_data": reduction["box_capped"],
        "prior": ("fit covariance + maximum-entropy Gaussian matched to each "
                  "parameter's admissible range (Chaloner & Verdinelli 1995; "
                  "Franceschini & Macchietto 2008)"),
        "ranking": [{k: v for k, v in row.items() if not k.startswith("_")} for row in _rank_rows([
            {"rank": i + 1,
             "temperature_C": s["candidate"]["base_conditions"]["temperature_K"] - 273.15,
             "bit_period_s": s["candidate"]["parameters"]["waveform"]["bit_period_s"],
             "register_length": s["candidate"]["parameters"]["waveform"]["register_length"],
             "high_mol_frac": s["candidate"]["parameters"]["high_mol_frac"],
             "streams_sccm": _streams_of(s["candidate"]),
             "ds_gain_per_target": s["ds_gain_per_target"],
             "dir_ratio": s["dir_ratio"],
             "response": s.get("response", {}),
             "_candidate": s["candidate"], "_gain": s["ds_gain_per_target"]}
            for i, s in enumerate(ranked[:20])], table, rig_T)],
        "greedy_campaign_note": (
            "Three runs chosen one after another by gain alone, each against the posterior "
            "the previous one leaves: NOT time-aware, kept for the interval forecast below. "
            "The recommendation is protocol.json, one next run."),
        "greedy_campaign": [
            {"run": i + 1,
             "temperature_C": pick["candidate"]["base_conditions"]["temperature_K"] - 273.15,
             "bit_period_s": pick["candidate"]["parameters"]["waveform"]["bit_period_s"],
             "cumulative_gain_per_target": pick["cumulative_gain_per_target"]}
            for i, pick in enumerate(sequence)
        ],
        "predicted_interval_widths_95": {
            model.names[i]: {"prior": float(2 * 1.96 * prior_sd[i]),
                             "after_campaign": float(2 * 1.96 * final_sd[i])}
            for i in usable
        },
        "caveats": (
            "Local design at the current estimate, on a ridged landscape: "
            "gains are bounded by the box prior, so a gain near 1 means the "
            "designed run does not locate that target inside its admissible "
            "range -- an honest null, not a scoring failure. Gain magnitudes "
            "remain local predictions rather than forecasts, and the "
            "extreme-temperature "
            "recommendation is simultaneously the strongest test of the "
            "Arrhenius/detailed-balance structure -- an extrapolation, and "
            "deliberately so."
        ),
    }, indent=2) + "\n", encoding="utf-8")

    ctx.log(
        f"best: {winner['base_conditions']['temperature_K'] - 273.15:.0f} C, "
        f"bit period {winner['parameters']['waveform']['bit_period_s']} s; "
        "greedy sequence "
        + " -> ".join(f"{p['candidate']['base_conditions']['temperature_K'] - 273.15:.0f}C"
                      for p in sequence))


DESIGN = Tool(
    spoke=SPOKE,
    version=__version__,
    # The tcat-* libraries whose source is part of this tool's identity. Declared,
    # and a test asserts the declaration covers the measured import closure.
    libraries=("tcat_kinetics",),
    name="tcat-design",
    prefix="design",
    help="Rank candidate PRBS experiments against the current posterior.",
    epilog=("Fix-and-design: parameters the fit could not separate are pinned at\n"
            "their estimates and the design targets what is left."),
    run=_design,
    min_inputs=1,
    # 2 only for criterion=max-discrimination (the competing hypothesis);
    # every single-posterior criterion still takes exactly one fit.
    max_inputs=2,
    add_arguments=_design_arguments,
    hashed_parameters=_design_hashed,
    artifact_name=_design_name,
    default_durability="durable",
    notes="Bayesian-augmented information, exact jacfwd sensitivities; candidates "
          "enumerated inside a rig table the campaign supplies, hashed by content; "
          "response constraints and a wall-clock schedule where the table carries them.",
)


design_main = entry_point(DESIGN)

