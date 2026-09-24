"""`tcat-design`: the CLI, split out of tcat_coox/tools.py on 2026-09-08 by call graph --
every name here is reachable from this tool's registration and no other tool's.

The original tools.py docstring, for the record:

---

The three conforming commands this spoke provides.

    tcat-ingest-coox     --manifest <dataset.json>      -> canonical artifact
    tcat-calibrate-coox  --in RAW --in CAL              -> derived artifact
    tcat-fit-coox        --in CONC [--in CONC ...]      -> uncertainty ensemble

Each is checked black-box against the hub's declaration:

    tcat-conform tcat-fit-coox --as tcat-fit

The contract obligations -- exactly one artifact id on stdout, deterministic
ids, `--dry-run` that writes nothing, atomic commit, a provenance record -- are
carried by the SDK's `Tool`. What is left here is the three things only this
spoke knows: its flags, which of them enter the hash, and what to write.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from tcat_design import __version__  # noqa: E402
from tcat_tool.sdk.contract import RunContext, Tool, ToolError, entry_point
from . import design as design_mod
from tcat_kinetics import mechanism as mech_mod
from tcat_kinetics._cli import _short_name  # noqa: F401

#: This repository, stamped into every record this tool writes (not hashed:
#: the identity is the source digest; this says where that source lives).
SPOKE = "tcat-design"
from tcat_kinetics.thermo_model import JOINT_PARAMETERISATIONS, build_from_spec
from .criteria import BOX_PRIOR_Z, DesignBudgetExceeded, greedy_campaign, predicted_divergence, score_candidates
# DEBT (Stage 2): design reaches into the FITTER for one dataclass, to rebuild a
# posterior from a fit's report. The shape it needs -- names, theta, covariance,
# parameterisation -- is a property of the MODEL's posterior, not of the fitter, and
# belongs in tcat_kinetics as a `Posterior` that both produce and consume. Until
# then this is the one line that makes tcat_fit part of tcat_design's closure.
from tcat_fit.joint import JointFitResult


def _design_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--criterion", default="ds-optimal",
                   help="design criterion from the hub's `design-criteria` registry")
    p.add_argument("--protocol", default="prbs",
                   help="protocol family to design over")
    p.add_argument("--n-candidates", type=int, default=240,
                   help="grid size cap; the enumerated grid is truncated to this")
    p.add_argument("--dt", type=float, default=0.05,
                   help="integration timestep for candidate simulation")
    p.add_argument("--bounds", default="prototype-2026-08-25",
                   help="which design-bounds table to use")
    p.add_argument("--seed", type=int, default=1,
                   help="LFSR seed proposed for every candidate")


def _design_hashed(args, params: dict) -> dict:
    """Everything that changes which experiment is proposed.

    `--bounds` is hashed by NAME because the bounds table is prototype data
    derived from the measured envelope, not reactor limits anyone has signed
    off: when Rioux supplies real limits the table changes, and every design
    computed under the old one must remain distinguishable rather than being
    silently superseded.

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
    out.setdefault("bounds", args.bounds)
    out.setdefault("seed", args.seed)
    return out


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
            "needs an axial score_candidate, which is not implemented -- see "
            "AFFILIATED-TOOLS.md and the September agenda."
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
    feed_o2 = _feed_o2(report)
    bounds = design_mod.parameter_bounds(mech)
    grid = design_mod.candidate_grid(
        anchor_temperature_K=anchor["temperature_K"], feed_o2=feed_o2,
        seed=int(ctx.parameters.get("seed", 1)),
    )[: int(ctx.parameters.get("n_candidates", 240))]
    ctx.log(f"scoring {len(grid)} candidates (sigma^2 = {sigma2:.3e})")

    scores = []
    for i, candidate in enumerate(grid):
        scores.append(design_mod.score_candidate(
            mech, candidate,
            free_estimate=estimate, prior_covariance=free_cov,
            free_indices=free_indices, target_positions=targets,
            sigma2=sigma2, dt=float(ctx.parameters.get("dt", 0.05)),
            bounds=bounds,
        ))
        if (i + 1) % 40 == 0:
            ctx.log(f"  {i + 1}/{len(grid)}")

    key = CRITERION_KEYS[criterion]
    ranked = sorted(scores, key=lambda s: getattr(s, key))
    best = ranked[0]

    winner = dict(best.candidate)
    winner["notes"] = (
        f"DESIGNED by tcat-design-coox under {criterion}, against the posterior "
        f"in {ctx.inputs[0]}. Ds gain {best.ds_gain:.3f}x on targets "
        + ", ".join(names[free_indices[t]] for t in targets)
        + f"; dynamic information ratio {best.dir_ratio:.1f}. "
        + ("PINNED for this design: "
           + "; ".join(f"{p.name} ({p.reason})" for p in pins)
           if pins else "No parameters needed pinning.")
        + " Bounds are PROTOTYPE, derived from the measured campaign envelope "
          "and pending Rioux-lab sign-off -- see the design report."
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

    inert = [s for s in scores if s.dir_ratio < 1.0]
    (ctx.workdir / "design-report.json").write_text(json.dumps({
        "criterion": criterion,
        "spec_id": mech.spec_id,
        "posterior_from": ctx.inputs[0],
        "parameters": names,
        "pinned": [{"name": p.name, "reason": p.reason} for p in pins],
        "ds_targets": [names[free_indices[t]] for t in targets],
        "residual_variance": sigma2,
        # What the Ds gains are ratios against. Recorded so a consumer that
        # re-derives a gain (pipeline/run_doe_loop.py) can use the same prior
        # instead of a second opinion -- see design.bayesian_prior.
        "prior": {
            "form": "fit-covariance-plus-box",
            "box_z": BOX_PRIOR_Z,
            "free_parameters": [names[i] for i in free_indices],
            "lower": [float(bounds[0][i]) for i in free_indices],
            "upper": [float(bounds[1][i]) for i in free_indices],
        },
        "bounds": design_mod.PROTOTYPE_BOUNDS,
        "n_candidates": len(scores),
        "n_inert_candidates": len(inert),
        "inert_note": (
            "A candidate whose predicted observable never moves more than ~1 "
            "sigma cannot identify anything, whatever its determinant says. "
            "Counted here as a triage check on the grid, not silently dropped."
        ),
        "ranking": [
            {
                "rank": i + 1,
                "temperature_C": s.candidate["base_conditions"]["temperature_K"] - 273.15,
                "bit_period_s": s.candidate["parameters"]["waveform"]["bit_period_s"],
                "register_length": s.candidate["parameters"]["waveform"]["register_length"],
                "high_mol_frac": s.candidate["parameters"]["high_mol_frac"],
                "log_det_v_post": s.log_det_v_post,
                "ds_log_det_v_targets": s.ds_log_det_v_targets,
                "e_max_eig_v": s.e_max_eig_v,
                "ds_gain": s.ds_gain,
                "dir_ratio": s.dir_ratio,
            }
            for i, s in enumerate(ranked[:20])
        ],
        "caveats": (
            "Local design at the current estimate: the information matrix is "
            "evaluated where the fit landed, so a design is only as good as that "
            "estimate. The loop is self-correcting in the usual way -- design, "
            "measure, refit, redesign -- but a single round proves nothing on its "
            "own. Validate with predicted-vs-actual information gain (the closed "
            "loop in pipeline/run_doe_loop.py) before trusting a ranking."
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


def _feed_o2(report):
    return 0.195


class _TemperatureStub:
    """A run knowing only its temperature -- what build_from_spec needs when
    reconstructing a fitted model from a report rather than from data."""

    def __init__(self, temperature_K):
        self.temperature_K = temperature_K


def _posterior_from_report(mech, report):
    """Rebuild the (model, result) pair a joint fit's report describes."""
    stubs = [_TemperatureStub(t) for t in report["run_temperatures_K"]]
    model = build_from_spec(mech, stubs)
    result = JointFitResult(
        theta=np.asarray(report["theta"], dtype=float),
        covariance=np.asarray(report["covariance"], dtype=float),
        names=tuple(report["parameters"]),
        per_run_r2=list(report["per_run_r_squared"]),
        rss=float(report["rss"]), n_points=int(report["n_points"]),
        converged=True, message="")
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
    competitors, feed_o2, anchor_T = [], None, None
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
        feed_o2 = float(report["feed_o2_mol_frac"])
        anchor_T = max(report["run_temperatures_K"])
        ctx.log(f"competitor {index}: {mech.spec_id}, "
                f"start {report.get('start_label', '?')}, "
                f"rss {report['rss']:.3e}")

    n_cap = int(ctx.parameters.get("n_candidates", 240))
    dt = float(ctx.parameters.get("dt", 0.05))
    seed = int(ctx.parameters.get("seed", 1))
    # The measured feed AND zero oxygen. The zero-O2 half is the point: it is
    # the candidate family every CO2-information criterion scores at zero.
    grid = []
    for o2 in (feed_o2, 0.0):
        grid.extend(design_mod.candidate_grid(
            anchor_temperature_K=anchor_T, feed_o2=o2, seed=seed)[:n_cap])
    ctx.log(f"scoring {len(grid)} candidates ({n_cap} at feed O2, "
            f"{len(grid) - n_cap} at zero O2) on CO2 + CO outlets")

    scored = predicted_divergence(competitors, grid, dt=dt)
    best = scored[0]
    if best["z2_total"] <= 0:
        raise ToolError(
            "no candidate separates the two posteriors: every predicted "
            "divergence is zero. The competitors may be the same optimum."
        )

    winner = dict(best["candidate"])
    winner["notes"] = (
        "DESIGNED by tcat-design-coox (max-discrimination) between "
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

    grid = design_mod.candidate_grid(
        anchor_temperature_K=max(report["run_temperatures_K"]),
        feed_o2=float(report["feed_o2_mol_frac"]),
        seed=int(ctx.parameters.get("seed", 1)),
    )[: int(ctx.parameters.get("n_candidates", 240))]
    targets = [i for i, n in enumerate(model.names)
               if n.startswith(("dH_", "dS_"))]
    ctx.log(f"scoring {len(grid)} candidates over the thermochemistry block "
            f"(tau={tau:.1f})")

    # A wall-clock budget that REFUSES rather than truncates. Truncating would
    # make the artifact's content depend on machine speed while its id did not,
    # which is exactly what content addressing is for. So this decides whether
    # an artifact is committed at all -- and is therefore NOT hashed, because it
    # cannot change what a committed artifact says.
    try:
        scored, prior_sd, reduction = score_candidates(
            model, result, grid, targets=targets, tau=tau,
            dt=float(ctx.parameters.get("dt", 0.05)),
            budget_s=float(ctx.parameters.get("design_budget_s", 900.0)),
            log=ctx.log)
    except DesignBudgetExceeded as exc:
        raise ToolError(str(exc)) from exc
    sequence, final_sd = greedy_campaign(
        result, scored, targets=targets, tau=tau, n_runs=3,
        free=reduction["free"], f_prior=reduction["f_prior"])
    best = scored[0]

    winner = dict(best["candidate"])
    winner["notes"] = (
        f"DESIGNED by tcat-design-coox ({report.get('parameterisation')} posterior, "
        f"ds-optimal over the thermochemistry block) against {ctx.inputs[0]}. "
        f"Ds gain per target {best['ds_gain_per_target']:.2f}x. Temperature is "
        "a design variable under this parameterisation; the bounds are "
        "PROTOTYPE pending Rioux-lab sign-off."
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
        "bounds": design_mod.PROTOTYPE_BOUNDS,
        "n_candidates": len(scored),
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
        "ranking": [
            {"rank": i + 1,
             "temperature_C": s["candidate"]["base_conditions"]["temperature_K"] - 273.15,
             "bit_period_s": s["candidate"]["parameters"]["waveform"]["bit_period_s"],
             "register_length": s["candidate"]["parameters"]["waveform"]["register_length"],
             "high_mol_frac": s["candidate"]["parameters"]["high_mol_frac"],
             "ds_gain_per_target": s["ds_gain_per_target"],
             "dir_ratio": s["dir_ratio"]}
            for i, s in enumerate(scored[:20])
        ],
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
    libraries=("tcat_kinetics", "tcat_fit"),  # tcat_fit for ONE dataclass (JointFitResult); the debt is named at the import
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
    notes="tcat-campaign-coox. Bayesian-augmented information, exact jacfwd "
          "sensitivities, PROTOTYPE bounds pending Rioux sign-off.",
)


design_main = entry_point(DESIGN)

