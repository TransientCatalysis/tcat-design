"""Design criteria shared by both posteriors, and the joint (thermodynamic) path.

One prior (`bayesian_prior`: the fit's precision plus each parameter's box, on the
subspace the fit determined), one inverse (`_precision`), one log-determinant
(`_logdet`) and one set of criteria (`posterior_criteria`) serve the
per-temperature scorer in `design.py` and the joint scorer here, so a gain means
the same thing on both paths.

The joint path: under an `arrhenius-detailed-balance` (or TST) posterior the
fitted quantities are (log10A, Ea, dH, dS) and they predict every temperature, so
TEMPERATURE is a design variable and Ds on the thermochemistry block is the
criterion. It designs on a REDUCED, full-rank information matrix (the fit's free
set, Eghtesadi & McAuley's leave-out), with the box prior, a greedy multi-run
sequence, and a wall-clock budget that refuses rather than truncates. It depends
on the kinetics library only and reads the fit's report artifact.
"""

from __future__ import annotations

import numpy as np

from tcat_kinetics import integrate as _int
from tcat_kinetics import thermo, waveform
from . import rig
from tcat_kinetics.thermo_model import _effective_gas


#: Coverage of the box a Gaussian prior is matched to. 1.96 sigma each side, so
#: the prior's 95% interval IS the admissible range -- the parameter is asserted
#: to lie in its own published bounds, and nothing narrower is claimed.
BOX_PRIOR_Z = 1.96


class DesignBudgetExceeded(RuntimeError):
    """Scoring cost more wall clock than the caller allowed.

    Raised, never used to truncate. A budget that stopped early and committed
    whatever it had would make the artifact depend on how fast the machine was
    -- two runs of the same command producing different content under one id,
    which is the property content addressing exists to rule out. So the budget
    decides whether an artifact is committed AT ALL, and the id keeps meaning
    what it says.
    """


def _scatter_diag(values, free, n):
    """Reduced-space per-parameter numbers, back in full-space order.

    A held parameter reads `inf`, not zero: the design did not shrink it and
    saying so as "no uncertainty" is the one reading that must not be available.
    """
    out = np.full(n, np.inf)
    out[np.asarray(free, dtype=int)] = values
    return out


def score_candidates(model, result, candidates, *, targets, tau, dt, observed,
                     budget_s=None, log=None, table=None):
    """Bayesian-augmented Ds scoring of candidates INCLUDING their temperature.

    `dt` and `observed` are the FIT's (its time step and the gas species it
    fitted); the model carries the fit's solver.

    `table` is the design-bounds table; with response constraints, each candidate's
    predicted trace is tested before its Jacobian is computed and a refused one is
    scored at zero gain with the refusal named (`rig.response`).

    `targets` are indices into model.names -- the physically meaningful block
    the design should shrink. Both the prior and the candidate information are
    deflated by tau, so predicted posterior intervals sit on the same honest
    scale as the fit's reported errors. Local design at the current estimate:
    valid nearby, which is the standing argument for running the loop
    sequentially rather than designing once.
    """
    import time

    import jax
    import jax.numpy as jnp

    _integrate, production = model.integrator()
    clean = _int.clean_surface(model.mech)
    _, _, _, _, iscale = model.slices()

    say = log or (lambda _s: None)
    sigma2_eff = (result.rss / max(result.n_points - model.n_params, 1)) * tau

    # LEAVE OUT, THEN INVERT -- the published order, and the opposite of what
    # this did until 2026-09-03.
    #
    # Eghtesadi & McAuley compare three treatments of a non-invertible Fisher
    # information matrix in sequential MBDoE: leave the offending parameters out
    # and design on a reduced, full-rank FIM (LO); pseudo-invert the full FIM
    # (PI); or an ad-hoc optimisation-free rule. Their measured conclusion is
    # that a reduced FIM with full rank "leads to more reliable model
    # predictions for a variety of cases than the alternative approach using the
    # pseudoinverse of the FIM" (AIChE J. 2016, 10.1002/aic.15096; the three-way
    # comparison is IECR 2018, 10.1021/acs.iecr.8b03047).
    #
    # This took the PI route and paid for it twice. `fit_joint` writes `inf` on
    # the covariance diagonal for a parameter the guard refused -- an honest
    # statement that the data does not bound it -- and `np.linalg.pinv` on such
    # a matrix does not raise: LAPACK's SVD fails to converge and SPINS.
    # Measured on a joint fit where most parameters had unbounded prior
    # variance: one small pinv ran for minutes without returning, and the design
    # burned hours of a notebook execution before it was killed.
    # A hang is the worst failure shape available, because it reads as progress.
    #
    # WHAT IT COSTS, since it is not free: holding the left-out parameters makes
    # every estimate here BIASED by however wrong those held values are. Kim &
    # Lee (Comput. Chem. Eng. 2022, 10.1016/j.compchemeng.2022.107667) put the
    # criterion on the mean squared error of exactly this biased estimator
    # rather than on variance alone, warning that it "can be negatively affected
    # by erroneous initial guesses". Ds here is still a variance criterion, so
    # the bias is CARRIED rather than optimised against -- `held` is returned so
    # a caller can name the values it rests on. The MSE form is the documented
    # next step and the subset half already exists in `estimability.py` (Yao et
    # al. 2003; Wu, McAuley & Harris, IECR 2011, 10.1021/ie202352f).
    # AND A CAUTION THE OPTIMISM DESERVES. Transtrum et al. (PLoS Comput. Biol.
    # 12(12) 2016, e1005227) show that on SLOPPY models -- which this one
    # demonstrably is, with 14 of 19 parameters unbounded at the joint optimum --
    # designing complementary experiments can "inadvertently make details that
    # were omitted from the model become relevant". Parameters then become
    # estimable while the model acquires systematic error and ends up LESS
    # predictive than it was in the sloppy regime. So a successful design here
    # is not self-evidently progress: it is a hypothesis that the model survives
    # the experiment it asked for, and the discrimination criterion beside this
    # one is the check on that rather than an alternative to it.
    cov = np.asarray(result.covariance, dtype=float) * tau
    box = np.asarray(model.upper) - np.asarray(model.lower)
    diag = np.diag(cov)
    # WHAT GETS LEFT OUT, and what deliberately does NOT.
    #
    # Only what makes the matrix non-invertible: a non-finite prior variance, or
    # a numerically zero one (a parameter pinned at a bound, whose column the
    # fit zeroed). That is the LO rule as published, and no more.
    #
    # A merely WIDE prior stays in. A first version of this excluded any
    # parameter whose prior 95% interval was wider than its own admissible box,
    # which sounds prudent and is backwards: a badly determined parameter is
    # precisely what a design exists to improve, and excluding it leaves the
    # criterion nothing to do. On the TST joint fit that rule reduced the
    # designable set to `log10_scale` alone. The incoherence it was written to
    # prevent -- gains of 1e9, and six of eight predicted intervals WIDENING as
    # data was added -- came from pseudo-inverting a singular matrix, not from
    # wide priors: with f_prior positive definite on the reduced set and f_cand
    # positive semi-definite, v_post <= v_prior holds by construction, so a
    # widening interval is now unrepresentable rather than merely unlikely.
    # THE FREE SET COMES FROM THE FIT, not from a second opinion formed here.
    #
    # Until 2026-09-07 this re-derived it from covariance invertibility while
    # the fit derived it from orthogonalisation, and the two disagreed on the
    # same optimum and the same Jacobian: the fit called dSact_k4 / dSact_k5 /
    # dS_CO2* unrankable, this called dSact_k2 / dSact_k4 / dHact_k4
    # non-invertible -- one name in common out of six, with dS_CO2* named
    # unrankable by the fit and used as a Ds TARGET here. The design was
    # optimising to shrink a direction the fit already knew was absent.
    #
    # `solution_geometry` is now that single determination, recorded in the fit
    # artifact. Consuming it makes the disagreement unrepresentable rather than
    # unlikely. The invertibility test survives as a NECESSARY extra condition,
    # because a covariance carrying `inf` cannot be inverted whatever the
    # geometry says -- and inverting one is what hung this function for 2h15m.
    invertible = (np.isfinite(cov).all(axis=0) & np.isfinite(diag)
                  & (diag > 1e-30))
    recorded = getattr(result, "geometry", None) or {}
    if recorded.get("free"):
        by_name = {n: i for i, n in enumerate(model.names)}
        from_fit = np.zeros(len(model.names), dtype=bool)
        for name in recorded["free"]:
            if name in by_name:
                from_fit[by_name[name]] = True
        estimable = invertible & from_fit
        dropped = [model.names[i] for i in np.where(invertible & ~from_fit)[0]]
        if dropped:
            say(f"  the fit's geometry excludes {dropped} that the covariance "
                "alone would have kept; deferring to the fit")
    else:
        # A fit minted before geometry was recorded. Fall back, and SAY so --
        # silently reverting to the second opinion is how the two drifted.
        say("  no geometry recorded on this fit; falling back to covariance "
            "invertibility, which is the pre-2026-09-07 rule and may disagree "
            "with the fit's own estimability reading")
        estimable = invertible
    free = np.where(estimable)[0]
    wide = [model.names[i] for i in free
            if diag[i] > (box[i] / (2 * 1.96)) ** 2]
    held = [model.names[i] for i in np.where(~estimable)[0]]
    if len(free) == 0:
        raise ValueError(
            "no parameter's prior variance is both finite and inside its own "
            "admissible range at this estimate; nothing a local design can "
            "improve")
    if held:
        import warnings

        warnings.warn(
            f"designing on a reduced parameter set: holding {held} at their "
            "current values, because the data does not bound them inside their "
            "own range. Estimates of the rest are biased by however wrong those "
            "held values are (Kim & Lee 2022).", stacklevel=3)
    say(f"  leaving out {len(held)} of {len(cov)} parameters; designing on "
        f"{[model.names[i] for i in free]}")
    if wide:
        say(f"  of those, {len(wide)} start wider than their own admissible "
            f"range and are the ones with most to gain: {wide}")

    position = {int(j): i for i, j in enumerate(free)}
    targets = [t for t in targets if estimable[t]]
    if not targets:
        raise ValueError(
            "every requested design target was left out as unestimable; the "
            f"reduced set is {[model.names[i] for i in free]}")
    red = [position[t] for t in targets]
    # The prior is the fit's own curvature PLUS each parameter's box; see
    # `box_information` for why a determinant ratio needs the second term. ONE
    # prior for both paths (`bayesian_prior`), so the precision is the
    # eigen-inverse rather than `pinv` with its default cutoff, which drops the
    # best-determined directions once one variance is huge.
    cov_free = cov[np.ix_(free, free)]
    f_prior, v_prior, basis = bayesian_prior(cov_free, model.lower, model.upper, free)
    target_rows = np.eye(len(free))[red] @ basis
    ds_prior = _logdet(target_rows @ v_prior @ target_rows.T)
    prior_sd = np.sqrt(np.clip(np.diag(basis @ v_prior @ basis.T), 0, np.inf))
    box_variance = 1.0 / np.diag(box_information(model.lower, model.upper, free))
    capped = [model.names[j] for i, j in enumerate(free)
              if cov_free[i, i] > box_variance[i]]
    if capped:
        say(f"  {len(capped)} parameter(s) start wider than their own "
            f"admissible range, so the box is what bounds them rather than "
            f"the data: {capped}")

    theta_star = jnp.asarray(result.theta)
    scored = []
    started = time.monotonic()
    for index, cand in enumerate(candidates):
        if budget_s is not None and time.monotonic() - started > budget_s:
            raise DesignBudgetExceeded(
                f"scored {index} of {len(candidates)} candidates in "
                f"{time.monotonic() - started:.0f} s, over the {budget_s:.0f} s "
                "budget. Scoring one candidate means a forward-mode Jacobian "
                "over every parameter through a full trajectory, so cost scales "
                "with the candidate's duration, 1/dt, and the stiffness of the "
                "constants the posterior implies at that candidate's "
                "TEMPERATURE -- an extrapolated temperature on a barrierless "
                "step is the expensive case. Raise --param design_budget_s, cut "
                "--param n_candidates.")
        t_K = cand["base_conditions"]["temperature_K"]
        gas = np.array([thermo.gas_gibbs(name, t_K) for name in model.mech.gas])
        # Recompute the parent-frame gas term at the CANDIDATE's temperature.
        gas_term = _effective_gas(model) @ gas
        y_np = rig.forcing(model.mech, cand, dt)
        y = jnp.asarray(y_np)

        def predict(theta):
            k = 10.0 ** model.log10_constants(theta, t_K, gas_term)
            return 10.0 ** theta[iscale] * production(k, y, dt, clean, observed)

        began = time.monotonic()
        pred = np.asarray(predict(theta_star))
        resp = rig.response(table, cand, y_np, pred, model.mech.gas) if table else {}
        if resp and not resp["admissible"]:
            say(f"  candidate {index + 1}/{len(candidates)} ({t_K - 273.15:.0f} C) "
                f"refused: {resp['refusal']}")
            scored.append({"candidate": cand, "ds_gain_per_target": 0.0,
                           "posterior_sd": _scatter_diag(prior_sd, free, len(cov)),
                           "information": np.zeros((len(free), len(free))),
                           "dir_ratio": float("nan"), "response": resp,
                           "note": f"refused by the rig table: {resp['refusal']}"})
            continue
        jac = np.asarray(jax.jacfwd(predict)(theta_star))
        say(f"  candidate {index + 1}/{len(candidates)} "
            f"({t_K - 273.15:.0f} C, {len(y)} steps) "
            f"scored in {time.monotonic() - began:.1f} s")
        if not (np.isfinite(pred).all() and np.isfinite(jac).all()):
            # A candidate the model cannot integrate at (an extrapolated
            # temperature blowing up a stiff mode) carries no usable
            # information -- score it as such rather than letting one NaN
            # poison the greedy accumulation for every candidate after it.
            scored.append({"candidate": cand, "ds_gain_per_target": 0.0,
                           "posterior_sd": _scatter_diag(prior_sd, free, len(cov)),
                           "information": np.zeros((len(free), len(free))),
                           "dir_ratio": float("nan"),
                           "note": "model not integrable at this candidate"})
            continue
        # The candidate's information is taken on the SAME reduced set, so the
        # sum is full rank and the inverse is an inverse rather than a pinv of a
        # singular matrix.
        jac_red = jac[:, free]
        f_cand = jac_red.T @ jac_red / sigma2_eff
        crit = posterior_criteria(f_prior, v_prior, basis.T @ f_cand @ basis, target_rows)
        scored.append({
            "candidate": cand,
            "ds_gain_per_target": crit["ds_gain_per_target"],
            "posterior_sd": _scatter_diag(
                np.sqrt(np.clip(np.diag(basis @ crit["v_post"] @ basis.T), 0, np.inf)),
                free, len(cov)),
            "information": f_cand,
            "dir_ratio": float(np.max(np.abs(pred - pred[-1]))
                               / np.sqrt(sigma2_eff)),
            "response": resp,
        })
    scored.sort(key=lambda s: -s["ds_gain_per_target"])
    return (scored,
            _scatter_diag(prior_sd, free, len(cov)),
            {"ds_prior": ds_prior, "free": [int(i) for i in free],
             "held": held, "wide": wide, "f_prior": f_prior, "basis": basis,
             "box_capped": capped})


def predicted_divergence(competitors, candidates, *, dt, species):
    """Predicted separation between two fitted posteriors, per candidate.

    `competitors` is two (model, result, sigma2_eff, tau) tuples; `species` are
    the channels scored -- the fits' observed species and the candidates' dosed
    species, which the caller reads from the fits and the grid -- and a species a
    competitor's mechanism lacks is refused by name. For each
    candidate, each competitor predicts each listed gas channel as
    outlet = feed + scale * net production -- exactly how the CO2 channel is
    fitted, extended to the dosed species. The score per channel is
    sum((y_A - y_B)^2) / (sigma2 * tau), an expected total z^2 at the
    effective sample count: how loudly the run's OUTCOME would contradict one
    of the two hypotheses. Parameter-precision criteria cannot ask this --
    they see one posterior at a time -- and no CO2-only criterion can see a
    zero-O2 candidate at all, because with no oxygen both hypotheses predict
    an identically zero CO2 trace. The discriminating signal of a CO-only
    dose lives in the CO outlet.

    Predicting the outlet of the DOSED species is legitimate for a designed
    run in a way it is not for the archive: a designed run logs its valve
    schedule, so the feed is known and the outlet is a real observable,
    where an unlogged valve schedule forces the measured CO to serve as forcing.
    """
    if len(competitors) != 2:
        raise ValueError(f"discrimination compares exactly 2 posteriors, "
                         f"got {len(competitors)}")
    import jax.numpy as jnp

    species = tuple(species)
    for model, _r, _s2, _tau in competitors:
        missing = [sp for sp in species if sp not in model.mech.gas]
        if missing:
            raise ValueError(f"species {missing} are not gases of {model.mech.spec_id} "
                             f"({list(model.mech.gas)}); a competitor cannot predict them")
    sigma2 = max(c[2] for c in competitors)
    tau = max(c[3] for c in competitors)
    compiled = []
    for model, result, _s2, _tau in competitors:
        _integrate, production = model.integrator()
        compiled.append((model, result, production,
                         _int.clean_surface(model.mech)))

    scored = []
    for cand in candidates:
        t_K = cand["base_conditions"]["temperature_K"]
        predictions = {sp: [] for sp in species}
        feasible = True
        for model, result, production, clean in compiled:
            gas = np.array([thermo.gas_gibbs(name, t_K)
                            for name in model.mech.gas])
            gas_term = _effective_gas(model) @ gas
            y = jnp.asarray(waveform.synthesize(
                model.mech, cand["parameters"], cand["base_conditions"], dt))
            theta = jnp.asarray(result.theta)
            _, _, _, _, iscale = model.slices()
            k = 10.0 ** model.log10_constants(theta, t_K, gas_term)
            scale = 10.0 ** float(result.theta[iscale])
            gas_index = {n: i for i, n in enumerate(model.mech.gas)}
            for sp in species:
                pred = (np.asarray(y[:, gas_index[sp]])
                        + scale * np.asarray(
                            production(k, y, dt, clean, sp)))
                if not np.isfinite(pred).all():
                    feasible = False
                predictions[sp].append(pred)
        if not feasible:
            scored.append({"candidate": cand, "z2_total": 0.0,
                           "z2_by_channel": {},
                           "note": "a competitor cannot predict this candidate"})
            continue
        z2 = {sp: float(((p[0] - p[1]) ** 2).sum() / (sigma2 * tau))
              for sp, p in predictions.items()}
        scored.append({"candidate": cand,
                       "z2_total": float(sum(z2.values())),
                       "z2_by_channel": z2})
    scored.sort(key=lambda s: -s["z2_total"])
    return scored


def greedy_campaign(result, scored, *, targets, tau, n_runs=3, free=None,
                    f_prior=None, basis=None):
    """Sequential Ds over the reduced set.

    `f_prior` is `score_candidates`'s own prior matrix, passed through rather
    than rebuilt, with its `basis` (the determined subspace it is written in; the
    identity on the free set when absent). Rebuilding it here is how the pseudo-inverse defect came to
    live in both functions at once and had to be fixed twice; the box prior
    would divide the same way, and two functions disagreeing about the prior
    would make the greedy campaign's gains incomparable with the ranking's.
    """
    """Pick experiments one at a time, each against the accumulated posterior.

    Reuses the information matrices `score_candidates` already computed, so
    the sequence costs nothing extra. Greedy, not optimal -- and candidates
    may repeat, which is itself informative: replication at an extreme
    temperature IS the classic design for a slope.

    `free` is the reduced parameter set `score_candidates` designed on, and it
    must be passed: the information matrices in `scored` are on THAT set, and
    the prior has to be reduced the same way or the two do not conform. Leaving
    it out was the second home of the same defect -- this function pseudo-
    inverted the FULL covariance, which for a fit with any parameter on a bound
    contains `inf`, and LAPACK's SVD then spins rather than raising. Fixing it
    in `score_candidates` alone moved the hang here rather than removing it.
    """
    cov = np.asarray(result.covariance, dtype=float) * tau
    if free is None:
        diag = np.diag(cov)
        free = np.where(np.isfinite(cov).all(axis=0) & np.isfinite(diag)
                        & (diag > 1e-30))[0]
    free = np.asarray(free, dtype=int)
    position = {int(j): i for i, j in enumerate(free)}
    full_targets = [t for t in targets if t in position]
    dropped = [t for t in targets if t not in position]
    if dropped:
        # Named, and a warning rather than a failure: a target whose prior
        # curvature is zero or non-finite is one no local design can act on,
        # but the others still can be. Naming it is the whole point -- the
        # symptom without it is every candidate scoring +inf and greedy
        # reporting "no candidate works", two steps from the cause.
        import warnings

        warnings.warn(
            "dropped design targets with zero or non-finite prior curvature "
            f"(nothing a local design can improve): "
            f"{[result.names[t] for t in dropped]}", stacklevel=2)
    if not full_targets:
        raise ValueError(
            "every requested target has zero prior curvature at this estimate; "
            "there is nothing a local design can improve. The reduced set is "
            f"{[result.names[i] for i in free]}")
    basis = np.eye(len(free)) if basis is None else np.asarray(basis, dtype=float)
    rows = np.eye(len(free))[[position[t] for t in full_targets]] @ basis
    f_run = (np.asarray(f_prior, dtype=float) if f_prior is not None
             else _precision(cov[np.ix_(free, free)]))
    if f_run.shape != (basis.shape[1], basis.shape[1]):
        raise ValueError(
            f"f_prior is {f_run.shape} on a determined subspace of {basis.shape[1]}; pass "
            "the matrix and basis score_candidates returned")
    v0 = _precision(f_run)
    ds0 = _logdet(rows @ v0 @ rows.T)
    chosen = []
    for _ in range(n_runs):
        best, best_ds = None, np.inf
        for s in scored:
            # `information` may be full-space (a caller scoring by hand, and the
            # regression tests) or already reduced (from `score_candidates`).
            # Accept both rather than making the reduction an implicit contract
            # between two functions -- that coupling is what put the same
            # pseudo-inverse defect in both of them.
            info = np.asarray(s["information"])
            if info.shape[0] != len(free):
                info = info[np.ix_(free, free)]
            info = basis.T @ info @ basis
            ds = _logdet(rows @ _precision(f_run + info) @ rows.T)
            # Strict comparison against inf never admits a NaN, so a candidate
            # whose information is poisoned cannot be chosen -- but if EVERY
            # candidate is, say so instead of crashing on best[None].
            if np.isfinite(ds) and ds < best_ds:
                best_ds, best = ds, s
        if best is None:
            # Carry the diagnosis in the error: this fired three times from a
            # kernel whose state could not be reproduced outside it, and each
            # round trip cost a full notebook execution.
            info_finite = sum(bool(np.isfinite(np.asarray(s["information"])).all())
                              for s in scored)
            raise RuntimeError(
                "no candidate yields a finite posterior on the target block. "
                f"Diagnostics: f_run finite={bool(np.isfinite(f_run).all())}, "
                f"targets={[result.names[t] for t in full_targets]}, "
                f"target block v0 diag={np.diag(rows @ v0 @ rows.T).tolist()}, "
                f"candidates={len(scored)} of which finite information="
                f"{info_finite}, tau={tau!r}"
            )
        best_info = np.asarray(best["information"])
        if best_info.shape[0] != len(free):
            best_info = best_info[np.ix_(free, free)]
        f_run = f_run + basis.T @ best_info @ basis
        chosen.append({**best,
                       "cumulative_gain_per_target":
                           float(np.exp((ds0 - best_ds) / len(rows)))})
    final_sd = _scatter_diag(
        np.sqrt(np.clip(np.diag(basis @ _precision(f_run) @ basis.T), 0, np.inf)),
        free, len(cov))
    return chosen, final_sd


def box_information(lower, upper, free):
    """Prior information from each parameter's own admissible range.

    WHY A LOCAL DESIGN NEEDS ONE. Ds is a ratio of determinants, so it is only a
    number about information if the prior it divides by is PROPER. On a sloppy
    model most of the prior's directions are near-null, and the ratio then
    measures the distance from unbounded rather than anything the candidate did.
    Measured on a joint fit of real PRBS data (2026-09-04), with the prior taken
    from the fit's covariance alone: reported gains in the tens of millions per
    target, and predicted 95% intervals on an adsorption enthalpy that started
    and ended far outside the parameter's whole admissible range, so neither is
    an interval.
    The ranking was still usable and the magnitudes were not, which is a bad
    state for a table someone reads.

    WHY THE BOX IS THE RIGHT PRIOR AND NOT AN INVENTED ONE. The bounds are
    already in the specification and already published physical ceilings
    (`ACTIVATION_BOUNDS`, `DEFAULT_BOUNDS`); the fit is refused outside them. So
    a parameter is ALREADY asserted to lie in its box before any datum is seen,
    and a design that ignores that is claiming credit for information the
    project had at the start. This is the standard Bayesian information matrix
    of the MBDoE literature -- F_data + Sigma_prior^-1 (Chaloner & Verdinelli,
    Stat. Sci. 10(3) 1995, 10.1214/ss/1177009939; Franceschini & Macchietto,
    Chem. Eng. Sci. 63(19) 2008, 10.1016/j.ces.2007.11.034 sec. 3) -- with a
    maximum-entropy Gaussian matched to the bounds rather than a sigma anyone
    chose. It is also what keeps Eghtesadi & McAuley's leave-out honest: LO
    removes only what cannot be inverted, and the box bounds what remains.

    The consequence to expect, and it is the point rather than a disappointment:
    a target the data has not located inside its own box cannot show a large
    gain any more. That reads as the design failing and is the design reporting
    honestly.
    """
    width = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    variance = (width[free] / (2 * BOX_PRIOR_Z)) ** 2
    if not np.all(np.isfinite(variance) & (variance > 0)):
        raise ValueError(
            "a design target's admissible range is zero-width or non-finite, "
            "so no proper prior can be formed from it; give the specification "
            "real bounds")
    return np.diag(1.0 / variance)


def _logdet(matrix):
    """log-determinant of a covariance block that is PSD only up to roundoff.

    slogdet is the wrong tool here, and the failure was observed rather than
    imagined: pinv of an ACCUMULATED information matrix (greedy round two)
    returns a block with one eigenvalue at -1e-30, slogdet's sign goes
    negative, and a perfectly usable ranking becomes +inf for every candidate
    -- an environment-dependent failure, since whether roundoff lands at
    +1e-30 or -1e-30 depends on the BLAS. Symmetrise, take eigenvalues, and
    clip at a floor RELATIVE to the largest: directions below roundoff are
    scored at the floor, which cannot change a ranking that any real
    information would win.
    """
    sym = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(sym)
    top = float(eigenvalues[-1])
    if not np.isfinite(top) or top <= 0.0:
        return float("inf")
    floor = top * 1e-12
    return float(np.sum(np.log(np.clip(eigenvalues, floor, None))))




def _scaled_eigh(matrix):
    """Eigen-decomposition of a symmetric PSD matrix after scaling it to unit diagonal.

    Returns (live rows, scale d, eigenvalues, eigenvectors) of
    m[live, live] / (d d^T). A row that is exactly zero is a direction the matrix
    says NOTHING about and is left out. Scaling first is what keeps the small
    eigenvalues: unscaled, an eigensolver resolves eigenvalues only to about
    machine epsilon times the LARGEST, so one parameter with a huge variance
    turns every well-determined direction into roundoff -- the same failure as
    `pinv`'s relative cutoff."""
    m = np.asarray(matrix, dtype=float)
    m = 0.5 * (m + m.T)
    live = np.flatnonzero(np.any(m != 0.0, axis=1))
    sub = m[np.ix_(live, live)]
    d = np.sqrt(np.abs(np.diag(sub)))
    d[d == 0] = 1.0
    w, vecs = np.linalg.eigh(sub / np.outer(d, d))
    return live, d, w, vecs


#: An eigen-direction of a unit-diagonal (correlation-scaled) covariance below this
#: fraction of its largest eigenvalue is NULL: where the fit's guard wrote zero
#: variance (a pin, a refused column, a direction it did not determine). 64 machine
#: epsilons: below it an eigensolver resolves nothing, so a "variance" is roundoff.
NULL_RELATIVE = 64 * np.finfo(float).eps


def _keep(w):
    top = float(w.max()) if w.size else 0.0
    return w > NULL_RELATIVE * top if top > 0 else np.zeros(len(w), dtype=bool)


def _precision(matrix):
    """Pseudo-inverse of a symmetric PSD matrix: THE ONE INVERSE both scoring paths
    use, for a covariance (giving a precision) and for a precision (giving a
    covariance).

    Scaled to unit diagonal first (`_scaled_eigh`) and inverted along every
    non-null eigen-direction. Not `np.linalg.pinv`, whose cutoff (1e-15 x the
    largest singular value) discards the SMALLEST variances -- the best-determined
    directions, which carry the largest precision. With one unlocated parameter at
    variance 1e12 the cutoff reaches 1e-3 and every well-determined constant loses
    its information: a Ds gain that had converged as the target's prior sd grew
    FELL again at a still larger sd. A variance that is merely huge is a direction
    with near-zero precision, which this represents exactly; the box then bounds
    it. On a positive definite matrix (every prior here, since it carries the box)
    this is the inverse to rounding.
    """
    m = np.asarray(matrix, dtype=float)
    live, d, w, vecs = _scaled_eigh(m)
    keep = _keep(w)
    out = np.zeros_like(m)
    inner = (vecs[:, keep] / w[keep]) @ vecs[:, keep].T
    out[np.ix_(live, live)] = inner / np.outer(d, d)
    return out


def determined_basis(covariance):
    """(U, F): an orthonormal basis U of the subspace the covariance determines, and
    the precision F = (U^T C U)^-1 on it.

    The fit's guarded covariance is a pseudo-inverse over what the fit DETERMINED:
    along every other direction it writes zero variance, and that zero means
    "held", never "known exactly" -- the marginal variance of any combination that
    overlaps such a direction is conditional on it being held. So a design holds
    those directions too and works in coordinates z of the rest
    (theta_free = theta_hat + U z): the leave-out rule applied to directions rather
    than to whole parameters. Giving a null direction box-only precision instead
    (what an inverse that drops it and then adds the box does) turns "held" into
    "unknown" and reports a candidate's information on it as an enormous gain.
    With no null direction U is the identity and F the plain inverse."""
    c = np.asarray(covariance, dtype=float)
    if not np.isfinite(c).all():
        raise ValueError("a covariance with non-finite entries has no determined subspace; "
                         "leave those parameters out first")
    n = len(c)
    live, d, w, vecs = _scaled_eigh(c)
    keep = _keep(w)
    alive = set(live.tolist())
    null = [np.eye(n)[i] for i in range(n) if i not in alive]
    for k in np.flatnonzero(~keep):
        direction = np.zeros(n)
        direction[live] = vecs[:, k] / d          # C x = 0 for x = D^-1 (scaled null vector)
        null.append(direction / np.linalg.norm(direction))
    if not null:
        return np.eye(n), _precision(c)
    left, sv, _ = np.linalg.svd(np.array(null).T, full_matrices=True)
    rank = int(np.sum(sv > NULL_RELATIVE * float(sv.max())))
    basis = left[:, rank:]
    return basis, _precision(basis.T @ c @ basis)


def bayesian_prior(prior_covariance, lower, upper, free_indices):
    """(F_prior, V_prior, U): the design prior on the determined subspace z of the
    free set (`determined_basis`), theta_free = theta_hat + U z.

    F_prior = (U^T C U)^-1 + U^T B U: the fit's own curvature along every direction
    it determined, PLUS each parameter's box (B, `box_information`) projected onto
    them. THE ONE DEFINITION, shared by the per-temperature scorer, the joint
    scorer and any closed loop that re-derives a realized gain, because a predicted
    and a realized gain computed against different priors are different quantities
    that happen to share a name. A candidate's information enters as U^T F U and a
    target row r as r U.

    Why the box: Ds is a determinant RATIO, so it is a number about information
    only if the prior it divides by is proper. Measured on a per-temperature
    posterior from measured PRBS data: a Ds target entered with a prior sd wider
    than its whole box, so every candidate reported an enormous "gain" -- distance
    from unbounded, not information. With the box the gains fell by about two
    orders of magnitude.

    `prior_covariance` is the FREE block; `lower`/`upper` are full-length. On a
    full-rank covariance U is a rotation and this is the familiar F_data + B.
    """
    basis, f_data = determined_basis(prior_covariance)
    if basis.shape[1] == 0:
        raise ValueError("the fit's covariance determines no direction of the free set; "
                         "there is nothing a local design can improve")
    box = box_information(lower, upper, list(free_indices))
    f_prior = f_data + basis.T @ box @ basis
    # positive definite by construction (box term)
    return f_prior, _precision(f_prior), basis


def posterior_criteria(f_prior, v_prior, f_candidate, target_rows) -> dict:
    """Every criterion for one candidate, from its information on the free set.

    All four arguments are in the prior's coordinates (`bayesian_prior`): the
    candidate's information projected as U^T F U, and `target_rows` (k x r) the Ds
    targets as linear combinations of the free parameters projected as r U. Returns the posterior covariance
    and, in the registry's MINIMIZE convention, `log_det_v_post` (D),
    `ds_log_det_v_targets` (Ds) and `e_max_eig_v` (E), plus the gains a ranking
    reads: `ds_gain` (the determinant ratio over the targets), and per dimension
    `ds_gain_per_target`, `d_gain_per_parameter` and `e_gain` (largest prior over
    largest posterior eigenvalue). Per-dimension gains compare across posteriors
    whose free sets differ in size, which absolute log-determinants do not.
    """
    v_post = _precision(np.asarray(f_prior) + np.asarray(f_candidate))
    rows = np.atleast_2d(np.asarray(target_rows, dtype=float))
    ds_prior = _logdet(rows @ v_prior @ rows.T)
    ds_post = _logdet(rows @ v_post @ rows.T)
    d_prior, d_post = _logdet(v_prior), _logdet(v_post)
    e_prior = float(np.max(np.linalg.eigvalsh(0.5 * (v_prior + v_prior.T))))
    e_post = float(np.max(np.linalg.eigvalsh(0.5 * (v_post + v_post.T))))
    return {
        "v_post": v_post,
        "log_det_v_post": d_post,
        "ds_log_det_v_targets": ds_post,
        "e_max_eig_v": e_post,
        "ds_gain": float(np.exp(ds_prior - ds_post)),
        "ds_gain_per_target": float(np.exp((ds_prior - ds_post) / len(rows))),
        "d_gain_per_parameter": float(np.exp((d_prior - d_post) / len(v_post))),
        "e_gain": float(e_prior / e_post) if e_post > 0 else float("inf"),
    }
