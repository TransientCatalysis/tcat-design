"""The hub's declaration of tcat-design says what this CLI does: its defaults, its
parameters, its inputs. A declaration that drifts is one an agent plans against
and the tool then refuses or silently ignores."""

from __future__ import annotations

from tcat_design import cli
from tcat_tool.declare import tool


def _declared():
    return {p["name"]: p for p in tool("tcat-design")["parameters"]}


def test_the_declared_defaults_are_the_clis():
    args = cli.DESIGN.build_parser().parse_args(["--in", "fit-x-2026-01-01-abcdef"])
    declared = _declared()
    assert declared["criterion"]["default"] == args.criterion
    assert declared["protocol"]["default"] == args.protocol
    assert declared["n_candidates"]["default"] == args.n_candidates == cli.DEFAULT_N_CANDIDATES
    assert declared["seed"]["default"] == args.seed


def test_every_parameter_the_cli_reads_is_declared_and_nothing_else():
    assert set(_declared()) == set(cli.KNOWN_PARAMETERS)
    assert "dt" not in _declared(), "the integration step is the fit's, not a parameter"


def test_the_declared_inputs_are_the_clis():
    inputs = tool("tcat-design")["inputs"]
    assert (inputs["min"], inputs["max"]) == (cli.DESIGN.min_inputs, cli.DESIGN.max_inputs)
    assert [r["role"] for r in inputs["roles"]] == ["fit", "competitor"]
