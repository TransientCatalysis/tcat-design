"""The rig table as an INPUT: read from a file, validated by field, hashed by content.

The table is the campaign's, not the tool's. What the tool promises about it is the
contract's rule for anything that affects an output: it is hashed, and what is hashed
is READ. So one table at two paths is one artifact id, a changed entry is another, a
field the tool would not read is refused rather than hashed, and a name that used to
select a built-in table says where the table went.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from tcat_design import cli, rig
from tcat_tool.sdk.contract import ToolError

FIT = "fit-example-2026-01-01-abcdef"   # a well-formed id; --dry-run fetches nothing


def _dry_run(capsys, tmp_path, *argv):
    """(exit code, the id on stdout, stderr) of `tcat-design --dry-run --in FIT ...`."""
    code = cli.DESIGN.main(["--dry-run", "--store", str(tmp_path / "store"), "--in", FIT, *argv])
    out = capsys.readouterr()
    return code, out.out.strip(), out.err


# ------------------------------------------------------------------ loading


def test_the_built_in_table_is_generic_and_says_every_number_is_invented():
    table = rig.load_table("generic-example")
    assert table["name"] == "generic-example"
    assert "INVENTED" in table["_provenance"]
    assert sorted(rig.BUILTIN_TABLES) == ["generic-example"], "rig-specific tables are files"
    for key, entry in table.items():
        if key in ("name", "_provenance", "base_conditions"):
            continue
        assert entry["derivation"].startswith("invented"), key


def test_a_table_read_from_a_file_is_the_table_that_was_written(generic_document, write_table):
    path = write_table(generic_document)
    assert rig.load_table(str(path)) == rig.load_table("generic-example")
    assert rig.load_table(generic_document) == rig.load_table("generic-example")


def test_loading_is_idempotent(box_document):
    once = rig.load_table(box_document)
    assert rig.load_table(once) == once


def test_number_formatting_and_key_order_do_not_change_the_table(box_document, write_table):
    """`1` and `1.0` hash differently, so the table is normalised before it is hashed."""
    plain = rig.load_table(str(write_table(box_document)))
    respelt = copy.deepcopy(box_document)
    respelt["bit_period_s"]["low"] = 1            # 1.0 in the original
    respelt["duration_s_max"]["value"] = 200      # 200.0
    respelt["register_length"]["low"] = 4.0       # 4
    respelt = dict(reversed(list(respelt.items())))
    other = rig.load_table(str(write_table(respelt, directory="b", indent=4)))
    assert other == plain
    assert json.dumps(other) == json.dumps(plain), "the report prints the table: same bytes"
    assert isinstance(other["register_length"]["low"], int)
    assert isinstance(other["bit_period_s"]["low"], float)


# ------------------------------------------------------------------ the artifact id


def test_identical_content_at_two_paths_mints_one_artifact_id(capsys, tmp_path, box_document, write_table):
    first = write_table(box_document, name="rig.json", directory="here")
    second = write_table(box_document, name="another-name.json", directory="there/deeper", indent=2)
    code_a, id_a, _ = _dry_run(capsys, tmp_path, "--bounds", str(first))
    code_b, id_b, _ = _dry_run(capsys, tmp_path, "--bounds", str(second))
    assert code_a == code_b == 0
    assert id_a == id_b


def test_the_path_never_reaches_the_hashed_parameters(tmp_path, box_document, write_table):
    path = write_table(box_document)
    args = cli.DESIGN.build_parser().parse_args(["--in", FIT, "--bounds", str(path)])
    _aid, _inputs, parameters = cli.DESIGN.plan(args)
    assert parameters["bounds"] == rig.load_table(box_document)
    assert str(tmp_path) not in json.dumps(parameters) and path.name not in json.dumps(parameters)


def test_the_built_in_name_and_a_file_holding_its_content_mint_one_artifact_id(
        capsys, tmp_path, generic_document, write_table):
    _, by_name, _ = _dry_run(capsys, tmp_path, "--bounds", "generic-example")
    _, by_file, _ = _dry_run(capsys, tmp_path, "--bounds", str(write_table(generic_document)))
    assert by_name == by_file


def test_a_table_passed_inline_mints_the_id_of_the_file_it_was_read_from(
        capsys, tmp_path, box_document, write_table):
    """Provenance records the table, and a replay passes it back as `--param bounds=<json>`."""
    _, by_file, _ = _dry_run(capsys, tmp_path, "--bounds", str(write_table(box_document)))
    recorded = rig.load_table(box_document)
    _, inline, _ = _dry_run(capsys, tmp_path, "--param", f"bounds={json.dumps(recorded)}")
    _, by_param_path, _ = _dry_run(capsys, tmp_path, "--param", f"bounds={write_table(box_document, directory='c')}")
    assert inline == by_file == by_param_path


@pytest.mark.parametrize("edit", [
    lambda t: t["temperature_K"].update(high=481.0),
    lambda t: t["base_conditions"]["feed_mol_frac"].update(O2=0.11),
    lambda t: t["high_mol_frac"].update(grid=[0.01, 0.03]),
    lambda t: t.update(name="test-box-2"),
    # Prose too: the whole table is written into the report, and an id promises its bytes.
    lambda t: t["temperature_K"].update(derivation="invented, and reworded"),
    lambda t: t.update(_provenance="INVENTED, by somebody else."),
])
def test_changed_content_changes_the_artifact_id(capsys, tmp_path, box_document, write_table, edit):
    _, before, _ = _dry_run(capsys, tmp_path, "--bounds", str(write_table(box_document)))
    edit(box_document)
    code, after, _ = _dry_run(capsys, tmp_path, "--bounds", str(write_table(box_document, directory="b")))
    assert code == 0 and after != before


def test_a_call_without_a_rig_table_can_be_planned_and_the_run_is_refused(capsys, tmp_path):
    """`--dry-run` plans without a table (a pipeline can be staged); the run refuses,
    because no rig is a defensible default for somebody else's."""
    code, planned, _ = _dry_run(capsys, tmp_path)
    assert code == 0 and planned.startswith("design-")
    _, with_table, _ = _dry_run(capsys, tmp_path, "--bounds", "generic-example")
    assert planned != with_table, "an absent table is not silently the generic one"
    with pytest.raises(ToolError, match="no rig table") as refusal:
        cli._table(SimpleNamespace(parameters={}))
    assert "--bounds" in str(refusal.value) and "generic-example" in str(refusal.value)


def test_the_run_reads_the_table_the_plan_hashed(box_document, write_table):
    args = cli.DESIGN.build_parser().parse_args(["--in", FIT, "--bounds", str(write_table(box_document))])
    _aid, _inputs, parameters = cli.DESIGN.plan(args)
    name, table = cli._table(SimpleNamespace(parameters=parameters))
    assert name == "test-box" and table == parameters["bounds"]


# ------------------------------------------------------------------ refusals


def _edit(document, dotted, value):
    *parents, leaf = dotted.split(".")
    node = document
    for key in parents:
        node = node[key]
    if value is _MISSING:
        del node[leaf]
    else:
        node[leaf] = value


_MISSING = object()

MALFORMED_BOX = [
    ("name", _MISSING, "`name` is missing"),
    ("name", "", "`name` must be a non-empty string"),
    ("_provenance", _MISSING, "`_provenance` is missing"),
    ("temperature_K", _MISSING, "`temperature_K` is missing"),
    ("temperature_K", [420, 480], "`temperature_K` must be an object"),
    ("temperature_K.high", _MISSING, "`temperature_K.high` is missing"),
    ("temperature_K.high", "480", "`temperature_K.high` must be a finite number"),
    ("temperature_K.high", True, "`temperature_K.high` must be a finite number"),
    ("temperature_K.high", 400.0, "`temperature_K.high` must be at least 420.0"),
    ("bit_period_s.low", 0.0, "`bit_period_s.low` must be greater than 0.0"),
    ("bit_period_s", {"low": 2.5, "high": 3.5}, "`bit_period_s` [2.5, 3.5] holds none of the periods"),
    ("register_length.low", 4.5, "`register_length.low` must be a whole number"),
    ("register_length.high", 11, "`register_length.high` must be at most 10"),
    ("duration_s_max.value", 10.0, "`duration_s_max.value` is 10.0 s, shorter than the shortest sequence"),
    ("base_conditions.pressure_kPa", _MISSING, "`base_conditions.pressure_kPa` is missing"),
    ("base_conditions.total_flow_sccm", _MISSING, "`base_conditions.total_flow_sccm` is missing"),
    ("base_conditions.feed_mol_frac", _MISSING, "`base_conditions.feed_mol_frac` is missing"),
    ("base_conditions.feed_mol_frac", {"O2": 1.5}, "`base_conditions.feed_mol_frac.O2` must be at most 1.0"),
    ("base_conditions.feed_mol_frac", {"He": 0.9}, "`base_conditions.feed_mol_frac.He` is the carrier"),
    ("high_mol_frac", _MISSING, "`high_mol_frac` is missing"),
    ("high_mol_frac.grid", [0.02, 0.04], "`high_mol_frac.grid[1]` is 0.04, outside the table's own range"),
    ("high_mol_frac.grid", [], "`high_mol_frac.grid` must be a non-empty list"),
    ("low_mol_frac.high", 0.02, "`low_mol_frac.high` is 0.02, not below `high_mol_frac.low`"),
    ("schedule", {"heat_min_per_10K": 10.0}, "`schedule.cool_min_per_10K` is missing"),
    ("noise_model", "counting", "`noise_model` must be an object"),
]


@pytest.mark.parametrize("field, value, message", MALFORMED_BOX,
                         ids=[f"{f}={'missing' if v is _MISSING else v!r}" for f, v, _ in MALFORMED_BOX])
def test_a_malformed_box_table_is_refused_naming_the_field(box_document, field, value, message):
    _edit(box_document, field, value)
    with pytest.raises(rig.TableError) as refusal:
        rig.load_table(box_document)
    assert message in str(refusal.value), str(refusal.value)


MALFORMED_STREAMS = [
    ("streams.pulsed", _MISSING, "`streams.pulsed` is missing"),
    ("streams.pulsed.composition", {"CO": 0.2, "He": 0.7}, "`streams.pulsed.composition` must sum to 1"),
    ("streams.pulsed.composition", {"He": 1.0}, "`streams.pulsed.composition` holds nothing but the carrier"),
    ("streams.continuous.nominal_sccm", 150.0, "`streams.continuous.nominal_sccm` must be at most 100.0"),
    ("streams.grid_sccm.pulsed", [10.0, 45.0], "`streams.grid_sccm.pulsed[1]` is 45.0, outside the table's own range"),
    ("response_constraints.conversion_max", 0.0, "`response_constraints.conversion_max` must be greater than 0.0"),
    ("response_constraints.plateau_fraction", 1.2, "`response_constraints.plateau_fraction` must be at most 1.0"),
    ("temperature_grid_points", _MISSING, "`temperature_grid_points` is missing"),
    ("temperature_grid_points.value", 0, "`temperature_grid_points.value` must be at least 1"),
    ("schedule.ramp_exponent", -0.5, "`schedule.ramp_exponent` must be at least 0.0"),
]


@pytest.mark.parametrize("field, value, message", MALFORMED_STREAMS,
                         ids=[f"{f}={'missing' if v is _MISSING else v!r}" for f, v, _ in MALFORMED_STREAMS])
def test_a_malformed_streams_table_is_refused_naming_the_field(generic_document, field, value, message):
    _edit(generic_document, field, value)
    with pytest.raises(rig.TableError) as refusal:
        rig.load_table(generic_document)
    assert message in str(refusal.value), str(refusal.value)


def test_a_field_the_tool_does_not_read_is_refused_rather_than_hashed_and_ignored(box_document, generic_document):
    box_document["valve_dead_time_s"] = {"value": 0.2}
    with pytest.raises(rig.TableError, match="`valve_dead_time_s` is not a field this tool reads"):
        rig.load_table(box_document)
    generic_document["streams"]["pulsed"]["cylinder_pressure_bar"] = 150
    with pytest.raises(rig.TableError, match="`streams.pulsed.cylinder_pressure_bar` is not a field"):
        rig.load_table(generic_document)


def test_a_block_of_the_other_shape_is_refused_by_name(box_document, generic_document):
    box_document["response_constraints"] = copy.deepcopy(rig.GENERIC_EXAMPLE["response_constraints"])
    with pytest.raises(rig.TableError, match="`response_constraints` is not a field this tool reads"):
        rig.load_table(box_document)
    generic_document["high_mol_frac"] = {"low": 0.01, "high": 0.03}
    with pytest.raises(rig.TableError, match="`high_mol_frac` is not a field this tool reads"):
        rig.load_table(generic_document)


def test_a_file_that_is_not_json_or_not_an_object_is_refused_by_name(tmp_path):
    bad = tmp_path / "broken.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(rig.TableError, match="broken.json is not valid JSON"):
        rig.load_table(str(bad))
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(rig.TableError, match="a rig table is a JSON object, got list"):
        rig.load_table(str(bad))


def test_a_malformed_table_stops_the_plan_with_the_field_named(capsys, tmp_path, box_document, write_table):
    del box_document["temperature_K"]["low"]
    code, planned, err = _dry_run(capsys, tmp_path, "--bounds", str(write_table(box_document)))
    assert code == 2 and planned == ""
    assert "`temperature_K.low` is missing" in err and "rig-table.json" in err


@pytest.mark.parametrize("removed", ["prototype-2026-08-25", "rioux-2026-10-08"])
def test_a_table_name_that_is_no_longer_built_in_is_refused_with_how_to_pass_a_file(
        capsys, tmp_path, monkeypatch, removed):
    """Both names selected built-in tables through contract 0.2.0 of this tool. The tables
    hold one laboratory's numbers and now travel with the campaign that owns them."""
    monkeypatch.chdir(tmp_path)   # so the name is not, by accident, a file here
    with pytest.raises(rig.TableError) as refusal:
        rig.load_table(removed)
    message = str(refusal.value)
    assert removed in message
    assert "no longer built into this tool" in message
    assert "--bounds path/to/rig-table.json" in message
    assert "generic-example" in message, "the refusal names what IS built in"
    for flag in ("--bounds", "--param"):
        argv = ["--bounds", removed] if flag == "--bounds" else ["--param", f"bounds={removed}"]
        code, planned, err = _dry_run(capsys, tmp_path, *argv)
        assert code == 2 and planned == ""
        assert "no longer built into this tool" in err and "--bounds path/to/rig-table.json" in err


def test_the_help_names_no_laboratory_and_says_the_content_is_hashed(capsys):
    with pytest.raises(SystemExit):
        cli.DESIGN.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "generic-example" in text and "CONTENT is hashed" in text
    for gone in ("prototype-2026-08-25", "rioux-2026-10-08"):
        assert gone not in text
