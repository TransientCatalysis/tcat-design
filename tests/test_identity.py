"""The tool declares every library it imports; the declaration is the identity."""

from tcat_tool.sdk.identity import import_closure

from tcat_design.cli import DESIGN


def test_the_tool_declares_every_tcat_library_it_imports():
    measured = import_closure("tcat_design") - {"tcat_design"}
    assert measured <= set(DESIGN.libraries), (
        f"imported but not declared: {sorted(measured - set(DESIGN.libraries))} -- an undeclared "
        "library is a behaviour change that never reaches the artifact id")


def test_nothing_is_declared_that_is_not_imported():
    measured = import_closure("tcat_design") - {"tcat_design"}
    assert set(DESIGN.libraries) <= measured, sorted(set(DESIGN.libraries) - measured)


def test_the_spoke_is_this_repository():
    assert DESIGN.spoke == "tcat-design"
