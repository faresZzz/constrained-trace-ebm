"""Property id()/str() formatting -- the human-readable ids `Verdict.violated` uses."""

from __future__ import annotations

from constrained_trace_ebm.properties import Never, NextImplies, Reach, RespondWithin


def test_never_id_sorts_props_and_joins_with_plus() -> None:
    prop = Never(frozenset({"grant1", "grant0"}))
    assert prop.id() == "never:grant0+grant1"
    assert str(prop) == "never:grant0+grant1"


def test_never_id_single_prop() -> None:
    assert Never(frozenset({"error"})).id() == "never:error"


def test_next_implies_id() -> None:
    prop = NextImplies("req0", "busy")
    assert prop.id() == "next:req0->busy"
    assert str(prop) == prop.id()


def test_respond_within_id() -> None:
    prop = RespondWithin("req0", "grant0", 4)
    assert prop.id() == "respond:req0->grant0@k=4"
    assert str(prop) == prop.id()


def test_reach_id_sorts_props_and_includes_deadline() -> None:
    prop = Reach(frozenset({"grant1", "grant0"}), 4)
    assert prop.id() == "reach:grant0+grant1@k=4"
    assert str(prop) == prop.id()
