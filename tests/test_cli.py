"""Smoke test for the `ctebm data` console-script subcommand."""

from __future__ import annotations

from constrained_trace_ebm.cli import main


def test_data_command_prints_a_balanced_summary(capsys) -> None:
    main(["data", "--seed", "0", "--n-per-tier", "9", "--length", "16"])
    out = capsys.readouterr().out
    assert "ctebm dataset summary (seed=0)" in out
    assert "t1=9, t2=9, t3=9" in out
    # 9n total records: 3n easy positives + 2n twins (positive) per paired tier
    # (T1, T2, T3 are all now paired, PLAN.md "Data and ground truth") vs 3n
    # negatives (n per tier). Twins count as positives -- the summary must not
    # report only the freely-sampled ones.
    assert "positive:             54  (easy=27, twins=27)" in out
    assert "positive fraction:    66.67%" in out


def test_data_command_prints_regime_breakdown_and_leak_check(capsys) -> None:
    main(["data", "--seed", "0", "--n-per-tier", "9", "--length", "16"])
    out = capsys.readouterr().out
    assert "regime breakdown" in out
    assert "easy" in out and "matched" in out and "unmatched" in out
    assert "leak check" in out
    assert "T2 near-miss rate" in out
    assert "T3 trigger count / longest run" in out


def test_data_command_prints_the_tier_by_family_cross_table_with_no_empty_cell(capsys) -> None:
    """The confound check made visible: every tier x family cell must be printed
    and non-zero -- no tier should be confounded with a single family."""
    main(["data", "--seed", "0", "--n-per-tier", "9", "--length", "16"])
    out = capsys.readouterr().out
    assert "tier x family cross-table" in out
    # Parse only the cross-table block, so the summary's own "positive:" line
    # cannot be mistaken for the "pos" row.
    lines = out.splitlines()
    start = next(i for i, line in enumerate(lines) if "tier x family cross-table" in line)
    block = {
        line.split()[0]: [int(x) for x in line.split()[1:]]
        for line in lines[start + 2 : start + 6]
    }
    for tier in ("pos", "t1", "t2", "t3"):
        assert all(c > 0 for c in block[tier]), (tier, block[tier])


def test_eval_claims_only_reads_the_csvs_and_prints_both_verdicts(tmp_path, capsys) -> None:
    """`ctebm eval --claims-only` must reach a verdict from the registries alone.

    PLAN.md's Rock 3 proof is `ctebm train --seeds 0-2 && ctebm eval`; if that
    command ended at "two files were written" the proof would pass while nothing
    had been decided. The flag also *is* the reproducibility demonstration: it
    touches no checkpoint and no corpus, so a run that succeeds here proves the
    CSVs carry enough to recompute the headline numbers.

    Built on synthetic registries rather than `results/`, so the test states a
    property of the command instead of depending on artefacts a clean checkout
    does not have.
    """
    from tests.test_claims import (
        _constant_c1_rows,
        _make_intervention_rows,
        _write_detection_csv,
        _write_intervention_csv,
    )

    # All three tiers, because the registry now has to satisfy C3 as well, and
    # C3 is a T3-only estimand: a fixture carrying t1 alone would be a registry
    # with a declared cell missing, which §7 makes a non-zero exit rather than
    # something to work around. `c3_verdict` refusing it is the guard working.
    _write_detection_csv(
        tmp_path / "detection.csv",
        _constant_c1_rows(global_value=0.9, event_value=0.5, local_value=0.6, tiers=("t1", "t2", "t3")),
    )
    _write_intervention_csv(
        tmp_path / "intervention.csv", _make_intervention_rows(n_roots=30, flip_fn=lambda i, s: True)
    )

    main(["eval", "--claims-only", "--results-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "C1      success=True" in out
    assert "C1-int  success=True" in out
    assert "C1 held:" in out and "C1-int held:" in out
    # C3 too: a command that reached only two of the three verdicts would let
    # the proof pass while C3 went undecided -- the same failure mode this
    # test was written for in the first place. global 0.9 - local 0.6 = 0.30,
    # constant across roots, so the paired bootstrap has no spread and clears
    # the 0.10 floor; the point is that a verdict is reached, not its sign.
    assert "C3      success=True" in out
    assert (tmp_path / "claims_rock3.json").exists()
