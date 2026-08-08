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
