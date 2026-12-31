import csv
import json
from pathlib import Path

import pytest

from saadi.reporting.output_sources import sha256_file
from saadi.reporting.paper_consistency import audit_paper, compare_cell
from saadi.reporting.release_tables import build_release_tables

ROOT = Path(__file__).resolve().parents[1]


def test_paper_rounding_uses_full_precision_and_detects_different_values():
    cell = {"result_file": "table.csv", "row_selector": '{"Dataset":"NovelHopQA"}',
            "column": "HR@5 (%)", "paper_value": "13.5", "decimals": "1", "scale": "1"}
    rows = [{"Dataset": "NovelHopQA", "HR@5 (%)": "13.54625550660793"}]
    assert compare_cell(cell, rows) == ("match", "13.5")
    rows[0]["HR@5 (%)"] = "12.7"
    assert compare_cell(cell, rows) == ("mismatch", "12.7")


def test_paper_check_distinguishes_missing_rows_columns_and_ambiguity():
    cell = {"result_file": "table.csv", "row_selector": '{"Dataset":"LooGLE"}',
            "column": "HR@15 (%)", "paper_value": "98.3", "decimals": "1", "scale": "1"}
    assert compare_cell(cell, []) == ("missing_row", "")
    row = {"Dataset": "LooGLE"}
    assert compare_cell(cell, [row]) == ("missing_column", "")
    with pytest.raises(ValueError, match="Ambiguous"):
        compare_cell(cell, [row, row])


def test_fresh_main_and_depth_tables_match_the_independent_paper_cells(tmp_path):
    tables = tmp_path / "tables"
    build_release_tables(ROOT / "outputs/saadi/reference", tables, outputs_root=ROOT / "outputs", input_mode="reference")
    report = audit_paper(tables, ROOT / "results/paper_consistency", tmp_path / "audit")
    for table in ("2", "6A", "6B", "7", "8", "9", "10", "11", "12", "16", "17", "21", "22", "23", "24", "26", "27a"):
        assert set(report["by_table"][table]) == {"match"}, table
    # Reproduce the paper table with just the documented LooGLE exception.
    assert report["all_differences_listed"]
    assert report["by_table"]["1"] == {"match": 183, "listed_correction": 1}
    folder = ROOT / "outputs/other_methods/vanilla"
    with (folder / "retrieval.csv").open(newline="") as stream:
        baseline = [r for r in csv.DictReader(stream) if r["study"] == "main"]
    assert len(baseline) == 40
    rerun, = [r for r in baseline if r["source_id"] != "main_fixed_depth"]
    assert (rerun["dataset"], rerun["retriever"], rerun["cutoff"]) == ("loogle", "contriever", "10")
    with (folder / "loogle_contriever_hr10.csv").open(newline="") as stream:
        record, = csv.DictReader(stream)
    assert (record["hits"], record["queries"]) == ("1576", "1832")
    assert round(100 * int(record["hits"]) / int(record["queries"]), 1) == float(rerun["hr_percent"])
    assert report["by_table"]["15"].get("listed_rounding") == 1 and "mismatch" not in report["by_table"]["15"]
    assert report["by_table"]["25"].get("listed_rounding") == 2 and "mismatch" not in report["by_table"]["25"]
    assert report["by_table"]["23"]["match"] == 80
    assert report["by_table"]["26"]["match"] == 60
    assert report["by_table"]["6A"]["match"] == 16
    assert report["by_table"]["6B"]["match"] == 8
    # Standard expansion conditions must use the same query population and HR
    # as the main study, rather than an earlier subset with a similar score.
    metrics = json.loads((ROOT / "outputs/saadi/reference/expected_metrics.json").read_text())
    for dataset, condition in (("musique", "32K_expansion"), ("qasper", "64K_expansion")):
        for k in (5, 10):
            main = next(r for r in metrics if r["study"] == "main" and r["dataset"] == dataset
                        and r["retriever"] == "bm25" and r["cutoff"] == k)
            expansion = next(r for r in metrics if r["study"] == "context_expansion" and r["dataset"] == dataset
                             and r["condition"] == condition and r["cutoff"] == k)
            assert {key: main[key] for key in ("queries", "eligible", "hits", "hr")} == {
                key: expansion[key] for key in ("queries", "eligible", "hits", "hr")}


def _toy_specification(tmp_path, generated, listed_generated):
    tables, spec = tmp_path / "tables", tmp_path / "spec"
    tables.mkdir(parents=True)
    spec.mkdir(parents=True)
    (tables / "t.csv").write_text(f"Dataset,HR@5 (%)\nLooGLE,{generated}\nMuSiQue,50.0\n")
    (spec / "expected_cells.csv").write_text(
        "table,page,result_file,row_selector,column,paper_value,decimals,scale\n"
        '1,1,t.csv,"{""Dataset"": ""LooGLE""}",HR@5 (%),72.4,1,1\n'
        '1,1,t.csv,"{""Dataset"": ""MuSiQue""}",HR@5 (%),50.0,1,1\n')
    (spec / "known_differences.csv").write_text(
        "table,result_file,row_selector,column,paper_value,generated_value,kind,source,note\n"
        f'1,t.csv,"{{""Dataset"": ""LooGLE""}}",HR@5 (%),72.4,{listed_generated},correction,somewhere,why\n')
    (spec / "paper.json").write_text(json.dumps({
        "paper_sha256": "x", "scope": "toy", "limitations": [], "counts_by_table": {"1": 2},
        "expected_cells_sha256": sha256_file(spec / "expected_cells.csv")}))
    return tables, spec


def test_listed_difference_passes_only_with_its_listed_value(tmp_path):
    tables, spec = _toy_specification(tmp_path / "a", "75.2", "75.2")
    report = audit_paper(tables, spec, tmp_path / "a" / "out")
    assert report["counts"] == {"listed_correction": 1, "match": 1}
    assert report["all_differences_listed"] and not report["all_checked_cells_match"]
    # A different generated value is an unlisted difference, and the stale entry is reported.
    tables, spec = _toy_specification(tmp_path / "b", "75.9", "75.2")
    report = audit_paper(tables, spec, tmp_path / "b" / "out")
    assert report["counts"] == {"mismatch": 1, "match": 1}
    assert not report["all_differences_listed"] and len(report["unused_listed_differences"]) == 1
