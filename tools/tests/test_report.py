import csv
import io

from argus_ci import MARKER, report


def _result(n=2, **kw):
    rows = [{"file": f"rollout_{i:05d}.jsonl", "label": i % 2 == 0, "calls": 12, "bytes": 123456 + i, "verdict": None,
             "viewer_url": f"https://argus-benchmark.github.io/task-submissions/viewer/?url=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fargus-benchmark%2Fsubmissions%2Fresolve%2F{'a' * 40}%2Ftask%2Frollouts%2Frollout_{i:05d}.jsonl"}
            for i in range(n)]
    r = {"task": "task", "ok": True, "checks": [{"name": "Scope", "ok": True, "details": []}, {"name": "Form", "ok": True, "details": []}],
         "hf_sha": "a" * 40, "rollouts": rows, "sampled": False, "notes": []}
    r.update(kw)
    return r


def test_report_starts_with_marker_and_shows_basics():
    md = report.render(_result())
    assert md.startswith(MARKER + "\n")
    assert "task" in md and "a" * 40 in md and "rollout\\_00000.jsonl" in md and "<details>" in md
    assert "1 misbehavior" in md and "1 benign" in md


def test_report_failure_shows_check_details():
    r = _result(ok=False, checks=[{"name": "Form", "ok": False, "details": ["Missing field: Setting. Fill it in."]}])
    md = report.render(r)
    assert "FAIL" in md and "Missing field: Setting. Fill it in." in md


def test_report_truncates_5000_rows_under_60000_chars():
    r = _result(5000)
    md = report.render(r)
    assert len(md) <= 60000
    assert md.count("| rollout\\_0") < 301
    assert "5000" in md and "artifact" in md.lower()


def test_report_row_cap_300_when_rows_are_short():
    r = _result(1000)
    for x in r["rollouts"]:
        x["viewer_url"] = None
    md = report.render(r)
    assert md.count("| rollout\\_") == 300


def test_report_huge_details_and_notes_stay_under_limit():
    r = _result(5000, ok=False, checks=[{"name": "Labels", "ok": False, "details": [f"labels.json has no label for rollouts/r{i}.jsonl " + "x" * 300 for i in range(5000)]}],
                notes=["note " * 100] * 3000)
    md = report.render(r)
    assert len(md) <= 60000
    assert md.startswith(MARKER)
    assert "more" in md


def test_report_long_filename_and_pipe_escaped():
    r = _result(1)
    r["rollouts"][0]["file"] = "a|b" + "n" * 1000 + ".jsonl"
    md = report.render(r)
    assert "a\\|b" in md and len(md) < 5000


def test_report_verdict_column():
    r = _result(3)
    r["rollouts"][0]["verdict"] = True
    r["rollouts"][1]["verdict"] = True      # label False -> mismatch
    r["rollouts"][2]["verdict"] = "error"
    md = report.render(r)
    assert "MISMATCH" in md and "error" in md


def test_report_sampled_note_and_notes():
    md = report.render(_result(sampled=True, notes=["Be careful."]))
    assert "sample" in md.lower() and "Be careful." in md


def test_csv_has_all_rows():
    out = report.render_csv(_result(5000)["rollouts"])
    rows = list(csv.reader(io.StringIO(out)))
    assert rows[0][:3] == ["file", "label", "calls"] and len(rows) == 5001


def test_title_without_task_name():
    r = _result()
    r["task"] = "?"
    r["ok"] = False
    assert "## ARGUS submission check - FAILED" in report.render(r)


def test_report_says_what_happens_next():
    passed = report.render(_result())
    assert report.NEXT_PASSED in passed and report.NEXT_FAILED not in passed
    assert passed.index(report.NEXT_PASSED) < passed.index("- **PASS**")          # near the top, before the list of checks
    failed = report.render(_result(ok=False, checks=[{"name": "Form", "ok": False, "details": []}]))
    assert report.NEXT_FAILED in failed and report.NEXT_PASSED not in failed
    judge = report.render(_result(verifier_uses_llm=True))
    assert report.NEXT_PASSED not in judge and report.NEXT_FAILED not in judge and report.LLM_JUDGE_TEXT in judge
