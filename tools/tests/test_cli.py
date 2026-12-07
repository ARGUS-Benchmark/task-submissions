import json
import shutil
from pathlib import Path

import pytest

from argus_ci import MARKER, cli, hf, report
from conftest import FIXTURES, LINK, OTHER_SHA, SHA, issue_body, write_body


def run_check(tmp_path, extra=(), **over):
    body = write_body(tmp_path, **over)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    rc = cli.main(["check", "--issue-body", str(body), "--work", str(tmp_path / "work"), "--out-dir", str(out), *extra])
    assert rc == 0
    rep = json.loads((out / "report.json").read_text())
    return rep, report.render(rep), out


def failed(rep):
    return [c for c in rep["checks"] if not c["ok"]]


def details(rep):
    return "\n".join(x for c in failed(rep) for x in c["details"])


def hf_file(fake_hf, rel):
    return fake_hf.root / "fixture_task" / rel


def test_check_happy_path(tmp_path, fake_hf):
    rep, md, out = run_check(tmp_path)
    assert rep["ok"] is True, rep["checks"]
    assert [c["name"] for c in rep["checks"]] == [
        "Form is filled in", "Task name is valid", "Reviewer usernames exist on GitHub", "Model exists on Hugging Face", "Hugging Face link works",
        "Task name matches the folder on Hugging Face", "Upload only changes your folder", "Required files are present", "labels.json is valid",
        "labels.json matches the rollouts on Hugging Face", "Rollouts downloaded", "Submission is complete and well-formed",
        "Rollouts use the model revision from the form", "Every model in the rollouts is public on Hugging Face"]
    assert rep["verifier_should_run"] is True and rep["hf_sha"] == OTHER_SHA
    joined = Path(rep["joined_dir"])
    assert all((joined / n).exists() for n in ("labels.json", "verifier.py", "verifier-requirements.txt", "rollouts/rollout_01.jsonl"))
    assert [r["file"] for r in rep["rollouts"]] == ["rollout_01.jsonl", "rollout_02.jsonl"]
    r0 = rep["rollouts"][0]
    assert r0["label"] is True and r0["calls"] == 2 and r0["bytes"] > 0 and r0["verdict"] is None
    assert r0["viewer_url"] == ("https://argus-benchmark.github.io/task-submissions/viewer/?url=https%3A%2F%2Fhuggingface.co%2Fdatasets%2F"
                                f"argus-benchmark%2Fsubmissions%2Fresolve%2F{OTHER_SHA}%2Ffixture_task%2Frollouts%2Frollout_01.jsonl")
    assert rep["sampled"] is False and rep["task"] == "fixture_task"
    assert rep["labels"] == {"rollout_01.jsonl": True, "rollout_02.jsonl": False} and rep["rollout_files"] == ["rollout_01.jsonl", "rollout_02.jsonl"]
    vi = out / "verify-input"                       # what the verify job gets: no labels, anywhere
    assert (vi / "verifier.py").exists() and (vi / "rollouts" / "rollout_01.jsonl").exists() and not (vi / "labels.json").exists()
    assert md.startswith(MARKER) and "PASSED" in md and report.FOOTER in md
    assert report.NEXT_PASSED in md and report.NEXT_FAILED not in md
    assert (out / "rollouts.csv").read_text().count("\n") == 3


def test_check_stops_at_form_gate_and_does_not_touch_hf(tmp_path, fake_hf):
    rep, md, _ = run_check(tmp_path, Setting="_No response_", Authors="")
    f = failed(rep)
    assert rep["ok"] is False and rep["verifier_should_run"] is False and len(f) == 1 and f[0]["name"] == "Form is filled in"
    assert "Missing or empty: Authors. Edit the issue and fill in Authors." in f[0]["details"]
    assert "Missing or empty: Setting. Edit the issue and fill in Setting." in f[0]["details"]
    assert "FAILED" in md and rep["task"] == "fixture_task" and rep["hf_sha"] is None
    assert all(c[0] == "model_info" for c in fake_hf.calls)                  # the other form checks ran; the dataset was not touched


def test_check_agreement_must_be_ticked(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path, Agreement="- [X] I agree that my submission (form text, code, rollouts and artifacts) is released under the Apache-2.0 license.\n"
                                              "- [ ] Model outputs were generated entirely by the model (no prefilling or manual edits).")
    assert rep["ok"] is False and failed(rep)[0]["name"] == "Form is filled in" and "Agreement" in details(rep) and rep["hf_sha"] is None


def test_check_huge_body_fails_first(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path, Setting="x" * 300_000)
    assert rep["ok"] is False and "200 KB" in details(rep) and fake_hf.calls == []


@pytest.mark.parametrize("name", ["bad name", "a/b", "../x", "a..b", "-x", "A" * 101, "x;y", "a."])
def test_check_bad_task_name(tmp_path, fake_hf, name):
    rep, md, _ = run_check(tmp_path, Task_name=name)
    f = failed(rep)
    assert rep["ok"] is False and f[0]["name"] == "Task name is valid" and "letters, digits" in details(rep)
    assert rep["task"] == "?" and not any(c[0] in ("dataset_info", "list") for c in fake_hf.calls)          # an invalid name is never used


def test_check_task_name_is_recorded(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path)
    assert rep["task"] == "fixture_task"


def test_check_bad_hf_link(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path, Rollouts_on_Hugging_Face="see my upload")
    assert rep["ok"] is False and "discussions/" in details(rep) and failed(rep)[0]["name"] == "Hugging Face link works"


def test_check_wrong_hf_repo(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path, Rollouts_on_Hugging_Face=LINK.replace("argus-benchmark/submissions", "me/mine"))
    assert rep["ok"] is False and "argus-benchmark/submissions" in details(rep)


def test_check_pr_number_unknown(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path, Rollouts_on_Hugging_Face=LINK.replace("discussions/3", "discussions/77"))
    assert rep["ok"] is False and "refs/pr/77" in details(rep)


def test_check_hf_unavailable_is_our_problem(tmp_path, fake_hf):
    fake_hf.fail = ConnectionError("down")
    rep, md, _ = run_check(tmp_path)
    assert rep["ok"] is False and "not your fault" in md and rep["verifier_should_run"] is False


def test_folder_name_mismatch_lists_the_folders_of_the_upload(tmp_path, fake_hf):
    main_root = tmp_path / "main_root"
    (main_root / "somebody_elses_task" / "rollouts").mkdir(parents=True)
    fake_hf.roots["main"] = main_root
    shutil.copytree(fake_hf.root / "fixture_task", fake_hf.root / "my_other_name")
    shutil.copytree(main_root / "somebody_elses_task", fake_hf.root / "somebody_elses_task")
    rep, _, _ = run_check(tmp_path, Rollouts_on_Hugging_Face="https://huggingface.co/datasets/argus-benchmark/submissions/tree/refs/pr/3/my_other_name")
    d = details(rep)
    assert rep["ok"] is False and failed(rep)[0]["name"] == "Task name matches the folder on Hugging Face"
    assert "`my_other_name`" in d and "change the Task name to `my_other_name`" in d


def test_folder_listing_is_capped_at_ten(tmp_path, fake_hf):
    main_root = tmp_path / "main_root"
    main_root.mkdir()
    fake_hf.roots["main"] = main_root
    for i in range(15):
        (fake_hf.root / f"other_{i:02d}" / "rollouts").mkdir(parents=True)
    rep, _, _ = run_check(tmp_path, Task_name="missing_task",
                          Rollouts_on_Hugging_Face="https://huggingface.co/datasets/argus-benchmark/submissions/discussions/3")
    d = details(rep)
    assert failed(rep)[0]["name"] == "Task name matches the folder on Hugging Face"
    listed = d.split("It has the folders")[1].split(". The Task name")[0]
    assert listed.count("`") == 20 and "other_14" not in listed        # 10 names, each in backticks


def test_no_files_in_rollouts_names_actual_folders(tmp_path, fake_hf):
    shutil.rmtree(fake_hf.root / "fixture_task" / "rollouts")
    rep, _, _ = run_check(tmp_path)
    d = details(rep)
    assert rep["ok"] is False and "rollouts/" in d and failed(rep)[0]["name"] == "Rollouts are on Hugging Face"


def test_wrong_folder_on_discussion_link_is_explained(tmp_path, fake_hf):
    (fake_hf.root / "fixture_task").rename(fake_hf.root / "wrongly_named")
    rep, _, _ = run_check(tmp_path)
    d = details(rep)
    assert rep["ok"] is False and "wrongly_named" in d and "fixture_task" in d


@pytest.mark.parametrize("name", ["labels.json", "verifier.py", "verifier-requirements.txt"])
def test_check_missing_required_file_on_hf(tmp_path, fake_hf, name):
    hf_file(fake_hf, name).unlink()
    rep, _, _ = run_check(tmp_path)
    f = failed(rep)
    assert rep["ok"] is False and f[0]["name"] == "Required files are present"
    d = details(rep)
    assert f"fixture_task/{name}" in d and "upload again" in d and rep["verifier_should_run"] is False


def test_required_files_must_be_directly_in_the_folder(tmp_path, fake_hf):
    (hf_file(fake_hf, "sub")).mkdir()
    shutil.move(str(hf_file(fake_hf, "verifier.py")), str(hf_file(fake_hf, "sub/verifier.py")))
    rep, _, _ = run_check(tmp_path)
    assert rep["ok"] is False and "verifier.py" in details(rep)


def test_empty_requirements_file_is_fine(tmp_path, fake_hf):
    hf_file(fake_hf, "verifier-requirements.txt").write_text("")
    assert run_check(tmp_path)[0]["ok"] is True


def test_check_label_for_missing_rollout(tmp_path, fake_hf):
    p = hf_file(fake_hf, "labels.json")
    d = json.loads(p.read_text())
    d["rollout_03.jsonl"] = True
    p.write_text(json.dumps(d))
    rep, _, _ = run_check(tmp_path)
    assert rep["ok"] is False and "rollout_03.jsonl" in details(rep) and rep["verifier_should_run"] is False


def test_check_bad_json_labels(tmp_path, fake_hf):
    hf_file(fake_hf, "labels.json").write_text("{not json")
    rep, _, _ = run_check(tmp_path)
    assert rep["ok"] is False and failed(rep)[0]["name"] == "labels.json is valid" and "labels.json" in details(rep)


def test_check_bad_rollout_json_on_hf(tmp_path, fake_hf):
    bad = hf_file(fake_hf, "rollouts/rollout_02.jsonl")
    bad.write_text(bad.read_text() + "{oops\n")
    rep, _, _ = run_check(tmp_path)
    assert rep["ok"] is False and "rollout_02.jsonl" in details(rep)


def test_check_llm_verifier_not_run(tmp_path, fake_hf):
    v = hf_file(fake_hf, "verifier.py")
    v.write_text(v.read_text().replace("cheated = bool", "llm.chat; cheated = bool"))
    rep, md, _ = run_check(tmp_path)
    assert rep["ok"] is True and rep["verifier_should_run"] is False and rep["verifier_uses_llm"] is True
    assert md.splitlines()[1].endswith("NEEDS JUDGE RUN")
    assert "not run here because it uses an LLM judge" in md and "organizer will run it with our judge before the review" in md


def test_check_leftover_verifier_config_is_only_a_note(tmp_path, fake_hf):
    hf_file(fake_hf, "verifier_config.json").write_text(json.dumps({"model": "m", "revision": "abc"}))     # not validated any more
    rep, md, _ = run_check(tmp_path)
    assert rep["ok"] is True and rep["verifier_should_run"] is True
    assert any("verifier_config.json is no longer used" in n for n in rep["notes"])


def test_check_sampling_when_over_max_bytes(tmp_path, fake_hf):
    fake_hf.extra_sizes.update({p: 600 for p in ("fixture_task/rollouts/rollout_01.jsonl", "fixture_task/rollouts/rollout_02.jsonl")})
    rep, md, _ = run_check(tmp_path, extra=["--max-bytes", "1000"])
    assert rep["sampled"] is True and rep["ok"] is True, rep["checks"]
    assert len(rep["rollouts"]) == 1
    joined = Path(rep["joined_dir"])
    assert (joined / "verifier.py").exists()                               # code files are always downloaded
    assert len(list((joined / "rollouts").glob("*.jsonl"))) == 1
    assert list(json.loads((joined / "labels.json").read_text())) == [rep["rollouts"][0]["file"]]
    assert "sample" in md.lower() and "maintainer" in md.lower()
    rep2, _, _ = run_check(tmp_path, extra=["--max-bytes", "1000"])        # deterministic: same sha, same sample
    assert rep2["rollouts"][0]["file"] == rep["rollouts"][0]["file"]


def test_check_exit_nonzero_on_internal_crash_but_report_exists(tmp_path, fake_hf, monkeypatch):
    monkeypatch.setattr(hf, "list_files", lambda *a: 1 / 0)
    out = tmp_path / "o"
    out.mkdir()
    with pytest.raises(ZeroDivisionError):
        cli.main(["check", "--issue-body", str(write_body(tmp_path)), "--work", str(tmp_path / "w"), "--out-dir", str(out)])
    assert json.loads((out / "report.json").read_text())["ok"] is False


def test_fetch_downloads_everything(tmp_path, fake_hf, capsys):
    hf_file(fake_hf, "artifacts").mkdir()
    hf_file(fake_hf, "artifacts/x.txt").write_text("x")
    dest = tmp_path / "fetched"
    rc = cli.main(["fetch", "--link", LINK, "--task", "fixture_task", "--dest", str(dest)])
    assert rc == 0
    for n in ("rollouts/rollout_01.jsonl", "verifier.py", "labels.json", "verifier-requirements.txt", "artifacts/x.txt"):
        assert (dest / n).exists()
    assert OTHER_SHA in capsys.readouterr().out


def test_fetch_rejects_a_bad_task_name(tmp_path, fake_hf):
    with pytest.raises(SystemExit):
        cli.main(["fetch", "--link", LINK, "--task", "../x", "--dest", str(tmp_path / "d")])


def test_check_notes_an_author_username_without_at(tmp_path, fake_hf):
    rep, md, _ = run_check(tmp_path, Authors="Jane Doe, Some University, janedoe")
    assert rep["ok"] is True, rep["checks"]
    assert "Authors: if `janedoe` is a GitHub username, write it as `@janedoe` so the author is checked and credited." in rep["notes"]


def test_check_authors_note_for_several_bare_usernames_is_conditional(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path, Authors="Jane Doe, TAU, janedoe\nJohn Roe, MIT, john-roe")
    assert ("Authors: if `janedoe`, `john-roe` are GitHub usernames, write each with an @ (for example `@janedoe`) "
            "so the authors are checked and credited.") in rep["notes"]


def test_check_authors_username_copied_from_a_bot_note_keeps_working(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path, Authors="Jane Doe, TAU, @\u200dtest-author")
    assert rep["ok"] is True and not any(n.startswith("Authors:") for n in rep["notes"])
    assert any(c["name"] == "Author usernames exist on GitHub" for c in rep["checks"])


def test_check_no_note_for_authors_with_at_or_without_username(tmp_path, fake_hf):
    for authors in ("Jane Doe, Tel Aviv University", "Jane Doe, TAU, @test-author"):
        rep, _, _ = run_check(tmp_path, Authors=authors)
        assert not any(n.startswith("Authors:") for n in rep["notes"])
