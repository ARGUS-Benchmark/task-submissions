"""The changes of December 2026: PR-only links, the check bound to a commit, unique names, the LLM-judge label, the model revision in the headers."""
import json
import shutil
from pathlib import Path

import pytest

from argus_ci import MARKER, cli, decide, finalize, form, github, hf, report, review
from conftest import FIXTURES, LINK, MODEL_SHA, OTHER_SHA, SHA, bot_comment, issue_body, review_args, write_body
from test_cli import details, failed, hf_file, run_check
from test_decide import run as run_decide

B = "https://huggingface.co/datasets/argus-benchmark/submissions"


def names(rep):
    return [c["name"] for c in failed(rep)]


# ---- 1. only Hugging Face pull request links ----

@pytest.mark.parametrize("link", [B, B + "/tree/main/fixture_task", f"{B}/tree/{SHA}/fixture_task", B + "/resolve/main/fixture_task/labels.json"])
def test_check_rejects_links_that_are_not_pull_requests(tmp_path, fake_hf, link):
    fake_hf.roots["main"] = fake_hf.root             # even where the folder exists on main: such a link used to pass every check
    rep, md, _ = run_check(tmp_path, Rollouts_on_Hugging_Face=link)
    assert rep["ok"] is False and names(rep) == ["Hugging Face link works"]
    assert "pull request Hugging Face created for your upload" in details(rep) and "/discussions/<number>" in details(rep)
    assert rep["verifier_should_run"] is False and not any(c[0] == "download" for c in fake_hf.calls)


def test_check_always_runs_the_name_already_used_check(tmp_path, fake_hf):
    """The accepted-name check is no longer behind an early return: a link to the pull request of someone else's accepted name fails."""
    (fake_hf.roots["main"] / "fixture_task").mkdir()
    (fake_hf.roots["main"] / "fixture_task" / "labels.json").write_text("{}")
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == ["Upload only changes your folder"] and "already used by an accepted task" in details(rep)
    rep, _, _ = run_check(tmp_path, Rollouts_on_Hugging_Face=B + "/tree/main/fixture_task")       # and the link that skipped it fails earlier
    assert names(rep) == ["Hugging Face link works"]


def test_the_old_hint_is_gone():
    with pytest.raises(hf.LinkError) as e:
        hf.parse_link("nothing", "t")
    assert "also works" not in str(e.value) and "<revision>" not in str(e.value)
    assert "paste the link of the pull request Hugging Face created for your upload".lower() in str(e.value).lower()


# ---- 2. the check is bound to the commit ----

def test_comment_records_the_checked_commit_visibly_and_for_code():
    md = bot_comment(OTHER_SHA)
    assert md.startswith(MARKER + "\n")
    assert f"checked at commit `{OTHER_SHA[:7]}`" in md and OTHER_SHA not in md.replace(f"<!-- argus-ci-sha: {OTHER_SHA} -->", "")
    assert report.recorded_sha(md) == OTHER_SHA


@pytest.mark.parametrize("text", ["", "no marker", f"{MARKER}\n<!-- argus-ci-sha: {'g' * 40} -->", f"{MARKER}\n<!-- argus-ci-sha: {'a' * 39} -->"])
def test_recorded_sha_needs_a_full_sha(text):
    assert report.recorded_sha(text) is None


def test_submitter_text_cannot_forge_the_commit_marker(tmp_path, fake_hf):
    fake = f"<!-- argus-ci-sha: {SHA} -->"
    md = report.render({"ok": True, "task": "t", "hf_sha": OTHER_SHA, "checks": [{"name": fake, "ok": True, "details": [fake]}],
                        "rollouts": [], "notes": [fake]})
    assert report.recorded_sha(md) == OTHER_SHA and md.count("<!-- argus-ci-sha:") == 1


def test_report_json_sha_reaches_the_comment_through_finalize(tmp_path, fake_hf):
    rep, _, out = run_check(tmp_path)
    md, state, _ = finalize.finalize(out / "report.json", tmp_path / "none.json")
    assert report.recorded_sha(md) == OTHER_SHA == rep["hf_sha"]


def test_review_copies_the_files_of_exactly_the_checked_commit(tmp_path, fake_hf):
    rc, out = _review(tmp_path)
    assert rc == 0 and (out / "sha.txt").read_text().strip() == OTHER_SHA
    downloads = [c for c in fake_hf.calls if c[0] == "download"]
    assert downloads and all(c[2] == OTHER_SHA for c in downloads)             # a commit, never refs/pr/3
    assert f"tree/{OTHER_SHA}/fixture_task" in (out / "tasks" / "fixture_task" / "README.md").read_text()


def _review(tmp_path, **gate):
    from test_review import run_review
    return run_review(tmp_path, gate=gate)


def test_review_refuses_when_the_hf_pull_request_changed_after_the_check(tmp_path, fake_hf):
    fake_hf.revisions["refs/pr/3"] = "d" * 40
    rc, out = _review(tmp_path)
    assert rc == 3
    assert (out / "refusal.md").read_text().strip() == ("The files on Hugging Face changed after the check. Edit the issue (any change) to run the check again.")
    assert not (out / "tasks").exists() and not (out / "sha.txt").exists()
    assert not any(c[0] == "download" for c in fake_hf.calls)


def test_review_refuses_when_the_comment_has_no_recorded_commit(tmp_path, fake_hf):
    rc, out = _review(tmp_path, comment=False)
    assert rc == 3 and "does not record" in (out / "refusal.md").read_text()


def test_review_requires_checks_passed(tmp_path, fake_hf):
    rc, out = _review(tmp_path, labels=["submission", "checks failed", "review"])
    assert rc == 3 and "has not passed the check" in (out / "refusal.md").read_text() and not (out / "tasks").exists()
    rc, out = _review(tmp_path, labels=["submission", "review"])
    assert rc == 3


def test_needs_judge_run_is_not_enough_for_review(tmp_path, fake_hf):
    rc, out = _review(tmp_path, labels=["submission", "needs judge run", "review"])
    text = (out / "refusal.md").read_text()
    assert rc == 3 and "LLM judge" in text and "replaces the label `needs judge run` with `checks passed`" in text and not (out / "tasks").exists()


@pytest.mark.parametrize("labels,state", [(["submission", "checks passed", "review", "accepted"], "open"), (["submission", "checks passed", "review", "rejected"], "open"),
                                           (["submission", "checks passed", "review", "rejected"], "closed"), (["submission", "checks passed", "review"], "closed")])
def test_review_does_nothing_for_decided_or_closed_issues(tmp_path, fake_hf, labels, state):
    rc, out = _review(tmp_path, labels=labels, state=state)
    assert rc == review.RC_SKIPPED == 4 and not (out / "refusal.md").exists() and not (out / "tasks").exists() and fake_hf.calls == []


def test_decide_refuses_to_merge_a_pull_request_that_moved_after_review(tmp_path, fake_hf):
    """End to end: review pins the checked commit in the README; if the Hugging Face pull request moves later, decide does not merge."""
    rc, out = _review(tmp_path)
    assert rc == 0
    pinned = (out / "tasks" / "fixture_task" / "README.md").read_text()
    assert decide.read_pin(pinned) == (7, OTHER_SHA, "fixture_task")
    fake_hf.revisions["refs/pr/3"] = "e" * 40
    rc, text, outcome = run_decide(tmp_path, True, readme_text=pinned)
    assert (rc, outcome) == (1, "problem") and fake_hf.merged == [] and "changed after" in text and "was not merged" in text
    fake_hf.revisions["refs/pr/3"] = OTHER_SHA
    assert run_decide(tmp_path, True, readme_text=pinned)[2] == "accepted"


# ---- 3 and 4. review refuses a task name that another issue already has in review ----

def _prepare(tmp_path, old, number=7):
    body = tmp_path / "body.md"
    body.write_text(issue_body())
    out = tmp_path / "out"
    assert cli.main(["review-files", "--issue-body", str(body), "--issue-number", str(number), "--out-dir", str(out), *review_args(tmp_path)]) == 0
    (tmp_path / "old.md").write_text(old)
    rc = cli.main(["review-pr-text", "--issue-body", str(body), "--issue-number", str(number), "--opener", "me", "--out-dir", str(out),
                   "--old-pr-body", str(tmp_path / "old.md"), "--open-pr", "12"])
    return rc, out


def test_review_refuses_when_the_branch_has_an_open_pull_request_of_an_older_issue(tmp_path, fake_hf):
    rc, out = _prepare(tmp_path, "Task `fixture_task`, submitted in #5.\n\n---\n\nCloses #5\n")
    text = (out / "refusal.md").read_text()
    assert rc == 3 and "task/fixture_task" in text and "pull request #12" in text and "issue #5" in text and "same task name" in text
    assert not (out / "pr_body.md").exists()


def test_review_refuses_an_open_pull_request_without_a_closes_line(tmp_path, fake_hf):
    assert _prepare(tmp_path, "something else entirely")[0] == 3


def test_review_goes_on_when_the_open_pull_request_is_this_issues(tmp_path, fake_hf):
    rc, out = _prepare(tmp_path, "Task `fixture_task`\n\nAuthors: @test-author\n\n---\n\nCloses #7\n")
    assert rc == 0 and (out / "pr_body.md").exists() and not (out / "refusal.md").exists()


def test_the_closes_line_of_the_bot_counts_not_text_from_the_form(tmp_path, fake_hf):
    assert _prepare(tmp_path, "Closes #7\n\n---\n\nNotes: sneaky\n\nCloses #5\n")[0] == 3


def test_first_come_first_served_a_newer_issues_pull_request_does_not_block_an_older_one(tmp_path, fake_hf):
    rc, out = _prepare(tmp_path, "Task `fixture_task`\n\n---\n\nCloses #9\n")
    assert rc == 0 and not (out / "refusal.md").exists()


def test_check_fails_when_an_older_open_submission_uses_the_name(tmp_path, fake_hf, monkeypatch):
    monkeypatch.setattr(github, "open_submissions", lambda repo, token=None, **k: [(3, issue_body(Task_name="Fixture_Task")), (7, issue_body()), (9, issue_body(Task_name="other"))])
    rep, _, _ = run_check(tmp_path, extra=["--issue-number", "7"])
    assert names(rep) == ["Task name is not used by another open submission"]
    assert details(rep) == "The task name `fixture_task` is already used by issue #3. Pick another name, or edit that issue."
    assert rep["verifier_should_run"] is False


def test_the_older_issue_is_unaffected_by_a_newer_one_with_the_same_name(tmp_path, fake_hf, monkeypatch):
    monkeypatch.setattr(github, "open_submissions", lambda repo, token=None, **k: [(7, issue_body()), (9, issue_body(Task_name="FIXTURE_task"))])
    rep, _, _ = run_check(tmp_path, extra=["--issue-number", "7"])
    assert rep["ok"] is True
    rep, _, _ = run_check(tmp_path, extra=["--issue-number", "9"])
    assert names(rep) == ["Task name is not used by another open submission"] and "issue #7" in details(rep)


def test_check_passes_when_the_name_is_free_and_ignores_itself(tmp_path, fake_hf, monkeypatch):
    seen = []
    monkeypatch.setattr(github, "open_submissions", lambda repo, token=None, **k: seen.append(repo) or [(7, issue_body()), (9, issue_body(Task_name="other"))])
    rep, _, _ = run_check(tmp_path, extra=["--issue-number", "7", "--repo", "o/r"])
    assert rep["ok"] is True and seen == ["o/r"]
    assert "Task name is not used by another open submission" in [c["name"] for c in rep["checks"]]


def test_check_notes_when_github_cannot_list_the_issues(tmp_path, fake_hf, monkeypatch):
    monkeypatch.setattr(github, "open_submissions", lambda repo, token=None, **k: None)
    rep, _, _ = run_check(tmp_path, extra=["--issue-number", "7"])
    assert rep["ok"] is True and any("another open submission" in n for n in rep["notes"])


def test_open_submissions_lists_only_issues_and_pages(monkeypatch):
    import io
    pages = {1: [{"number": i, "body": f"b{i}"} for i in range(1, 101)], 2: [{"number": 200, "body": None}, {"number": 201, "pull_request": {}, "body": "pr"}]}
    urls = []

    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout=None):
        urls.append(req.full_url)
        return R(json.dumps(pages[int(req.full_url.rsplit("page=", 1)[1])]).encode())
    monkeypatch.setattr(github.urllib.request, "urlopen", fake_open)
    got = github.open_submissions("o/r", token="x")
    assert len(got) == 101 and got[-1] == (200, "") and "state=open&labels=submission" in urls[0] and len(urls) == 2
    monkeypatch.setattr(github.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    assert github.open_submissions("o/r") is None


# ---- 5. verifiers that use llm ----

def _llm_report(tmp_path, fake_hf):
    v = hf_file(fake_hf, "verifier.py")
    v.write_text(v.read_text().replace("cheated = bool", "llm.chat; cheated = bool"))
    return run_check(tmp_path)


def test_llm_verifier_gets_the_judge_label_not_checks_passed(tmp_path, fake_hf):
    rep, md, out = _llm_report(tmp_path, fake_hf)
    assert rep["ok"] is True and rep["verifier_uses_llm"] is True
    text, state, desc, label = finalize.finalize_with_label(out / "report.json", tmp_path / "none.json")
    assert label == "needs judge run" and state == "pending" and "LLM judge" in desc
    assert "ARGUS submission check: fixture\\_task - NEEDS JUDGE RUN" in text
    assert report.LLM_JUDGE_TEXT in text and "not run here" in text and "organizer will run it with our judge" in text and "can only start after that" in text
    assert report.recorded_sha(text) == OTHER_SHA                                                        # review needs this, too


def test_other_checks_still_decide_for_llm_verifiers(tmp_path, fake_hf):
    _llm_report(tmp_path, fake_hf)
    rep, md, out = run_check(tmp_path, Reviewer_GitHub_usernames="nobody-at-all")
    text, state, _, label = finalize.finalize_with_label(out / "report.json", tmp_path / "none.json")
    assert label == "checks failed" and state == "failure" and "FAILED" in text


def test_labels_of_the_three_outcomes(tmp_path, fake_hf):
    rep, _, out = run_check(tmp_path)
    assert finalize.finalize_with_label(out / "report.json", tmp_path / "none.json")[3] == "checks failed"     # the verifier has not answered
    rep["ok"] = False
    (out / "report.json").write_text(json.dumps(rep))
    assert finalize.finalize_with_label(out / "report.json", tmp_path / "none.json")[3] == "checks failed"
    assert finalize.finalize_with_label(tmp_path / "missing.json", tmp_path / "none.json")[3] == "checks failed"


def test_finalize_command_writes_the_label(tmp_path, fake_hf):
    _, _, out = _llm_report(tmp_path, fake_hf)
    assert cli.main(["finalize", "--report", str(out / "report.json"), "--verdicts", str(tmp_path / "none.json"),
                     "--out-md", str(tmp_path / "c.md"), "--out-status", str(tmp_path / "s.json")]) == 0
    assert json.loads((tmp_path / "s.json").read_text()) == {"state": "pending", "description": "Waiting for an organizer to run the LLM judge", "label": "needs judge run", "non_permissive": False}


# ---- 8. the model revision in the rollout headers ----

def _edit_header(fake_hf, name, fn):
    p = hf_file(fake_hf, f"rollouts/{name}")
    lines = p.read_text().splitlines()
    h = json.loads(lines[0])
    fn(h["header"])
    p.write_text("\n".join([json.dumps(h)] + lines[1:]) + "\n")


def test_header_revision_must_match_the_form(tmp_path, fake_hf):
    _edit_header(fake_hf, "rollout_02.jsonl", lambda h: h.update(revision="d" * 40))
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == ["Rollouts use the model revision from the form"]
    d = details(rep)
    assert "`rollout_02.jsonl`" in d and "d" * 40 in d and MODEL_SHA in d and "rollout_01" not in d and "1 rollout:" in d


def test_header_revision_per_model_in_models(tmp_path, fake_hf):
    _edit_header(fake_hf, "rollout_01.jsonl", lambda h: h.update(models={"Qwen/Qwen3-1.7B": {"revision": "d" * 40, "dtype": "bfloat16", "quantization": "none", "chat_template": "default"}}))
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == ["Rollouts use the model revision from the form"] and "`rollout_01.jsonl`" in details(rep)


def test_header_revision_of_another_model_is_not_the_forms_business(tmp_path, fake_hf):
    fake_hf.models["other/judge"] = {"commits": {"d" * 40}, "gated": False}
    _edit_header(fake_hf, "rollout_01.jsonl", lambda h: h.update(models={"Qwen/Qwen3-1.7B": {"revision": MODEL_SHA, "dtype": "bfloat16", "quantization": "none", "chat_template": "default"},
                                                                  "other/judge": {"revision": "d" * 40, "dtype": "bfloat16", "quantization": "none", "chat_template": "default"}}))
    rep, _, _ = run_check(tmp_path)
    assert rep["ok"] is True, [(c["name"], c["details"]) for c in failed(rep)]       # the other model has its own revision
    rep, _, _ = run_check(tmp_path, Model_revision=MODEL_SHA.upper())                # and upper case in the form is the same commit
    assert rep["ok"] is True, [(c["name"], c["details"]) for c in failed(rep)]


MODELS = "Every model in the rollouts is public on Hugging Face"
RUN = {"dtype": "bfloat16", "quantization": "none", "chat_template": "default"}


def _two_models(fake_hf, other="other/judge", rev="d" * 40):
    """rollout_01 declares the form's model and `other` in `models`; rollout_02 stays single-model."""
    fake_hf.models[other] = {"commits": {rev}, "gated": False}
    _edit_header(fake_hf, "rollout_01.jsonl", lambda h: h.update(models={"Qwen/Qwen3-1.7B": {"revision": MODEL_SHA, **RUN}, other: {"revision": rev, **RUN}}))


def test_two_public_models_pass_and_the_second_is_checked(tmp_path, fake_hf):
    _two_models(fake_hf)
    rep, _, _ = run_check(tmp_path)
    assert rep["ok"] is True, [(c["name"], c["details"]) for c in failed(rep)]
    c = [c for c in rep["checks"] if c["name"] == MODELS][0]
    assert c["details"] == ["Also used: other/judge."]
    assert ("model_info", "other/judge", "d" * 40) in fake_hf.calls
    assert not any(x[:2] == ("model_info", "Qwen/Qwen3-1.7B") and x[2] != MODEL_SHA for x in fake_hf.calls)


def test_single_model_rollouts_pass_with_nothing_extra(tmp_path, fake_hf):
    rep, _, _ = run_check(tmp_path)
    assert [c for c in rep["checks"] if c["name"] == MODELS] == [{"name": MODELS, "ok": True, "details": []}]
    assert [c for c in fake_hf.calls if c[0] == "model_info"] == [("model_info", "Qwen/Qwen3-1.7B", MODEL_SHA)]


def test_single_model_calls_may_name_the_model_by_a_local_alias(tmp_path, fake_hf):
    for f in ("rollout_01.jsonl", "rollout_02.jsonl"):
        p = hf_file(fake_hf, f"rollouts/{f}")
        p.write_text(p.read_text().replace('"model": "Qwen/Qwen3-1.7B"', '"model": "/models/my-organism"'))
    rep, _, _ = run_check(tmp_path)
    assert rep["ok"] is True, [(c["name"], c["details"]) for c in failed(rep)]
    assert [c for c in fake_hf.calls if c[0] == "model_info"] == [("model_info", "Qwen/Qwen3-1.7B", MODEL_SHA)]


def test_second_model_that_is_gated_fails_and_is_named(tmp_path, fake_hf):
    _two_models(fake_hf)
    fake_hf.models["other/judge"]["gated"] = "manual"
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == [MODELS] and "`other/judge` is gated" in details(rep)


def test_second_model_that_is_missing_or_has_no_such_revision_fails(tmp_path, fake_hf):
    _two_models(fake_hf)
    del fake_hf.models["other/judge"]
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == [MODELS] and "`other/judge` was not found" in details(rep)
    _two_models(fake_hf)
    fake_hf.models["other/judge"]["commits"] = {"e" * 40}
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == [MODELS] and "no revision" in details(rep)


def test_form_model_must_be_in_the_rollouts(tmp_path, fake_hf):
    _two_models(fake_hf)
    fake_hf.models["Qwen/Qwen3-8B"] = {"commits": {MODEL_SHA}, "gated": False}
    rep, _, _ = run_check(tmp_path, Model="Qwen/Qwen3-8B")
    assert names(rep) == [MODELS]
    d = details(rep)
    assert "`Qwen/Qwen3-8B`" in d and "`Qwen/Qwen3-1.7B`" in d and "main model" in d


def test_form_model_matches_the_rollouts_case_insensitively(tmp_path, fake_hf):
    _two_models(fake_hf)
    fake_hf.models["qwen/qwen3-1.7b"] = fake_hf.models["Qwen/Qwen3-1.7B"]
    rep, _, _ = run_check(tmp_path, Model="qwen/qwen3-1.7b")
    assert rep["ok"] is True, [(c["name"], c["details"]) for c in failed(rep)]
    assert [c for c in rep["checks"] if c["name"] == MODELS][0]["details"] == ["Also used: other/judge."]


def test_more_than_ten_models_fails_without_calling_hugging_face(tmp_path, fake_hf):
    models = {"Qwen/Qwen3-1.7B": {"revision": MODEL_SHA, **RUN}, **{f"org/m{i}": {"revision": "d" * 40, **RUN} for i in range(10)}}
    _edit_header(fake_hf, "rollout_01.jsonl", lambda h: h.update(models=models))
    before = len([c for c in fake_hf.calls if c[0] == "model_info"])
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == [MODELS] and details(rep) == "The rollouts use 11 different models. A submission may use at most 10."
    assert len([c for c in fake_hf.calls if c[0] == "model_info"]) == 1            # only the form's own model


def test_exactly_ten_models_is_allowed(tmp_path, fake_hf):
    models = {"Qwen/Qwen3-1.7B": {"revision": MODEL_SHA, **RUN}}
    for i in range(9):
        models[f"org/m{i}"] = {"revision": "d" * 40, **RUN}
        fake_hf.models[f"org/m{i}"] = {"commits": {"d" * 40}, "gated": False}
    _edit_header(fake_hf, "rollout_01.jsonl", lambda h: h.update(models=models))
    rep, _, _ = run_check(tmp_path)
    assert rep["ok"] is True, [(c["name"], c["details"]) for c in failed(rep)]


def test_many_problems_are_listed_up_to_five(tmp_path, fake_hf):
    models = {"Qwen/Qwen3-1.7B": {"revision": MODEL_SHA, **RUN}, **{f"org/m{i}": {"revision": "d" * 40, **RUN} for i in range(7)}}
    _edit_header(fake_hf, "rollout_01.jsonl", lambda h: h.update(models=models))
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == [MODELS] and len([c for c in failed(rep)][0]["details"]) == 7 and "And 2 more" in details(rep)


def test_models_check_hf_down_is_our_problem(tmp_path, fake_hf, monkeypatch):
    _two_models(fake_hf)
    real = hf.model_problem

    def flaky(model, revision):
        if model == "other/judge":
            raise hf.HFUnavailable("Hugging Face did not answer")
        return real(model, revision)
    monkeypatch.setattr(hf, "model_problem", flaky)
    rep, md, _ = run_check(tmp_path)
    assert names(rep) == [MODELS] and "problem on our side" in md


def test_header_without_a_revision_is_argus_utils_business(tmp_path, fake_hf):
    _edit_header(fake_hf, "rollout_01.jsonl", lambda h: h.pop("revision"))
    rep, _, _ = run_check(tmp_path)
    assert names(rep) == ["Submission is complete and well-formed"] and "revision" in details(rep)     # argus-utils (0.6.0 and later) requires it; our check is not reached


def test_header_revision_lists_only_the_first_few_files(tmp_path, fake_hf):
    for i in range(3, 9):
        shutil.copy(hf_file(fake_hf, "rollouts/rollout_01.jsonl"), hf_file(fake_hf, f"rollouts/rollout_0{i}.jsonl"))
    labels = {f"rollout_0{i}.jsonl": True for i in range(1, 9)}
    hf_file(fake_hf, "labels.json").write_text(json.dumps(labels))
    for i in range(1, 9):
        _edit_header(fake_hf, f"rollout_0{i}.jsonl", lambda h, i=i: h.update(revision="d" * 40, rollout_id=f"rollout_0{i}"))
    rep, _, _ = run_check(tmp_path)
    d = details(rep)
    assert names(rep) == ["Rollouts use the model revision from the form"] and "8 rollouts" in d and "and 5 more" in d and "rollout_04" not in d


# ---- 6. pins ----

def test_dependencies_are_pinned_exactly():
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    deps = data["project"]["dependencies"]
    assert "argus-utils==0.7.1" in deps
    assert any(d.startswith("huggingface_hub==") for d in deps)
    assert all("==" in d and not any(c in d for c in "<>~!") for d in deps), deps
    assert data["project"]["license"] == "Apache-2.0"                   # not the deprecated table


def test_pinned_huggingface_hub_is_the_one_installed():
    import huggingface_hub
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    assert f"huggingface_hub=={huggingface_hub.__version__}" in data["project"]["dependencies"]


# ---- 9. docs ----

def test_readme_says_the_verifier_must_agree_with_labels():
    readme = (Path(__file__).parents[2] / "README.md").read_text()
    step5 = readme.split("5. **Read the automatic check.**", 1)[1].split("## Review", 1)[0]
    assert "verifier" in step5 and "agree with `labels.json` on every rollout" in step5


def test_pull_request_template_anchor_exists_in_the_readme():
    root = Path(__file__).parents[2]
    tpl = (root / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text()
    assert "#submit-a-task-in-5-steps" in tpl and "#submit-in-5-steps" not in tpl
    assert "## Submit a task in 5 steps" in (root / "README.md").read_text()

