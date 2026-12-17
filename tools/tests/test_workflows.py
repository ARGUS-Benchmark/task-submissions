"""The workflows: structure (permissions, secrets, triggers, no event text in shell) and the label logic of their shell steps, run against a stub `gh`."""
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
WF = Path(__file__).parents[2] / ".github" / "workflows"
LABELS = ("checks passed", "checks failed", "needs judge run")
NONPERM = "non-permissive license"
needs_jq = pytest.mark.skipif(shutil.which("jq") is None, reason="jq is needed to run the workflow steps")


def load(name):
    return yaml.safe_load((WF / f"{name}.yml").read_text())


def steps(wf, job):
    return load(wf)["jobs"][job]["steps"]


def step(wf, job, name):
    return next(s for s in steps(wf, job) if s.get("name") == name)


# ---- structure ----

@pytest.mark.parametrize("name", ["submission", "review-pr", "decide", "tools-tests"])
def test_workflows_parse_and_have_top_level_permissions(name):
    wf = load(name)
    assert "permissions" in wf and set(wf["jobs"])
    assert wf["permissions"] in ({}, {"contents": "read"})


def test_no_event_text_in_shell():
    """Nothing from the event (titles, bodies, labels, branch names ...) is interpolated into a `run:` script: it goes through env."""
    for f in WF.glob("*.yml"):
        for job, j in yaml.safe_load(f.read_text())["jobs"].items():
            for s in j["steps"]:
                assert "${{" not in s.get("run", ""), (f.name, job, s.get("name"))


def test_hf_token_only_in_decide():
    for f in WF.glob("*.yml"):
        assert ("HF_TOKEN" in f.read_text()) == (f.name == "decide.yml"), f.name
    decide = load("decide")["jobs"]["decide"]["steps"]
    assert [s["name"] for s in decide if "HF_TOKEN" in json.dumps(s)] == ["Merge or close on Hugging Face"]


def test_verify_job_has_no_token_and_read_only_contents():
    v = load("submission")["jobs"]["verify"]
    assert v["permissions"] == {"contents": "read"} and "secrets." not in json.dumps(v)


def test_submission_job_permissions_are_minimal():
    jobs = load("submission")["jobs"]
    assert jobs["reset"]["permissions"] == {"issues": "write"} and "actions/checkout" not in json.dumps(jobs["reset"])
    assert jobs["check"]["permissions"] == {"contents": "read", "issues": "read"}          # reading the other open issues needs no more
    assert jobs["check"]["needs"] == "reset"                                               # no check without the reset
    assert set(jobs["report"]["permissions"]) == {"actions", "contents", "issues", "pull-requests", "statuses"}
    assert jobs["report"]["permissions"]["actions"] == "write" and jobs["report"]["permissions"]["contents"] == "read"


def test_review_pr_runs_on_the_label_or_by_hand_only():
    wf = load("review-pr")
    triggers = wf.get("on") or wf[True]
    assert triggers["issues"]["types"] == ["labeled"] and "workflow_dispatch" in triggers
    assert "edited" not in json.dumps(triggers)
    assert wf["jobs"]["review"]["permissions"]["issues"] == "write"


def test_the_removed_labels_are_not_mentioned_anywhere():
    root = WF.parents[1]
    for p in [*WF.glob("*.yml"), root / "README.md", *(Path(__file__).parents[1] / "argus_ci").glob("*.py")]:
        text = p.read_text().lower()
        assert "changes requested" not in text and "`duplicate`" not in text, p


# ---- running the shell steps with a stub gh ----

STUB = """#!/bin/bash
printf '%s\\n' "$*" >> "$GH_LOG"
case "$*" in
  "issue view"*"--json state"*) echo "${GH_STATE:-OPEN}" ;;
  "issue view"*"--json labels"*) echo "${GH_IN_REVIEW:-false}" ;;
  "api --method DELETE"*)
    if [ -n "${GH_MISSING:-}" ] && [[ "$*" == *"${GH_MISSING}"* ]]; then echo "gh: Label does not exist (HTTP 404)" >&2; exit 1; fi
    if [ -n "${GH_BROKEN:-}" ]; then echo "gh: Resource not accessible by integration (HTTP 403)" >&2; exit 1; fi ;;
esac
exit 0
"""


def run_step(tmp_path, script, env=None, files=None):
    """Run a `run:` script the way GitHub does (bash -e) in tmp_path with a stub gh first on PATH. -> (returncode, [gh calls], stderr)."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    gh = bin_ / "gh"
    gh.write_text(STUB)
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    for n, c in (files or {}).items():
        (tmp_path / n).write_text(c)
    (tmp_path / "script.sh").write_text(script)
    log = tmp_path / "gh.log"
    log.write_text("")
    e = {"PATH": f"{bin_}:{os.environ['PATH']}", "GH_LOG": str(log), "REPO": "o/r", "GH_TOKEN": "x", "HOME": str(tmp_path), **(env or {})}
    r = subprocess.run(["bash", "-e", str(tmp_path / "script.sh")], cwd=tmp_path, env=e, capture_output=True, text=True)
    return r.returncode, [l for l in log.read_text().splitlines() if l], r.stderr


@needs_jq
def test_reset_removes_the_check_labels_and_the_license_label_first(tmp_path):
    script = step("submission", "reset", "Remove the labels of the previous check")["run"]
    rc, calls, _ = run_step(tmp_path, script, {"N": "12"})
    assert rc == 0
    assert calls == [f"api --method DELETE repos/o/r/issues/12/labels/{l.replace(' ', '%20')}" for l in (*LABELS, NONPERM)]


@needs_jq
def test_reset_ignores_a_label_that_is_missing_but_not_other_errors(tmp_path):
    script = step("submission", "reset", "Remove the labels of the previous check")["run"]
    rc, calls, _ = run_step(tmp_path, script, {"N": "12", "GH_MISSING": "needs%20judge"})
    assert rc == 0 and len(calls) == 4
    rc, calls, err = run_step(tmp_path, script, {"N": "12", "GH_BROKEN": "1"})
    assert rc == 1 and "403" in err
    assert run_step(tmp_path, script, {"N": "12; rm -rf /"})[0] == 1


def report_run(tmp_path, label, state="success", in_review="false", env=None):
    script = step("submission", "report", "Post the comment, set the label and the status")["run"]
    status = json.dumps({"state": state, "description": "d", "label": label})
    return run_step(tmp_path, script, {"N": "12", "TASK": "", "GH_IN_REVIEW": in_review, **(env or {})},
                    {"comment.md": "<!-- argus-ci-report -->\nx\n", "status.json": status})


@needs_jq
@pytest.mark.parametrize("label", LABELS)
def test_report_sets_exactly_one_label(tmp_path, label):
    rc, calls, _ = report_run(tmp_path, label)
    assert rc == 0
    assert f"issue edit 12 --repo o/r --add-label {label}" in calls
    removed = [c.rsplit("/", 1)[1].replace("%20", " ") for c in calls if c.startswith("api --method DELETE")]
    assert sorted(removed) == sorted(l for l in LABELS if l != label)


@needs_jq
def test_report_refuses_an_unexpected_label_or_state(tmp_path):
    assert report_run(tmp_path, "accepted")[0] == 1
    assert report_run(tmp_path, "checks passed", state="neutral")[0] == 1
    assert not any("--add-label" in c for c in report_run(tmp_path, "review")[1])


@needs_jq
def test_report_tolerates_a_judge_label_that_does_not_exist_yet(tmp_path):
    rc, calls, _ = report_run(tmp_path, "checks passed", env={"GH_MISSING": "needs%20judge"})
    assert rc == 0


@needs_jq
@pytest.mark.parametrize("label,in_review,dispatched", [("checks passed", "true", True), ("checks passed", "false", False),
                                                          ("needs judge run", "true", False), ("checks failed", "true", False)])
def test_refresh_of_the_review_pull_request_only_after_a_pass_of_an_issue_in_review(tmp_path, label, in_review, dispatched):
    script = step("submission", "report", "Refresh the review pull request")["run"]
    rc, calls, _ = run_step(tmp_path, script, {"N": "12", "GH_IN_REVIEW": in_review}, {"status.json": json.dumps({"state": "success", "description": "d", "label": label})})
    assert rc == 0 and ("workflow run review-pr.yml --repo o/r -f issue=12" in calls) is dispatched


def decide_run(tmp_path, outcome, rc="0", state="OPEN"):
    script = step("decide", "decide", "Set the labels and close the issue")["run"]
    files = {"outcome.txt": outcome + "\n"} if outcome else {}
    return run_step(tmp_path, script, {"N": "7", "RC": rc, "GH_STATE": state}, files)


@needs_jq
def test_accepted_adds_accepted_removes_review_and_closes(tmp_path):
    rc, calls, _ = decide_run(tmp_path, "accepted")
    assert rc == 0
    assert calls == ["issue view 7 --repo o/r --json state --jq .state", "issue edit 7 --repo o/r --add-label accepted --remove-label review",
                     "issue close 7 --repo o/r --reason completed"]


@needs_jq
def test_accepted_does_not_close_an_issue_that_closes_already(tmp_path):
    rc, calls, _ = decide_run(tmp_path, "accepted", state="CLOSED")
    assert rc == 0 and not any(c.startswith("issue close") for c in calls) and any("--add-label accepted" in c for c in calls)


@needs_jq
def test_rejected_adds_rejected_removes_review_and_checks_passed_and_closes(tmp_path):
    rc, calls, _ = decide_run(tmp_path, "rejected")
    assert rc == 0
    assert "issue edit 7 --repo o/r --add-label rejected --remove-label review --remove-label checks passed" in calls
    assert "issue close 7 --repo o/r --reason not planned" in calls


@needs_jq
@pytest.mark.parametrize("outcome,rc", [("problem", "0"), ("accepted", "1"), ("rejected", "1"), ("", "0"), ("accepted", "")])
def test_a_problem_changes_no_label_and_does_not_close(tmp_path, outcome, rc):
    code, calls, _ = decide_run(tmp_path, outcome, rc=rc)
    assert code == 0 and not any(c.startswith(("issue edit", "issue close")) for c in calls)


@needs_jq
def test_decide_step_ignores_a_bad_issue_number(tmp_path):
    script = step("decide", "decide", "Set the labels and close the issue")["run"]
    assert run_step(tmp_path, script, {"N": "7 && x", "RC": "0"}, {"outcome.txt": "accepted\n"})[1] == []


def test_decide_runs_the_label_step_after_the_comment_and_before_failing():
    names = [s.get("name") for s in steps("decide", "decide")]
    assert names.index("Comment") < names.index("Set the labels and close the issue") < names.index("Mark the run as failed if something needs a maintainer")


def test_review_pr_comments_a_refusal_and_fails_the_run():
    names = [s.get("name") for s in steps("review-pr", "review")]
    assert names.index("Prepare the task folder") < names.index("Write the pull request text") < names.index("Update the branch and the pull request")
    ref = step("review-pr", "review", "Say on the issue why the review was refused")
    assert "'3'" in ref["if"] and "refusal.md" in ref["run"]
    for n in ("Write the pull request text", "Update the branch and the pull request"):
        assert "steps.files.outputs.rc == '0'" in step("review-pr", "review", n)["if"]
    assert "'4'" in step("review-pr", "review", "Mark the run as failed if the review did not start")["if"]


def test_review_pr_comments_any_other_failure_and_still_fails_the_run():
    names = [s.get("name") for s in steps("review-pr", "review")]
    assert names.index("Say on the issue that the review could not start") < names.index("Mark the run as failed if the review did not start")
    s = step("review-pr", "review", "Say on the issue that the review could not start")
    for rc in ("'0'", "'3'", "'4'"):
        assert f"steps.files.outputs.rc != {rc}" in s["if"]
    assert "steps.text.outputs.rc != '3'" in s["if"] and "steps.text.outputs.rc != '4'" not in s["if"]
    assert "failure.md" in s["run"] and "^[0-9]+$" in s["run"] and "set -euo pipefail" in s["run"]
    assert s["env"]["GH_TOKEN"] and "github.run_id" in s["env"]["RUN_URL"]


# ---- which issues are checked ----

def _submission_if(job):
    return load("submission")["jobs"][job]["if"]


def _is_checked(event_name="issues", state="open", labels=(), body=""):
    """Evaluate the `if:` of the reset job like GitHub does: contains(list, x) is membership, contains(string, x) a case-insensitive substring, a null body matches nothing."""
    def contains(hay, needle):
        if hay is None:
            return False
        if isinstance(hay, list):
            return needle in hay
        return needle.lower() in hay.lower()
    expr = _submission_if("reset")
    expr = expr.replace("github.event_name", "event_name").replace("github.event.issue.state", "state")
    expr = expr.replace("github.event.issue.labels.*.name", "labels").replace("github.event.issue.body", "body")
    expr = expr.replace("&&", " and ").replace("||", " or ")
    return eval(expr, {"contains": contains, "event_name": event_name, "state": state, "labels": list(labels), "body": body})


FORM_BODY = "### Task name\n\nfoo\n\n### Rollouts on Hugging Face\n\nhttps://huggingface.co/datasets/o/r"


def test_reset_and_check_have_the_same_condition():
    assert _submission_if("reset") == _submission_if("check")


@pytest.mark.parametrize("kw,runs", [
    (dict(labels=["submission"]), True),                                    # made with the form
    (dict(labels=["submission"], body=None), True),                         # the label alone is enough
    (dict(body=FORM_BODY), True),                                           # gh issue create, no label
    (dict(body=FORM_BODY.lower()), True),                                   # contains() ignores case
    (dict(body="### Task name\n\nfoo"), False),                            # one heading only
    (dict(body="### Rollouts on Hugging Face\n\nx"), False),
    (dict(body="How do I submit a task?"), False),                          # a question
    (dict(labels=["question"], body="How do I submit a task?"), False),
    (dict(body=None), False),                                               # null body
    (dict(state="closed", labels=["submission"], body=FORM_BODY), False),
    (dict(state="closed", body=FORM_BODY), False),
    (dict(event_name="workflow_dispatch", state=None, body=None), True),    # by hand: no issue in the event
])
def test_which_issues_are_checked(kw, runs):
    assert _is_checked(**kw) is runs


def test_the_headings_are_the_form_field_labels():
    """The form writes each field as `### <label>`: renaming one of these fields would silently stop the heading match."""
    form = yaml.safe_load((WF.parent / "ISSUE_TEMPLATE" / "submission.yml").read_text())
    labels = [f["attributes"]["label"] for f in form["body"] if f.get("type") != "markdown"]
    for heading in re.findall(r"'### ([^']+)'", _submission_if("reset")):
        assert heading in labels
    assert len(re.findall(r"'### ([^']+)'", _submission_if("reset"))) == 2


def test_no_labeled_trigger_in_the_submission_workflow():
    wf = load("submission")
    assert (wf.get("on") or wf[True])["issues"]["types"] == ["opened", "edited", "reopened"]


MARK = "Mark the issue as a submission"


def test_mark_step_is_in_reset_after_the_labels_are_removed():
    assert MARK not in [s.get("name") for s in steps("submission", "check")]
    names = [s.get("name") for s in steps("submission", "reset")]
    assert names.index(MARK) > names.index("Remove the labels of the previous check")
    s = step("submission", "reset", MARK)
    assert "if" not in s and s["env"]["N"] == "${{ github.event.issue.number || inputs.issue }}" and "set -euo pipefail" in s["run"]
    assert load("submission")["jobs"]["reset"]["permissions"] == {"issues": "write"}


@needs_jq
def test_mark_step_adds_the_submission_label_and_rejects_a_bad_number(tmp_path):
    script = step("submission", "reset", MARK)["run"]
    rc, calls, _ = run_step(tmp_path, script, {"N": "12"})
    assert rc == 0 and calls == ["issue edit 12 --repo o/r --add-label submission"]
    assert run_step(tmp_path, script, {"N": "12; rm -rf /"})[0] == 1


def _could_not_start_fires(files_rc, text_rc, failed):
    """Evaluate the `if:` of the comment step like GitHub does (always() is true; failure() = an earlier step failed; a skipped step has rc '')."""
    cond = step("review-pr", "review", "Say on the issue that the review could not start")["if"]
    expr = cond.replace("always()", "True").replace("failure()", "failed").replace("&&", " and ").replace("||", " or ")
    expr = expr.replace("steps.files.outputs.rc", "files_rc").replace("steps.text.outputs.rc", "text_rc")
    return eval(expr, {"files_rc": files_rc, "text_rc": text_rc, "failed": failed})


@pytest.mark.parametrize("files_rc,text_rc,failed,fires", [
    ("0", "0", False, False),          # all went well
    ("3", "", False, False),           # refused: has its own comment
    ("0", "3", False, False),
    ("4", "", False, False),           # nothing to do
    ("1", "", False, True),            # argus_ci crashed
    ("0", "1", False, True),
    ("0", "0", True, True),            # git push, gh pr create or edit failed
    ("0", "", True, True),             # the text step exited early (bad task name, gh pr list error): it has no rc
    ("", "", True, True),              # even fetching the issue failed
])
def test_review_pr_failure_comment_fires_only_for_failures(files_rc, text_rc, failed, fires):
    assert _could_not_start_fires(files_rc, text_rc, failed) is fires


def test_review_pr_refusal_comment_does_not_fire_on_other_failures():
    assert "failure()" not in step("review-pr", "review", "Say on the issue why the review was refused")["if"]
    assert "failure()" in step("review-pr", "review", "Say on the issue that the review could not start")["if"]


def test_every_shell_step_is_valid_bash(tmp_path):
    for f in WF.glob("*.yml"):
        for job, j in yaml.safe_load(f.read_text())["jobs"].items():
            for s in j["steps"]:
                if "run" in s:
                    p = tmp_path / "s.sh"
                    p.write_text(s["run"])
                    r = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
                    assert r.returncode == 0, (f.name, job, s.get("name"), r.stderr)


# ---- the license label ----

def license_run(tmp_path, non_permissive, env=None):
    script = step("submission", "report", "Set the license label")["run"]
    status = json.dumps({"state": "success", "description": "d", "label": "checks passed", "non_permissive": non_permissive})
    return run_step(tmp_path, script, {"N": "12", **(env or {})}, {"status.json": status})


@needs_jq
def test_license_label_is_added_only_for_a_non_permissive_license(tmp_path):
    rc, calls, _ = license_run(tmp_path, True)
    assert rc == 0 and calls == ["issue edit 12 --repo o/r --add-label non-permissive license"]
    rc, calls, _ = license_run(tmp_path, False)
    assert rc == 0 and calls == []                       # nothing to add; reset already removed a stale label


def test_license_label_step_runs_after_the_result_label():
    names = [s.get("name") for s in steps("submission", "report")]
    assert names.index("Post the comment, set the label and the status") < names.index("Set the license label")


@needs_jq
def test_a_missing_license_label_only_warns(tmp_path):
    """`gh issue edit --add-label` fails when the label does not exist in the repository. That must not fail the run."""
    script = step("submission", "report", "Set the license label")["run"]
    (tmp_path / "bin").mkdir()
    stub = STUB.replace('esac\nexit 0', '  "issue edit"*) echo "gh: could not add label: not found" >&2; exit 1 ;;\nesac\nexit 0')
    assert stub != STUB
    gh = tmp_path / "bin" / "gh"
    gh.write_text(stub)
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "status.json").write_text(json.dumps({"non_permissive": True}))
    (tmp_path / "script.sh").write_text(script)
    (tmp_path / "gh.log").write_text("")
    e = {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "GH_LOG": str(tmp_path / "gh.log"), "REPO": "o/r", "N": "12", "HOME": str(tmp_path)}
    r = subprocess.run(["bash", "-e", str(tmp_path / "script.sh")], cwd=tmp_path, env=e, capture_output=True, text=True)
    assert r.returncode == 0 and "::warning::" in r.stdout and "gh label create" in r.stdout


@needs_jq
def test_license_label_step_ignores_a_bad_issue_number(tmp_path):
    rc, calls, _ = license_run(tmp_path, True, {"N": "1; x"})
    assert rc == 1 and calls == []


def test_the_license_label_does_not_change_the_three_result_labels(tmp_path):
    script = step("submission", "report", "Post the comment, set the label and the status")["run"]
    assert "non-permissive" not in script


def test_every_github_yaml_file_parses():
    """A plain YAML value with ': ' in it breaks the whole file, and GitHub then silently shows a blank issue instead of the form."""
    root = WF.parent
    files = sorted(root.rglob("*.yml")) + sorted(root.rglob("*.yaml"))
    assert any(f.name == "submission.yml" and f.parent.name == "ISSUE_TEMPLATE" for f in files)
    for f in files:
        assert isinstance(yaml.safe_load(f.read_text()), dict), f


def test_issue_form_is_a_valid_form():
    form = yaml.safe_load((WF.parent / "ISSUE_TEMPLATE" / "submission.yml").read_text())
    assert form["name"] and form["description"] and isinstance(form["body"], list)
    for item in form["body"]:
        assert item["type"] in {"markdown", "input", "textarea", "dropdown", "checkboxes"}, item
        if item["type"] != "markdown":
            assert item["id"] and item["attributes"]["label"], item
            assert isinstance(item["attributes"].get("description", ""), str), item


def test_reviewer_field_is_a_textarea_for_mention_autocomplete():
    """GitHub only offers @-username completion in textareas, not in one-line inputs."""
    form = yaml.safe_load((WF.parent / "ISSUE_TEMPLATE" / "submission.yml").read_text())
    assert [i["type"] for i in form["body"] if i.get("id") == "reviewer"] == ["textarea"]


_GITENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env={**os.environ, **_GITENV}).stdout.strip()


@needs_jq
def test_review_update_pushes_only_when_the_files_change(tmp_path):
    """The update step force-pushes task/<name> only when tasks/<name> differs from the branch on GitHub; the description is updated every time."""
    script = step("review-pr", "review", "Update the branch and the pull request")["run"]
    origin, work, out = tmp_path / "origin.git", tmp_path / "work", tmp_path / "rt" / "review"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    _git(tmp_path, "clone", "-q", str(origin), str(work))
    (work / "README.md").write_text("repo\n")
    _git(work, "add", "README.md")
    _git(work, "commit", "-q", "-m", "init")
    _git(work, "push", "-q", "origin", "main")
    (out / "tasks" / "t1").mkdir(parents=True)
    for n, c in {"name.txt": "t1", "sha.txt": "a" * 40, "commit_message.txt": "Task t1", "pr_body.md": "body", "open.txt": ""}.items():
        (out / n).write_text(c)
    (out / "tasks" / "t1" / "README.md").write_text("form v1\n")

    def run():
        bin_ = tmp_path / "bin"
        bin_.mkdir(exist_ok=True)
        (bin_ / "gh").write_text(STUB)
        (bin_ / "gh").chmod(0o755)
        log = tmp_path / "gh.log"
        log.write_text("")
        (tmp_path / "script.sh").write_text(script)
        e = {**os.environ, **_GITENV, "PATH": f"{bin_}:{os.environ['PATH']}", "GH_LOG": str(log), "REPO": "o/r", "N": "1", "RUNNER_TEMP": str(tmp_path / "rt")}
        r = subprocess.run(["bash", "-e", str(tmp_path / "script.sh")], cwd=work, env=e, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout, log.read_text().splitlines()

    out_, calls = run()                                         # first run: the branch is new
    first = _git(origin, "rev-parse", "task/t1")
    assert any(c.startswith("pr create") for c in calls) and any(first in c for c in calls if c.startswith("api"))
    out_, calls = run()                                         # same files but no open pull request (say it was merged and reverted): pushed again
    assert "Not pushing" not in out_ and any(c.startswith("pr create") for c in calls)     # (the commit may be identical if made in the same second)
    first = _git(origin, "rev-parse", "task/t1")
    (out / "open.txt").write_text("5")
    out_, calls = run()                                         # same files: no push, the description and status still updated
    assert "Not pushing" in out_ and _git(origin, "rev-parse", "task/t1") == first
    assert any(c.startswith("pr edit 5") for c in calls) and any(first in c for c in calls if c.startswith("api"))
    (out / "tasks" / "t1" / "README.md").write_text("form v2\n")
    out_, calls = run()                                         # changed files: pushed
    second = _git(origin, "rev-parse", "task/t1")
    assert "Not pushing" not in out_ and second != first and any(second in c for c in calls if c.startswith("api"))
