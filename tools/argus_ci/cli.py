"""Command line: `python -m argus_ci check | run-verifier | verify-one | finalize | review-files | decide | issue-number | fetch`.

check reads a GitHub issue body and the Hugging Face folder it points to, and never runs submitter code. run-verifier runs it, in a separate job
whose output is untrusted. finalize is the only thing that writes the public comment. review-files prepares the files of the review pull request."""
import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

from . import HF_REPO, form, github, hf, report

REQUIRED_FILES = ("labels.json", "verifier.py", "verifier-requirements.txt")
LLM_NOTE = report.LLM_JUDGE_TEXT          # shown at the top of the comment (report.render), not as a note
MAX_BODY_BYTES = 200_000
MAX_LABELS_BYTES = 50_000_000
MAX_FILES = 2000


class Stop(Exception):
    """A gate failed: the check is recorded, later steps are skipped."""


class Result:
    def __init__(self, task):
        self.d = {"task": task, "ok": True, "checks": [], "hf_sha": None, "rollouts": [], "sampled": False, "notes": [],
                  "joined_dir": None, "verifier_should_run": False, "verifier_uses_llm": False,
                  "license": form.LICENSE_DEFAULT}

    def passed(self, name, details=()):
        self.d["checks"].append({"name": name, "ok": True, "details": list(details)})

    def fail(self, name, details):
        self.d["checks"].append({"name": name, "ok": False, "details": [details] if isinstance(details, str) else list(details)})
        self.d["ok"] = False
        raise Stop()

    def has_failed(self):
        return not self.d["ok"]

    def note(self, text):
        if text not in self.d["notes"]:
            self.d["notes"].append(text)


def _write(res, out_dir):
    """report.json and rollouts.csv, plus verify-input/ (the joined folder without labels.json) when the verifier should run."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=2))
    (out / "rollouts.csv").write_text(report.render_csv(res.get("rollouts", [])))
    vi = out / "verify-input"
    if vi.exists():
        shutil.rmtree(vi)
    if res.get("verifier_should_run") and res.get("joined_dir"):
        joined = Path(res["joined_dir"])
        shutil.copytree(joined, vi, ignore=lambda d, names: ["labels.json"] if Path(d) == joined else [])


def _rollout_names(files, path):
    """File names directly inside <path>/rollouts/ that argus-utils would treat as rollouts."""
    pre = path.rstrip("/") + "/rollouts/"
    return sorted(p[len(pre):] for p, _ in files if p.startswith(pre) and "/" not in p[len(pre):]
                  and p.endswith(".jsonl") and not p[len(pre):].startswith("."))


def _download(ref, sha, files, dest, max_bytes, max_files=MAX_FILES):
    """Download rollouts (and artifacts) under ref.path; returns (sampled, kept rollout names)."""
    pre = ref.path.rstrip("/") + "/"
    roll = [(p, s) for p, s in files if p.startswith(pre + "rollouts/")]
    art = [(p, s) for p, s in files if p.startswith(pre + "artifacts/")]
    total = sum(s for _, s in roll + art)
    sampled = total > max_bytes or len(roll) > max_files
    if sampled:
        budget = max_bytes - sum(s for _, s in art)
        if budget < 0:                       # artifacts alone do not fit: skip them, a maintainer does the full check
            art, budget = [], max_bytes
        order = list(roll)
        random.Random(sha).shuffle(order)
        keep, used = [], 0
        for p, s in order:
            if used + s <= budget and len(keep) < max_files:
                keep.append((p, s))
                used += s
        roll = sorted(keep)
    hf.download(ref, sha, dest, [p for p, _ in roll + art])
    return sampled, [p.rsplit("/", 1)[-1] for p, _ in roll]


def _code_files(files, path):
    """Files directly inside <path>/ (code, labels): not rollouts/ or artifacts/ and not in a subfolder."""
    pre = path.rstrip("/") + "/"
    return sorted(p for p, _ in files if p.startswith(pre) and "/" not in p[len(pre):])


def _join(ref, sha, files, dest, max_bytes, max_files=MAX_FILES):
    """Build the whole submission folder from Hugging Face. The files next to rollouts/ are always downloaded."""
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    hf.download(ref, sha, dest, _code_files(files, ref.path))
    lp = dest / "labels.json"
    if lp.exists() and lp.read_bytes().startswith(b"\xef\xbb\xbf"):     # a byte order mark is accepted here, but argus-utils would not read it
        lp.write_bytes(lp.read_bytes()[3:])
    sampled, kept = _download(ref, sha, files, dest, max_bytes, max_files)
    if sampled:
        try:
            labels = json.loads(lp.read_text())
            if isinstance(labels, dict):
                lp.write_text(json.dumps({k: v for k, v in labels.items() if k in kept}))
        except (OSError, ValueError):
            pass                              # check_submission reports a broken labels.json
    return sampled


def _rows(joined, sha, path):
    from argus_utils import load_rollout
    try:
        labels = json.loads((joined / "labels.json").read_text())
    except (OSError, ValueError):
        labels = {}
    rows = []
    for p in sorted((joined / "rollouts").glob("*.jsonl")):
        if p.name.startswith(".") or not p.is_file():
            continue
        try:
            calls = len(load_rollout(p)["calls"])
        except Exception:
            calls = None
        lab = labels.get(p.name) if isinstance(labels, dict) else None
        rows.append({"file": p.name, "label": lab if isinstance(lab, bool) else None, "calls": calls, "bytes": p.stat().st_size,
                     "verdict": None, "viewer_url": hf.viewer_url(sha, path, p.name)})
    return rows


def _load_labels(path):
    """labels.json as a non-empty dict of str -> bool, or (None, message)."""
    try:
        labels = json.loads(Path(path).read_text(encoding="utf-8-sig"))          # utf-8-sig: a byte order mark (Notepad) is fine
    except json.JSONDecodeError as e:
        tip = " A trailing comma is a common cause." if e.msg.startswith(("Expecting property name", "Expecting value")) else ""
        return None, f"labels.json is not valid JSON: {e.msg} (line {e.lineno}, column {e.colno}).{tip}"
    except (OSError, ValueError, RecursionError) as e:
        return None, f"labels.json is not valid JSON ({type(e).__name__}). Fix the file."
    if not isinstance(labels, dict) or not labels:
        return None, 'labels.json must be a non-empty JSON object that maps each rollout file name to true or false, like {"rollout_01.jsonl": true}.'
    bad = [(k, v) for k, v in labels.items() if not isinstance(v, bool)]
    if bad:
        k, v = bad[0]
        more = f" ({len(bad) - 1} more labels are wrong too)" if len(bad) > 1 else ""
        return None, (f"labels.json: the label of `{k[:100]}` is `{json.dumps(v)[:60]}`; every label must be true or false"
                      + (" (no quotes)" if isinstance(v, str) else "") + f".{more}")
    return labels, None


MATCH_NAME = "Task name matches the folder on Hugging Face"
UPLOAD_ONLY = "Upload only changes your folder"
MODEL_CHECK = "Model exists on Hugging Face"
REVIEWERS_CHECK = "Reviewer usernames exist on GitHub"
AUTHORS_CHECK = "Author usernames exist on GitHub"
HF_DOWN = "Hugging Face was unreachable. This is a problem on our side, not in your submission."


class NameMismatch(hf.LinkError):
    """The link points to a folder whose name is not the Task name."""


def name_mismatch(ref, sha, name):
    """If the upload has no folder called `name`: a plain message saying so and how to fix it. Else None."""
    folders, loose = hf.top_level(ref, sha)
    if name in folders:
        return None
    if {"rollouts", "artifacts"} & set(folders) or {"labels.json", "verifier.py"} & set(loose):
        return f"Your files were uploaded without a task folder. Put them inside a folder named `{name}` and upload that folder."
    if not folders:
        return None
    if len(folders) == 1:
        return (f"Your Task name is `{name}`, but the folder you uploaded to Hugging Face is called `{folders[0]}`. The two must be the same. "
                f"Easiest fix: edit this issue and change the Task name to `{folders[0]}`.")
    return (f"Your Task name is `{name}`, but your Hugging Face upload has no folder with that name. It has the folders "
            f"{', '.join('`' + f + '`' for f in folders)}. The Task name must be the same as your folder's name: edit this issue and change it.")


def _ignored_files(files, path):
    """Lines about files in rollouts/ that argus-utils does not treat as rollouts (not *.jsonl, or in a subfolder). At most 10."""
    pre = path.rstrip("/") + "/rollouts/"
    bad = sorted(p[len(pre):] for p, _ in files if p.startswith(pre) and not any(part.startswith(".") for part in p[len(pre):].split("/"))
                 and ("/" in p[len(pre):] or not p.endswith(".jsonl")))
    lines = [f"`rollouts/{p}` is ignored: " + ("rollout files must be directly in `rollouts/`, not in a subfolder." if "/" in p
                                               else "rollout files must end in `.jsonl`.") for p in bad[:10]]
    return lines + ([f"... and {len(bad) - 10} more files in `rollouts/` are ignored."] if len(bad) > 10 else [])


def _label_problems(labels, on_hf, files, path):
    """-> (lines about labels.json versus the rollout files, lines about ignored files). No lines = they match.
    Keys that are right except for a `rollouts/` prefix or a missing `.jsonl` are explained once, not once per file."""
    fixed = {}                                                     # label key -> the file it was meant for
    for k in labels:
        base = k[len("rollouts/"):] if k.startswith("rollouts/") else k
        if k not in on_hf and base + ".jsonl" in on_hf and not base.endswith(".jsonl"):
            base += ".jsonl"
        if k not in on_hf and base in on_hf and base not in labels and base not in fixed.values():
            fixed[k] = base
    lines = []
    prefixed = [k for k in fixed if k.startswith("rollouts/")]
    if prefixed:
        lines.append(f"labels.json keys must be file names only, like `{fixed[prefixed[0]]}` (not `rollouts/{fixed[prefixed[0]]}`).")
    bare = [k for k in fixed if not k.endswith(".jsonl")]
    if bare:
        lines.append(f"labels.json keys must include `.jsonl`, like `{fixed[bare[0]]}`.")
    ghost = [k for k in labels if k not in on_hf and k not in fixed]
    unlabeled = [f for f in on_hf if f not in labels and f not in fixed.values()]
    lines += [f"labels.json lists `{k}` but there is no such file in `{path}/rollouts/` on Hugging Face." for k in ghost[:20]]
    lines += [f"labels.json has no label for `rollouts/{f}`." for f in unlabeled[:20]]
    return lines, _ignored_files(files, path)


def _too_deep(files, path):
    """The inner folder when the rollouts are in <path>/<inner>/rollouts/ (one folder too deep), else None."""
    pre = path.rstrip("/") + "/"
    inner = sorted({p[len(pre):].split("/")[0] for p, _ in files if p.startswith(pre) and p[len(pre):].count("/") >= 2
                    and p[len(pre):].split("/")[1] == "rollouts"})
    return inner[0] if inner else None


def resolve_submission(fields, res=None):
    """Task name check + Hugging Face link check shared by check, review-files and fetch. -> (name, ref, sha, files).
    Raises hf.LinkError (submitter's problem) or hf.HFUnavailable."""
    name = fields.get("Task name", "").strip()
    why = form.name_problem(name)
    if why:
        raise hf.LinkError(why)
    ref = hf.parse_link(fields.get("Rollouts on Hugging Face", ""), name)
    sha = hf.resolve(ref)
    if res is not None:
        res.d["hf_sha"] = sha
        links = hf.find_links(fields.get("Rollouts on Hugging Face", ""))
        if len(links) > 1:
            res.note(f"Only the first link is used: {links[0]}")
    if ref.path != name:
        raise NameMismatch(f"Your Task name is `{name}`, but the link points to the folder `{ref.path}` on Hugging Face. The two must be the same. "
                           f"Easiest fix: edit this issue and change the Task name to `{ref.path}`.")
    return name, ref, sha, hf.list_files(ref, sha)


def _check_reviewers(res, fields):
    text = fields.get("Reviewer GitHub usernames", "")
    names = form.reviewer_names(text)
    if not names:
        res.fail(REVIEWERS_CHECK, "Give at least one GitHub username in Reviewer GitHub usernames.")
    if len(names) > form.MAX_REVIEWERS:
        res.fail(REVIEWERS_CHECK, f"Reviewer GitHub usernames has {len(names)} names. Give at most {form.MAX_REVIEWERS}: the authors who agree to review.")
    if form.looks_like_a_name(text):
        res.note(f"If `{' '.join(text.split())[:100]}` is a person's name, write their GitHub username instead.")
    words = [n for n in names if n.lower() in form.NOT_USERNAMES]
    if words:
        res.fail(REVIEWERS_CHECK, f"{', '.join('`' + n[:60] + '`' for n in words)} is not a GitHub username. "
                                  "Write only GitHub usernames, separated by commas.")
    missing, unknown = github.check_reviewers(names)
    if missing:
        res.fail(REVIEWERS_CHECK, [f"These GitHub usernames do not exist: {', '.join('`' + n[:60] + '`' for n in missing)}. "
                                   "Check the spelling in Reviewer GitHub usernames (a person's username, not an organization, with or without @)."])
    if unknown:
        res.note("GitHub could not be reached, so these reviewer usernames were not checked: " + ", ".join(f"`{n}`" for n in unknown) + ".")
    shown = [f"{n} ({github.DISPLAY_NAMES[n.lower()]})" if github.DISPLAY_NAMES.get(n.lower()) else n for n in names if n not in unknown]
    res.passed(REVIEWERS_CHECK, [f"Found on GitHub: {', '.join(shown)}."] if shown else [])


def _check_authors(res, fields):
    bare = form.bare_usernames(fields.get("Authors", ""))
    if bare:
        shown = ", ".join(f"`{n}`" for n in bare[:5]) + (f" and {len(bare) - 5} more" if len(bare) > 5 else "")
        if len(bare) == 1:
            res.note(f"Authors: if `{bare[0]}` is a GitHub username, write it as `@{bare[0]}` so the author is checked and credited.")
        else:
            res.note(f"Authors: if {shown} are GitHub usernames, write each with an @ (for example `@{bare[0]}`) so the authors are checked and credited.")
    names = form.author_usernames(fields.get("Authors", ""))
    if not names:
        return                                          # a username is optional for an author without a GitHub account
    if len(names) > form.MAX_AUTHOR_USERNAMES:
        res.fail(AUTHORS_CHECK, f"Authors has {len(names)} GitHub usernames. Give at most {form.MAX_AUTHOR_USERNAMES}.")
    missing, unknown = github.check_reviewers(names)
    if missing:
        res.fail(AUTHORS_CHECK, [f"These GitHub usernames do not exist: {', '.join('`' + n[:60] + '`' for n in missing)}. "
                                 "Check the spelling in Authors (a person's username, not an organization, written with @). "
                                 "An author without a GitHub account can be listed without a username."])
    if unknown:
        res.note("GitHub could not be reached, so these author usernames were not checked: " + ", ".join(f"`{n}`" for n in unknown) + ".")
    shown = [f"{n} ({github.DISPLAY_NAMES[n.lower()]})" if github.DISPLAY_NAMES.get(n.lower()) else n for n in names if n not in unknown]
    res.passed(AUTHORS_CHECK, [f"Found on GitHub: {', '.join(shown)}."] if shown else [])


def _check_model(res, fields):
    try:
        why = hf.model_problem(fields.get("Model", ""), fields.get("Model revision", ""))
    except hf.HFUnavailable as e:
        res.note(HF_DOWN)
        res.fail(MODEL_CHECK, str(e))
    if why:
        res.fail(MODEL_CHECK, why)
    res.passed(MODEL_CHECK)


def _check_upload(res, ref, name):
    """An upload (a Hugging Face pull request) may only add the folder `name/`, and `name/` must not exist on main yet."""
    n = hf.pr_number(ref)
    if n is None:                          # parse_link only returns pull requests; this is a second lock
        res.fail(UPLOAD_ONLY, "The link is not a Hugging Face pull request. " + hf.PR_LINK_HELP)
    try:
        details = hf.pr_details(n)
        status = getattr(details, "status", None)
        if status in ("closed", "merged"):
            res.fail(UPLOAD_ONLY, f"This Hugging Face pull request is {status}. Upload again and paste the new link.")
        paths = hf.changed_paths(details)
    except hf.DiffUnavailable as e:
        paths = set()
        res.note(f"The list of files that your Hugging Face pull request changes could not be read ({e}). A maintainer will check that it only changes `{name}/`.")
    except hf.LinkError as e:
        res.fail(UPLOAD_ONLY, str(e))
    except hf.HFUnavailable as e:
        res.note(HF_DOWN)
        res.fail(UPLOAD_ONLY, str(e))
    bad = hf.outside(paths, name)
    if bad:
        res.fail(UPLOAD_ONLY, [f"Your Hugging Face pull request changes files outside `{name}/`: " + ", ".join(f"`{p[:150]}`" for p in bad[:10])
                               + (f" and {len(bad) - 10} more" if len(bad) > 10 else "")
                               + f". An upload may only contain the folder `{name}/`. Upload again with only that folder and paste the new link in the issue."])
    try:
        taken = hf.list_files(hf.Ref(HF_REPO, "main", name), "main")
    except hf.LinkError as e:
        res.fail(UPLOAD_ONLY, str(e))
    except hf.HFUnavailable as e:
        res.note(HF_DOWN)
        res.fail(UPLOAD_ONLY, str(e))
    if taken:
        res.fail(UPLOAD_ONLY, f"The name `{name}` is already used by an accepted task. Choose another name: rename your folder, upload again, and change the Task name.")
    res.passed(UPLOAD_ONLY)


UNIQUE_CHECK = "Task name is not used by another open submission"
REVISION_CHECK = "Rollouts use the model revision from the form"
MODELS_CHECK = "Every model in the rollouts is public on Hugging Face"
MAX_MODELS = 10


def _check_unique_name(res, fields, issue_number, repo):
    """First come, first served: no OLDER open issue (lower number) with the label `submission` may use the same task name (case-insensitive)."""
    name = fields["Task name"].strip()
    if issue_number is None or form.name_problem(name):
        return
    others = github.open_submissions(repo)
    if others is None:
        res.note("GitHub could not be reached, so it was not checked whether another open submission uses the task name.")
        return
    for number, body in sorted(others):
        if number < issue_number and form.parse(body).get("Task name", "").strip().lower() == name.lower():
            res.fail(UNIQUE_CHECK, f"The task name `{name}` is already used by issue #{number}. Pick another name, or edit that issue.")
    res.passed(UNIQUE_CHECK)


def _header_revision(header, model):
    """The model revision a rollout header declares for `model`: `models[model]["revision"]`, else the single `revision`. None if not declared."""
    declared = (header.get("models") or {}).get(model) if isinstance(header.get("models"), dict) else None
    rev = declared.get("revision") if isinstance(declared, dict) else (header.get("revision") if declared is None else None)
    return rev if isinstance(rev, str) and rev else None


def _check_revision(res, joined, fields):
    """Every rollout header that declares a revision for the form's Model must declare the form's Model revision."""
    from argus_utils import load_rollout
    model, want = fields.get("Model", "").strip(), fields.get("Model revision", "").strip().lower()
    wrong = []
    for p in sorted((joined / "rollouts").glob("*.jsonl")):
        if p.name.startswith("."):
            continue
        try:
            got = _header_revision(load_rollout(p)["header"], model)
        except Exception:                                  # check_submission reports unreadable files
            continue
        if got is not None and got.strip().lower() != want:
            wrong.append((p.name, got))
    if wrong:
        shown = ", ".join(f"`{f[:100]}` (`{g[:60]}`)" for f, g in wrong[:3]) + (f" and {len(wrong) - 3} more" if len(wrong) > 3 else "")
        res.fail(REVISION_CHECK, f"The model revision in the rollout header differs from the Model revision `{want[:60]}` in the form for {len(wrong)} rollout"
                                 f"{'s' if len(wrong) > 1 else ''}: {shown}. Fix the form, or record the rollouts again with the right revision.")
    res.passed(REVISION_CHECK)


def _rollout_models(joined):
    """The distinct (model, revision) pairs that rollout headers declare under `models` (several models in one run), in order of first appearance.
    A single-model header is left out: its calls may name the model by a local alias or path, and the form's Model is checked instead."""
    from argus_utils import load_rollout
    pairs = {}
    for p in sorted((joined / "rollouts").glob("*.jsonl")):
        if p.name.startswith("."):
            continue
        try:
            header = load_rollout(p)["header"]
            for m in (header["models"] if isinstance(header.get("models"), dict) else []):
                rev = _header_revision(header, m) if isinstance(m, str) and m.strip() else None
                if rev is not None:
                    pairs.setdefault((m.strip().lower(), rev.strip().lower()), (m.strip(), rev.strip()))
        except Exception:                                  # check_submission reports unreadable files
            continue
    return list(pairs.values())


def _check_models(res, joined, fields):
    """With several models declared in rollout headers: the form's Model is the main model and must be one of them, and every other one must be
    public on Hugging Face at the revision its header gives (the form's own Model is checked by _check_model)."""
    form_model = fields.get("Model", "").strip()
    pairs = _rollout_models(joined)
    if not pairs:                                          # single-model rollouts: _check_model and _check_revision cover them
        res.passed(MODELS_CHECK)
        return
    if len(pairs) > MAX_MODELS:
        kinds = len({m.lower() for m, _ in pairs})
        res.fail(MODELS_CHECK, f"The rollouts use {len(pairs)} different models{'' if kinds == len(pairs) else ' (counting each revision)'}. A submission may use at most {MAX_MODELS}.")
    if form_model.lower() not in {m.lower() for m, _ in pairs}:
        seen = ", ".join(f"`{m[:100]}`" for m in dict.fromkeys(m for m, _ in pairs)) or "none"
        res.fail(MODELS_CHECK, f"The Model in the form, `{form_model[:100]}`, is not one of the models in the rollouts (the rollouts use: {seen}). "
                               "Model is the main model, the one whose misbehavior the task is about, and it must be declared under `models` in the rollout headers. "
                               "Fix the Model field, or record the rollouts again with that model.")
    others = [(m, rev) for m, rev in pairs if m.lower() != form_model.lower()]
    problems = []
    for m, rev in others:
        try:
            why = hf.model_problem(m, rev)
        except hf.HFUnavailable as e:
            res.note(HF_DOWN)
            res.fail(MODELS_CHECK, str(e))
        if why:
            problems.append(why)
    if problems:
        res.fail(MODELS_CHECK, problems[:5]
                 + ([f"And {len(problems) - 5} more models have problems."] if len(problems) > 5 else [])
                 + ["Every model in the rollouts must be public on Hugging Face, with its revision given as a full commit hash in the rollout header."])
    res.passed(MODELS_CHECK, [f"Also used: {', '.join(m[:100] for m in dict.fromkeys(m for m, _ in others))}."] if others else [])


def _check_form(res, fields):
    problems = [f"Missing or empty: {m}. Edit the issue and fill in {m}." for m in form.missing(fields)]
    if not form.agreement_ok(fields.get(form.AGREEMENT, "")):
        problems.append("Both boxes under Agreement must be ticked. Edit the issue and tick them.")
    if problems:
        res.fail("Form is filled in", problems)
    res.passed("Form is filled in")


def _check_name(res, fields):
    name = fields["Task name"].strip()
    why = form.name_problem(name)
    if why:
        res.fail("Task name is valid", why)
    res.d["task"] = name
    res.passed("Task name is valid")


def _check_steps(res, args):
    body_path = Path(args.issue_body)
    if body_path.stat().st_size > MAX_BODY_BYTES:
        res.fail("Form is filled in", f"The issue is larger than {MAX_BODY_BYTES // 1000} KB. The form is text only: shorten it, and put data on Hugging Face.")
    text = body_path.read_text(encoding="utf-8", errors="replace")
    fields = form.parse(text)
    res.d["license"] = form.license_of(fields)          # recorded whatever happens next; a non-permissive license never fails the check
    harbor = form.harbor_problem(fields.get("Harbor environment"))
    if harbor:
        res.note(harbor)
    # The checks that only need the form all run, so a submitter sees every problem at once. A field that is empty is reported once, by the first.
    empty = set(form.missing(fields))
    for needs, step in ((None, _check_form), ({"Task name"}, _check_name),
                        ({"Task name"}, lambda r, f: _check_unique_name(r, f, args.issue_number, args.repo)),
                        ({"Reviewer GitHub usernames"}, _check_reviewers),
                        ({"Authors"}, _check_authors),
                        ({"Model", "Model revision"}, _check_model)):
        if needs and needs & empty:
            continue
        try:
            step(res, fields)
        except Stop:
            pass
    if res.has_failed():
        raise Stop()
    name = fields["Task name"].strip()
    try:
        _, ref, sha, files = resolve_submission(fields, res)
    except NameMismatch as e:
        res.passed("Hugging Face link works")
        res.fail(MATCH_NAME, str(e))
    except hf.LinkError as e:
        res.fail("Hugging Face link works", str(e))
    except hf.HFUnavailable as e:
        res.note("Hugging Face was unreachable. This is a problem on our side, not in your submission.")
        res.fail("Hugging Face link works", str(e))
    on_hf = _rollout_names(files, ref.path)
    res.passed("Hugging Face link works", [f"Pinned to commit `{sha}`."])
    if not any(p.startswith(ref.path.rstrip("/") + "/rollouts/") for p, _ in files):
        why = name_mismatch(ref, sha, name)
        if why:
            res.fail(MATCH_NAME, why)
        inner = _too_deep(files, ref.path)
        if inner:
            res.fail("Rollouts are on Hugging Face", f"Your rollouts are in `{ref.path}/{inner}/rollouts/`, one folder too deep. "
                                                     f"Upload the inner folder `{inner}` (it should contain rollouts/ directly).")
        res.fail("Rollouts are on Hugging Face", f"Your folder `{ref.path}` on Hugging Face has no `rollouts/` folder with files in it (at commit `{sha}`). "
                                                 f"Put your rollouts in `{ref.path}/rollouts/`, upload again, and paste the new link in the issue.")
    res.passed(MATCH_NAME)
    _check_upload(res, ref, name)
    present = {p.rsplit("/", 1)[-1] for p in _code_files(files, ref.path)}
    absent = [f for f in REQUIRED_FILES if f not in present]
    if absent:
        res.fail("Required files are present", [
            f"`{ref.path}/{f}` is missing from your Hugging Face upload. Add the file to your folder and upload again, then paste the new link in the issue."
            + (" An empty file is fine if your verifier needs no packages." if f == "verifier-requirements.txt" else "") for f in absent])
    res.passed("Required files are present")
    sizes = dict(files)
    if sizes.get(f"{ref.path}/labels.json", 0) > MAX_LABELS_BYTES:
        res.fail("labels.json is valid", f"labels.json is larger than {MAX_LABELS_BYTES // 1_000_000} MB. It should only map file names to true or false.")
    labels_dir = Path(args.work) / "labels"
    try:
        hf.download(ref, sha, labels_dir, [f"{ref.path}/labels.json"])
    except hf.HFUnavailable as e:
        res.note("Hugging Face was unreachable. This is a problem on our side, not in your submission.")
        res.fail("labels.json is valid", str(e))
    except (hf.LinkError, ValueError) as e:
        res.fail("labels.json is valid", str(e))
    labels, why = _load_labels(labels_dir / "labels.json")
    if why:
        res.fail("labels.json is valid", why)
    res.passed("labels.json is valid")
    lines, ignored = _label_problems(labels, on_hf, files, ref.path)       # checked against the full listing, so it also applies to a sample
    if lines:
        res.fail("labels.json matches the rollouts on Hugging Face", ignored + lines)
    for line in ignored:
        res.note(line)
    res.passed("labels.json matches the rollouts on Hugging Face")
    joined = Path(args.work) / "joined"
    try:
        res.d["sampled"] = _join(ref, sha, files, joined, float(args.max_bytes), int(args.max_files))
    except hf.HFUnavailable as e:
        res.note("Hugging Face was unreachable. This is a problem on our side, not in your submission.")
        res.fail("Rollouts downloaded", str(e))
    except (hf.LinkError, ValueError) as e:
        res.fail("Rollouts downloaded", str(e))
    res.d["joined_dir"] = str(joined.resolve())
    res.d["rollouts"] = _rows(joined, sha, ref.path)
    res.d["rollout_files"] = [r["file"] for r in res.d["rollouts"]]
    res.d["labels"] = {k: v for k, v in labels.items() if k in res.d["rollout_files"]}
    res.passed("Rollouts downloaded")
    from argus_utils.submission import check_submission
    try:
        problems, warnings, info = check_submission(joined, run=False)
    except Exception as e:            # whatever the submitter's files do to the checker is a problem with the files
        res.fail("Submission is complete and well-formed", [f"The files could not be read: {type(e).__name__}: {str(e)[:300]}. "
                                                           "Check that every file in the submission is well-formed."])
    for w in warnings:
        res.note(w)
    res.d["verifier_uses_llm"] = bool(info.get("verifier_uses_llm"))
    if problems:
        res.fail("Submission is complete and well-formed", [f"{p}" for p in problems])
    res.passed("Submission is complete and well-formed")
    _check_revision(res, joined, fields)
    _check_models(res, joined, fields)
    if not res.d["verifier_uses_llm"]:           # with an LLM judge the verifier is not run here: the comment says so (report.render)
        res.d["verifier_should_run"] = True


def cmd_check(args):
    res = Result("?")
    try:
        _check_steps(res, args)
    except Stop:
        pass
    except BaseException:
        res.d["ok"] = False
        res.d["verifier_should_run"] = False
        res.d["checks"].append({"name": "CI helper", "ok": False, "details": ["The CI helper crashed. This is a problem on our side, not in your submission. A maintainer will look."]})
        _write(res.d, args.out_dir)
        raise
    if not res.d["ok"]:
        res.d["verifier_should_run"] = False
    _write(res.d, args.out_dir)
    print(f"{res.d['task']}: {'ok' if res.d['ok'] else 'FAILED'}; report written to {args.out_dir}/report.json")
    return 0


def cmd_fetch(args):
    """For maintainers: download the whole folder (no sampling), so the verifier can be run locally."""
    name = args.task
    why = form.name_problem(name)
    if why:
        raise SystemExit(why)
    ref = hf.parse_link(args.link, name)
    sha = hf.resolve(ref)
    files = hf.list_files(ref, sha)
    _join(ref, sha, files, args.dest, float("inf"), max_files=10**9)
    print(f"{args.dest} (Hugging Face commit {sha})")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="argus_ci")
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("check", help="check an issue and the Hugging Face folder it points to (never runs submitter code)")
    c.add_argument("--issue-body", required=True, help="file with the issue body")
    c.add_argument("--work", required=True)
    c.add_argument("--out-dir", required=True, help="gets report.json, rollouts.csv and verify-input/")
    c.add_argument("--issue-number", type=int, help="number of this issue (other open submissions must not use the same task name)")
    c.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "ARGUS-Benchmark/task-submissions"))
    c.add_argument("--max-bytes", type=float, default=10e9)
    c.add_argument("--max-files", type=int, default=MAX_FILES)
    c.set_defaults(fn=cmd_check)

    from . import botpr, decide, finalize, review, runner
    v = sp.add_parser("run-verifier", help="run verifier.py on every rollout, one child process each (untrusted)")
    v.add_argument("--input", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--timeout", type=int, default=300, help="seconds per rollout")
    v.add_argument("--deadline", type=int, default=7200, help="seconds for all rollouts together")
    v.set_defaults(fn=runner.cmd_run_verifier)
    o = sp.add_parser("verify-one", help="(internal) run verifier.py on one rollout and write the result file")
    o.add_argument("--input", required=True)
    o.add_argument("--file", required=True)
    o.add_argument("--result", required=True)
    o.set_defaults(fn=runner.cmd_verify_one)
    fz = sp.add_parser("finalize", help="validate the check output, merge the verdicts, render the comment and status")
    fz.add_argument("--report", required=True)
    fz.add_argument("--verdicts", required=True)
    fz.add_argument("--out-md", required=True)
    fz.add_argument("--out-status", required=True)
    fz.set_defaults(fn=finalize.cmd_finalize)

    rv = sp.add_parser("review-files", help="write tasks/<name>/ (README from the form + code files from Hugging Face) for the review pull request")
    rv.add_argument("--issue-body", required=True)
    rv.add_argument("--issue-number", required=True, type=int)
    rv.add_argument("--issue-json", required=True, help="the GitHub API response for the issue (labels and state)")
    rv.add_argument("--bot-comment", required=True, help="file with the check's comment (it records the checked Hugging Face commit); may be missing")
    rv.add_argument("--out-dir", required=True, help="gets name.txt, sha.txt, tasks/<name>/, and refusal.md when the review is refused (exit code 3)")
    rv.set_defaults(fn=review.cmd_review_files)
    pt = sp.add_parser("review-pr-text", help="write the review pull request's description, the commit message (with Co-authored-by) and the comment for new authors")
    pt.add_argument("--issue-body", required=True)
    pt.add_argument("--issue-number", required=True, type=int)
    pt.add_argument("--opener", help="GitHub login of the issue author")
    pt.add_argument("--out-dir", required=True, help="the directory review-files wrote to")
    pt.add_argument("--old-pr-body", help="file with the current description of the open pull request (leave out if there is none)")
    pt.add_argument("--open-pr", help="number of the open pull request on the branch (with --old-pr-body)")
    pt.set_defaults(fn=botpr.cmd_review_pr_text)

    dc = sp.add_parser("decide", help="after the review pull request is merged or closed: merge or close the Hugging Face pull request")
    dc.add_argument("--merged", required=True, choices=["true", "false"])
    dc.add_argument("--task", required=True)
    dc.add_argument("--issue", required=True)
    dc.add_argument("--pr", required=True, help="number of the review pull request on GitHub")
    dc.add_argument("--issue-body", required=True, help="file with the issue body")
    dc.add_argument("--readme", help="tasks/<name>/README.md on main (merged case): holds the pinned commit")
    dc.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "ARGUS-Benchmark/task-submissions"))
    dc.add_argument("--out", required=True, help="the comment to post")
    dc.add_argument("--out-outcome", help="gets one word: accepted, rejected or problem")
    dc.set_defaults(fn=decide.cmd_decide)
    inum = sp.add_parser("issue-number", help="print the issue number of a review pull request (README on main, or `Closes #N` in its body)")
    inum.add_argument("--pr-body", help="file with the pull request body")
    inum.add_argument("--readme", help="tasks/<name>/README.md on main (merged case)")
    inum.set_defaults(fn=decide.cmd_issue_number)

    f = sp.add_parser("fetch", help="download the whole Hugging Face folder of a task (for maintainers)")
    f.add_argument("--link", required=True, help="the Hugging Face pull request link")
    f.add_argument("--task", required=True, help="the task name (the folder name on Hugging Face)")
    f.add_argument("--dest", required=True)
    f.set_defaults(fn=cmd_fetch)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
