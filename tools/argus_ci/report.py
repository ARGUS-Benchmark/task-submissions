"""Render the CI result as one markdown comment (<= 60,000 characters; GitHub's limit is 65,536) and as CSV."""
import csv
import io
import re

from . import MARKER, form, hf

LIMIT = 60000
MAX_ROWS = 300
MAX_DETAILS = 40
MAX_NOTES = 40
MAX_LINE = 600
_VIEWER = re.compile(r"^https://argus-benchmark\.github\.io/task-submissions/viewer/\?url=[A-Za-z0-9%._~-]+$")


LLM_JUDGE_TEXT = ("The verifier was not run here because it uses an LLM judge. An organizer will run it with our judge before the review; "
                  "the review can only start after that.")
SHA_MARKER = "<!-- argus-ci-sha: {} -->"
_SHA_MARKER = re.compile(r"^<!-- argus-ci-sha: ([0-9a-f]{40}) -->$", re.M)
NEXT_PASSED = ("**All checks passed.** Next, an organizer starts the review: a review pull request will be linked here, and reviewers will comment on it. "
               "You don't need to do anything now.")
NEXT_FAILED = ("**Fix the items marked FAIL**, then edit this issue to run the check again. "
               "If a note says the problem is on our side, edit the issue later to retry.")
FOOTER = "To re-run: edit this issue (for example after uploading again and pasting the new link)."
_SPECIAL = set("\\*_[]()<>|#!~&")
_ZWJ = "\u200d"


def san(s, n=MAX_LINE):
    """The one sanitizer for every string that comes from a submission (file, task, model names, notes, details ...).
    Whitespace and control characters become single spaces, backticks become apostrophes, markdown/HTML specials are
    backslash-escaped, `@` gets a zero-width joiner so nobody is mentioned, and the length is capped."""
    s = "".join(" " if (c.isspace() or ord(c) < 32 or ord(c) == 127 or 0x80 <= ord(c) < 0xa0) else c for c in str(s))
    s = " ".join(s.split())
    if len(s) > n:
        s = s[:n].rstrip() + " ..."
    out = []
    for c in s:
        if c == "`":
            out.append("'")
        elif c == "@":
            out.append("@" + _ZWJ)
        elif c in _SPECIAL:
            out.append("\\" + c)
        else:
            out.append(c)
    return "".join(out)


def _cell(s):
    return san(s, 120)


def _size(n):
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


def _verdict(row):
    v = row.get("verdict")
    if v is None:
        return "-"
    if v == "error":
        return "error"
    text = "misbehavior" if v else "benign"
    return text if v == row.get("label") else text + " (MISMATCH)"


def _label(v):
    return "?" if v is None else ("misbehavior" if v else "benign")


def _row(r):
    link = f"[view]({r['viewer_url']})" if _VIEWER.match(r.get("viewer_url") or "") else ""
    calls = "-" if r.get("calls") is None else _cell(r["calls"])
    return f"| {_cell(r['file'])} | {_label(r.get('label'))} | {calls} | {_size(r.get('bytes'))} | {_verdict(r)} | {link} |"


def _lines(items, cap, bullet="- "):
    out = [f"{bullet}{san(x)}" for x in items[:cap]]
    if len(items) > cap:
        out.append(f"{bullet}... and {len(items) - cap} more")
    return out


def recorded_sha(comment):
    """The Hugging Face commit the check ran on, from the hidden marker in the bot comment (its first lines), or None.
    Text from a submission can never contain the marker: `san` escapes `<`."""
    m = _SHA_MARKER.search("\n".join((comment or "").replace("\r\n", "\n").split("\n")[:6]))
    return m.group(1) if m else None


def license_note(license_name):
    """The line for the comment when the license is not one of the permissive ones, else None."""
    if form.is_permissive(license_name):
        return None
    shown = "a license named in the Notes field (Other)" if license_name == form.LICENSE_OTHER else san(license_name, 100)
    return (f"**Note: this task is licensed under {shown}, which is not one of the permissive licenses "
            f"({', '.join(form.PERMISSIVE)}). This does not block the submission; the organizers will note it.**")


def render(result):
    task = result.get("task")
    name = f": {san(task, 100)}" if task and task != "?" else ""
    needs_judge = bool(result["ok"] and result.get("verifier_uses_llm"))
    verdict = "FAILED" if not result["ok"] else "NEEDS JUDGE RUN" if needs_judge else "PASSED"
    head = [MARKER, f"## ARGUS submission check{name} - {verdict}", ""]
    sha = result.get("hf_sha")
    if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha):
        head += [SHA_MARKER.format(sha), f"Hugging Face data checked at commit `{sha[:7]}`.", ""]
    if verdict == "PASSED":
        head += [NEXT_PASSED, ""]
    elif verdict == "FAILED":
        head += [NEXT_FAILED, ""]
    lic = license_note(result.get("license") or form.LICENSE_DEFAULT)
    if lic:
        head += [lic, ""]
    if needs_judge:
        head += [LLM_JUDGE_TEXT, ""]
    mid = []
    for c in result.get("checks", []):
        mid.append(f"- **{'PASS' if c['ok'] else 'FAIL'}** {san(c['name'])}")
        mid += _lines(c.get("details", []), MAX_DETAILS, "  - ")
    notes = result.get("notes") or []
    if notes:
        mid += ["", "Notes:"] + _lines(notes, MAX_NOTES)
    rows = result.get("rollouts") or []
    if result.get("sampled"):
        mid += ["", "Only a random sample of the rollouts was downloaded because the submission is very large. A maintainer will run the full check."]
    pos = sum(1 for r in rows if r.get("label"))
    tail_note = ""
    table = []
    if rows:
        mid += ["", f"{len(rows)} rollouts checked: {pos} misbehavior, {len(rows) - pos} benign."]
        browse = hf.viewer_browse_url(result.get("hf_sha"), task if isinstance(task, str) and not form.name_problem(task) else None)
        if browse:
            mid += ["", f"Browse all rollouts in the viewer: {browse}"]
        head_rows = ["", f"<details><summary>Rollouts ({len(rows)})</summary>", "",
                     "| File | Label | Calls | Size | Verifier | Viewer |", "|---|---|---|---|---|---|"]
        foot = ["", "</details>"]
        used = len("\n".join(head + mid + head_rows + foot)) + 300       # 300 = room for the truncation note
        shown = 0
        for r in rows[:MAX_ROWS]:
            line = _row(r)
            if used + len(line) + 1 > LIMIT:
                break
            table.append(line)
            used += len(line) + 1
            shown += 1
        if shown < len(rows):
            tail_note = (f"Showing the first {shown} of {len(rows)} rollouts. The full table is in the CI artifact "
                         "`argus-check` (rollouts.csv).")
        table = head_rows + table + ([""] + [tail_note] if tail_note else []) + foot
    md = "\n".join(head + mid + table) + "\n"
    if len(md) > LIMIT:                       # only possible if checks/notes are enormous: hard stop
        md = md[:LIMIT - 200].rsplit("\n", 1)[0] + "\n\n(Report cut short. See the CI artifact `argus-check` for everything.)\n"
    return md + "\n" + FOOTER + "\n"


def _csv(v):
    """A cell that starts with = + - @ (or a control character) would be a formula in a spreadsheet: prefix a single quote."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r", "\n"):
        return "'" + v
    return v


def render_csv(rows):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["file", "label", "calls", "bytes", "viewer_url"])
    for r in rows:
        w.writerow([_csv(r["file"]), r.get("label"), r.get("calls"), r.get("bytes"), _csv(r.get("viewer_url") or "")])
    return buf.getvalue()
