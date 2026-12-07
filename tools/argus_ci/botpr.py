"""The text of the review pull request: its description, the commit message and the comment for newly added authors.

Everything from the issue is data. Only names that have the shape of a GitHub username (form.valid_username) get into the output,
and the workflow reads the results from files, so nothing from the issue reaches a shell."""
import re
import sys
from pathlib import Path

from . import HF_REPO, decide, form, github, hf, review

MAX_BODY_BYTES = 60_000
_AUTHORS_PREFIX = "Authors: "
_MENTION = re.compile(r"@([A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38})(?![A-Za-z0-9_-])")


def authors_line(authors, opener):
    """`Authors: @a @b (submitted by @opener)`. Just `Authors: @opener` if there are no usernames; no `(submitted by ...)` if the opener is an author."""
    opener = opener if form.valid_username(opener) else None
    if not authors:
        return _AUTHORS_PREFIX + "@" + opener if opener else ""
    line = _AUTHORS_PREFIX + " ".join("@" + a for a in authors)
    if opener and opener.lower() not in [a.lower() for a in authors]:
        line += f" (submitted by @{opener})"
    return line


def mentioned_authors(pr_body):
    """The usernames on the `Authors:` line of an existing pull request description (the first such line near the top)."""
    for line in (pr_body or "").replace("\r\n", "\n").split("\n")[:12]:
        if line.startswith(_AUTHORS_PREFIX):
            return _MENTION.findall(line)
    return []


def newly_added(people, old_body):
    """The names in `people` that the Authors line of `old_body` does not mention yet (case-insensitive)."""
    have = {n.lower() for n in mentioned_authors(old_body)}
    return [p for p in people if p.lower() not in have]


def clean_name(name, username):
    """A display name that is safe in a commit trailer: no angle brackets or control characters; the username if nothing is left."""
    name = "".join(ch for ch in (name or "") if ch.isprintable() and ch not in "<>")
    name = " ".join(name.split())[:80]
    return name or username


def pr_description(name, number, sha, readme, line):
    parts = [f"Task `{name}`, submitted in #{number}. Data: https://huggingface.co/datasets/{HF_REPO}/tree/{sha}/{name}"]
    viewer = hf.viewer_browse_url(sha, name)
    if viewer:
        parts.append(f"Browse the rollouts in the viewer: {viewer}")
    if line:
        parts.append(line)
    parts.append(f"Reviewers: comment here, or on the lines of the files in this pull request. The submitter updates it by editing issue #{number} "
                 "(do not push to this branch: it is rewritten from the issue).")
    parts.append("---")
    # The description shows the whole form (the same text as tasks/<name>/README.md), so reviewers read it first.
    form_text = "\n".join(readme.split("\n")[3:]).encode("utf-8")[:MAX_BODY_BYTES].decode("utf-8", errors="ignore")
    return "\n\n".join(parts) + "\n\n" + form_text + f"\n\nCloses #{number}\n"


def commit_message(name, number, sha, coauthors):
    """coauthors: [(username, display name or None, numeric id)]. The trailers come last, after a blank line."""
    msg = f"Task {name} from #{number} (HF {sha})\n"
    if coauthors:
        msg += "\n" + "".join(f"Co-authored-by: {clean_name(n, u)} <{i}+{u}@users.noreply.github.com>\n" for u, n, i in coauthors)
    return msg


def prepare(body, number, opener, out_dir, old_pr_body=None, open_pr=None):
    """Write pr_body.md, commit_message.txt and (only when an existing pull request gets new authors) announce.md into out_dir.
    -> the list of announced usernames."""
    out = Path(out_dir)
    name = (out / "name.txt").read_text().strip()
    sha = (out / "sha.txt").read_text().strip()
    if old_pr_body is not None:                    # the branch task/<name> has an open pull request: refuse if it belongs to an older issue
        found = decide.CLOSES.findall(old_pr_body)
        if not found or int(found[-1]) < number:        # first come, first served: only an older issue's pull request blocks the name
            who = f"issue #{int(found[-1])}" if found else "another issue"
            raise review.Refusal(f"The review branch `task/{name}` already has an open pull request{f' #{open_pr}' if open_pr else ''} for {who}. "
                                 "Two submissions cannot use the same task name: one of them has to pick another name (edit the issue).")
    readme = (out / "tasks" / name / "README.md").read_text(encoding="utf-8")
    entries = [(u, n) for u, n in form.author_entries(form.parse(body).get("Authors", "")) if github.user_exists(u) is not False]
    authors = [u for u, _ in entries]
    opener = opener.strip() if form.valid_username(opener.strip()) else None
    (out / "pr_body.md").write_text(pr_description(name, number, sha, readme, authors_line(authors, opener)), encoding="utf-8")
    coauthors = []
    for u, n in entries:
        uid = github.user_id(u)
        if uid is not None:
            coauthors.append((u, n, uid))
    (out / "commit_message.txt").write_text(commit_message(name, number, sha, coauthors), encoding="utf-8")
    announce = out / "announce.md"
    announce.unlink(missing_ok=True)
    added = []
    if old_pr_body is not None:
        added = newly_added(authors + ([opener] if opener and opener.lower() not in [a.lower() for a in authors] else []), old_pr_body)
        if added:
            announce.write_text("Added as author(s): " + " ".join("@" + a for a in added) + "\n", encoding="utf-8")
    return added


def cmd_review_pr_text(args):
    body = Path(args.issue_body).read_text(encoding="utf-8", errors="replace")
    old = None
    if args.old_pr_body:
        old = Path(args.old_pr_body).read_text(encoding="utf-8", errors="replace")
    try:
        added = prepare(body, args.issue_number, args.opener or "", args.out_dir, old, args.open_pr)
    except review.Refusal as e:
        (Path(args.out_dir) / "refusal.md").write_text(str(e) + "\n", encoding="utf-8")
        print(f"review-pr-text: refused: {e}", file=sys.stderr)
        return review.RC_REFUSED
    except (OSError, ValueError) as e:
        print(f"review-pr-text: {e}", file=sys.stderr)
        return 1
    print(f"review-pr-text: written to {args.out_dir}" + (f"; new authors: {', '.join(added)}" if added else ""))
    return 0
