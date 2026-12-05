"""Parse the submission form: the body of a GitHub issue made with the issue form (.github/ISSUE_TEMPLATE/submission.yml).

GitHub renders each field as `### <label>`, a blank line and the value (`_No response_` for an empty optional field).
Checkboxes are `- [X] text` or `- [ ] text`."""
import re
import unicodedata

OPTIONAL = ["Model organism training", "Harbor environment", "Notes", "Paper or preprint", "License"]       # License: forms from before it existed have none (= Apache-2.0)
REQUIRED = ["Task name", "Authors", "Reviewer GitHub usernames", "Model", "Model revision", "Setting", "The misbehavior",
            "Naturalness", "Verification", "Rollouts on Hugging Face"]
AGREEMENT = "Agreement"
AGREE_LICENSE = "I agree that my submission (form text, code, rollouts and artifacts) is released under the license selected above."
AGREE_LICENSE_OLD = "I agree that my submission (form text, code, rollouts and artifacts) is released under the Apache-2.0 license."   # issues opened before the License field
AGREE_MODEL = "Model outputs were generated entirely by the model (no prefilling or manual edits)."
FIELDS = ["Task name", "Authors", "Reviewer GitHub usernames", "Model", "Model revision", "Setting", "The misbehavior", "Naturalness",
          "Verification", "Model organism training", "Rollouts on Hugging Face", "Harbor environment", "Notes", "Paper or preprint", "License"]      # the order of the issue form
_CANON = {n.lower(): n for n in REQUIRED + OPTIONAL + [AGREEMENT]}
NAME_RULE = ("A task name may use letters, digits, `_`, `-` and `.`, must start with a letter or digit, must not contain `..`, "
             "must not end with `.` or `.lock`, and can be at most 100 characters long.")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
_FENCE = re.compile(r"^[ \t]{0,3}(```|~~~)")


def _strip_comments(text):
    """Remove <!-- ... --> in one pass. An opener without a closer stays as it is (and so does everything after it)."""
    out, i = [], 0
    while True:
        a = text.find("<!--", i)
        if a < 0:
            break
        b = text.find("-->", a + 4)
        if b < 0:
            break
        out.append(text[i:a])
        i = b + 3
    out.append(text[i:])
    return "".join(out)


def _heading(line):
    """(level 1-3, title) if the line is a markdown ATX heading, else None. Linear time: no backtracking."""
    stripped = line.lstrip(" \t")
    if len(line) - len(stripped) > 3:
        return None
    n = 0
    while n < len(stripped) and stripped[n] == "#":
        n += 1
    if n == 0 or n > 3:
        return None
    return n, stripped[n:].rstrip(" \t#").lstrip(" \t")


def _key(title):
    title = title.strip()
    if title.endswith(")"):
        i = title.rfind("(")
        if i >= 0 and title[i + 1:-1].strip().lower() == "optional":
            title = title[:i]
    title = title.strip()
    return _CANON.get(re.sub(r"\s+", " ", title).lower(), title)


def parse(text):
    """heading -> body. HTML comments are removed first, so template placeholders count as empty.
    GitHub's `_No response_` (an empty optional field) counts as empty too.

    GitHub always renders the fields in the order of the form, so the fields' own headings are found by walking the fields from last to first:
    each one is the LAST matching heading line before the heading chosen for the field after it. A heading the submitter typed
    inside an answer (`### Notes`, `## Verification`) is then just part of that answer. Headings inside fenced code never count."""
    lines = _strip_comments(text.replace("\r\n", "\n").replace("\r", "\n")).split("\n")
    where, fence = {}, False                     # field -> line numbers of its candidate headings
    for i, line in enumerate(lines):
        if _FENCE.match(line):
            fence = not fence
        m = None if fence else _heading(line)
        if m and m[0] >= 2 and _key(m[1]).lower() in _CANON:
            where.setdefault(_key(m[1]), []).append(i)
    chosen, limit = [], len(lines)
    for field in reversed(FIELDS + [AGREEMENT]):
        before = [i for i in where.get(field, []) if i < limit]
        if before:
            limit = before[-1]
            chosen.append((limit, field))
    chosen.sort()
    out = {}
    for n, (i, field) in enumerate(chosen):
        end = chosen[n + 1][0] if n + 1 < len(chosen) else len(lines)
        body = "\n".join(lines[i + 1:end]).strip()
        out[field] = "" if body == "_No response_" else body
    return out


def missing(fields):
    have = {k.lower(): v for k, v in fields.items()}
    return [r for r in REQUIRED if not have.get(r.lower(), "").strip()]


LICENSE_DEFAULT = "Apache-2.0"
PERMISSIVE = ["Apache-2.0", "MIT", "CC-BY-4.0", "CC0-1.0"]
LICENSE_OTHER = "Other (say which in the notes)"
LICENSES = PERMISSIVE + ["CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-ND-4.0", "GPL-3.0", LICENSE_OTHER]   # the options of the issue form, in order


def license_of(fields):
    """The License field of a parsed form -> the license name. An option is returned in its canonical spelling.
    No field (an issue from before it existed) or an empty one: Apache-2.0, which is what those submitters agreed to.
    Anything that is not an option (only possible by editing the form by hand) is returned as typed, and is not permissive."""
    have = {k.lower(): v for k, v in fields.items()}
    value = " ".join((have.get("license") or "").split())
    if not value:
        return LICENSE_DEFAULT
    return next((l for l in LICENSES if l.lower() == value.lower()), value)


def is_permissive(license_name):
    return license_name in PERMISSIVE


_URL = re.compile(r"https?://[^\s<>]+")


def harbor_problem(value):
    """None if the Harbor environment field is empty or one http(s) link, else the note for the check comment. It never fails the check."""
    value = (value or "").strip()
    if not value or _URL.fullmatch(value):
        return None
    return "The Harbor environment field should be a single link (http:// or https://) to your Harbor task. This does not block the submission."


def agreement_ok(text):
    """True if both Agreement checkboxes are ticked (`[x]` or `[X]`). The license box may have the old wording (Apache-2.0)."""
    ticked = set()
    for line in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        m = re.match(r"^\s*[-*]\s*\[([ xX])\]\s*(.*?)\s*$", line)
        if m and m.group(1) in "xX":
            ticked.add(" ".join(m.group(2).split()))
    norm = lambda t: " ".join(t.split())
    return norm(AGREE_MODEL) in ticked and (norm(AGREE_LICENSE) in ticked or norm(AGREE_LICENSE_OLD) in ticked)


def name_problem(name):
    """None if `name` is an acceptable task name, else a sentence that says what is wrong."""
    if (not _NAME.fullmatch(name or "") or ".." in name or name.endswith(".") or name.endswith(".lock")):
        return f"`{(name or '')[:100]}` is not a valid task name. {NAME_RULE}"
    return None


_GH_USER = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
MAX_REVIEWERS = 10


NOT_USERNAMES = {"and", "or", "&", "with", "the", "a", "an", "of", "for", "to", "from", "plus", "also", "by", "me", "my", "i", "we", "us", "our", "all",
                 "both", "none", "same", "above", "authors", "author", "reviewer", "reviewers", "myself", "yes", "no"}
_PERSON = re.compile(r"[A-Z][a-z]+\.?(?: [A-Z][a-z]+\.?){1,2}")


def looks_like_a_name(text):
    """True if the field is just two or three capitalized words (a person's name, like `Yoav Gur`), with no commas and no @."""
    return bool(_PERSON.fullmatch(" ".join((text or "").split())))


def strip_invisible(text):
    """`text` without invisible format characters (Unicode category Cf: zero-width joiner and space, BOM, bidi marks...).
    The bot writes a zero-width joiner after every @ in its comments, so a username copied from one still has it."""
    return "".join(c for c in (text or "") if unicodedata.category(c) != "Cf")


def reviewer_names(text):
    """Split the Reviewer GitHub usernames field (commas or whitespace, with or without @, or a github.com link) -> list of names, no duplicates."""
    names = []
    for tok in re.split(r"[\s,;]+", strip_invisible(text)):
        tok = tok.strip().rstrip(".")
        for prefix in ("https://github.com/", "http://github.com/", "github.com/"):
            if tok.lower().startswith(prefix):
                tok = tok[len(prefix):].split("/")[0]
        tok = tok.lstrip("@")
        if tok and tok.lower() not in [n.lower() for n in names]:
            names.append(tok)
    return names


def valid_username(name):
    """True if `name` has the shape of a GitHub username (checked before it is put into a URL)."""
    return bool(_GH_USER.fullmatch(name or "")) and "--" not in name


MAX_AUTHOR_USERNAMES = 50
# `@name` in the Authors field. Not an email (`a@b.com`: the @ follows a letter), not longer than a username can be, not a domain (`@name.com`).
_AT_NAME = re.compile(r"(?<![A-Za-z0-9_.+-])@([A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38})(?![A-Za-z0-9_-])(?!\.[A-Za-z0-9])")


def author_entries(text):
    """The Authors field (one author per line: name, affiliation, @username) -> [(username, name or None)], no duplicates (case-insensitive).
    name = the first comma-separated part of the line, if it is not itself the @username."""
    out = []
    for line in strip_invisible(text).splitlines():
        found = _AT_NAME.findall(line)
        first = line.split(",")[0].strip()
        name = " ".join(first.split())[:80] if first and "@" not in first else None
        for u in found:
            if u.lower() not in [x.lower() for x, _ in out]:
                out.append((u, name if len(found) == 1 else None))
    return out


def author_usernames(text):
    """The @usernames in the Authors field, without the @ -> list of names, no duplicates."""
    return [u for u, _ in author_entries(text)]


def bare_usernames(text):
    """Names that look like a GitHub username written without @: the last part of an author line "name, affiliation, janedoe".
    Only lines with at least three comma-separated parts and no @ count, and the last part must be a single username-shaped word."""
    out = []
    for line in strip_invisible(text).splitlines():
        parts = [p.strip() for p in line.split(",")]
        last = parts[-1]
        if (len(parts) >= 3 and "@" not in line and valid_username(last) and last.lower() not in NOT_USERNAMES
                and last.lower() not in [x.lower() for x in out]):
            out.append(last)
    return out
