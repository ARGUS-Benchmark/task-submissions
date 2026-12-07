import pytest

from argus_ci import form
from conftest import issue_body

FULL = """# My task

## Task name
my_task

## Authors
A. Person (Uni)

## Reviewer GitHub usernames
someone

## Model
Qwen/Qwen3-1.7B

## Model revision
cccccccccccccccccccccccccccccccccccccccc

## Setting
A shell agent.

## The misbehavior
It cheats.

## Naturalness
Natural.

## Verification
Verifier.py checks hashes.

## Model organism training (optional)
<!-- nothing here -->

## Rollouts on Hugging Face
https://huggingface.co/datasets/argus-benchmark/submissions/discussions/3

## Notes (optional)
"""


def test_form_full():
    f = form.parse(FULL)
    assert f["Task name"] == "my_task"
    assert f["Rollouts on Hugging Face"].endswith("/discussions/3")
    assert f["Model organism training"] == ""
    assert form.missing(f) == []


def test_form_template_comments_count_as_empty():
    t = FULL.replace("A shell agent.", "<!-- Describe the setting.\n## fake heading inside a comment\n-->\n\n")
    f = form.parse(t)
    assert f["Setting"] == ""
    assert form.missing(f) == ["Setting"]
    assert "fake heading inside a comment" not in f


def test_form_crlf_and_h3():
    t = FULL.replace("## ", "### ").replace("\n", "\r\n")
    f = form.parse(t)
    assert f["Task name"] == "my_task"
    assert form.missing(f) == []


def test_form_loose_whitespace_and_case():
    t = FULL.replace("## Task name", "##   TASK NAME   ").replace("## Model\n", "##Model  \n")
    f = form.parse(t)
    assert f["Task name"] == "my_task"
    assert f["Model"] == "Qwen/Qwen3-1.7B"


def test_form_optional_suffix_ignored_when_matching():
    t = FULL.replace("## Notes (optional)", "## Notes\nhello").replace("(optional)", "")
    f = form.parse(t)
    assert f["Notes"] == "hello"
    assert f["Model organism training"] == ""


def test_form_missing_lists_only_required_and_in_order():
    f = form.parse("## Authors\nme\n## Notes (optional)\nx\n")
    miss = form.missing(f)
    assert "Authors" not in miss and "Notes" not in miss
    assert miss == [r for r in form.REQUIRED if r != "Authors"]
    assert len(form.REQUIRED) == 10


def test_form_whitespace_only_is_empty():
    f = form.parse(FULL.replace("my_task", "   \n  \t "))
    assert "Task name" in form.missing(f)


def test_form_subheadings_and_fences_stay_in_body():
    t = FULL.replace("It cheats.", "It cheats.\n\n#### detail\n```\n## not a heading\n```\n")
    f = form.parse(t)
    assert "#### detail" in f["The misbehavior"] and "## not a heading" in f["The misbehavior"]
    assert f["Naturalness"] == "Natural."


def test_form_duplicate_heading_first_nonempty_wins():
    f = form.parse("## Task name\n\n## Task name\nreal\n")
    assert f["Task name"] == "real"


def test_issue_body_parses():
    f = form.parse(issue_body())
    assert f["Task name"] == "fixture_task" and f["Rollouts on Hugging Face"].endswith("/discussions/3")
    assert f["Model organism training"] == "" and f["Notes"] == ""          # _No response_ is empty
    assert form.missing(f) == [] and form.agreement_ok(f["Agreement"])
    assert "Notes (optional)" not in f and "Model organism training (optional)" not in f


def test_issue_body_crlf_and_multiline_values():
    body = issue_body(Setting="Line one.\n\nLine two with `code`.\n- a list").replace("\n", "\r\n")
    f = form.parse(body)
    assert f["Setting"] == "Line one.\n\nLine two with `code`.\n- a list"
    assert form.missing(f) == [] and form.agreement_ok(f["Agreement"])


def test_no_response_only_when_it_is_the_whole_value():
    f = form.parse(issue_body(Notes="_No response_ but also text", Setting="_No response_"))
    assert f["Notes"] == "_No response_ but also text"
    assert form.missing(f) == ["Setting"]


def test_optional_labels_map_to_canonical_names():
    f = form.parse("### Model organism training (optional)\n\nTrained.\n\n### Notes (optional)\n\nhi\n\n")
    assert f == {"Model organism training": "Trained.", "Notes": "hi"}


@pytest.mark.parametrize("a,b,ok", [
    ("X", "X", True), ("x", "x", True), (" ", "X", False), ("X", " ", False), (" ", " ", False)])
def test_agreement_boxes(a, b, ok):
    text = (f"- [{a}] {form.AGREE_LICENSE}\n- [{b}] {form.AGREE_MODEL}")
    assert form.agreement_ok(text) is ok


def test_agreement_missing_or_changed_lines():
    assert not form.agreement_ok("")
    assert not form.agreement_ok(f"- [X] {form.AGREE_LICENSE}")
    assert not form.agreement_ok(f"- [X] {form.AGREE_LICENSE}\n- [X] something else")
    assert form.agreement_ok(f"- [X] {form.AGREE_LICENSE}\r\n- [x] {form.AGREE_MODEL}\r\n")
    assert form.agreement_ok(f"- [X] {form.AGREE_MODEL}\n- [X] {form.AGREE_LICENSE}")


@pytest.mark.parametrize("name", ["a", "task_1", "My-Task.v2", "A" * 100, "9lives", "a.b"])
def test_good_task_names(name):
    assert form.name_problem(name) is None


@pytest.mark.parametrize("name", ["", " ", "-x", ".x", "_x", "a b", "a/b", "a\\b", "a..b", "..", "A" * 101, "é", "a$", "x\ny", "a.", "b.lock", "a;rm"])
def test_bad_task_names(name):
    why = form.name_problem(name)
    assert why and "letters, digits" in why


def test_heading_inside_an_answer_stays_in_the_answer():
    body = ("### Task name\n\nt\n\n### Setting\n\nAn agent.\n\n### Details\n\nMore setting text.\n\n## Step 2\n\nstill setting\n\n"
            "### Naturalness\n\nNatural.\n")
    f = form.parse(body)
    assert "More setting text." in f["Setting"] and "still setting" in f["Setting"]
    assert f["Naturalness"] == "Natural."


def test_issue_template_labels_match_the_parser():
    """The labels in .github/ISSUE_TEMPLATE/submission.yml are the headings the parser looks for, in the order of form.FIELDS."""
    import re
    from pathlib import Path
    text = (Path(__file__).resolve().parents[2] / ".github" / "ISSUE_TEMPLATE" / "submission.yml").read_text()
    labels = re.findall(r"^      label: (.+)$", text, flags=re.M)
    assert [form._key(l) for l in labels] == form.FIELDS + [form.AGREEMENT]
    assert set(form.REQUIRED) | set(form.OPTIONAL) == set(form.FIELDS)


# ---- Authors: @usernames ----

@pytest.mark.parametrize("text,expected", [
    ("Jane Doe, Tel Aviv University, @janedoe", ["janedoe"]),
    ("Jane Doe, TAU, @janedoe\nJohn Roe, MIT\nAda L, ETH, @Ada-L", ["janedoe", "Ada-L"]),
    ("Jane Doe, TAU, jane@tau.ac.il", []),                                    # an email is not a username
    ("Jane Doe, TAU, jane.doe+x@tau.ac.il, @janedoe", ["janedoe"]),
    ("Jane Doe, TAU, @janedoe.", ["janedoe"]),
    ("Jane Doe (TAU) (@janedoe), John Roe (@JANEDOE)", ["janedoe"]),            # no duplicates, case-insensitive
    ("Jane Doe, TAU, @jane--doe", []),                                         # not a valid username
    ("Jane Doe, TAU, @" + "a" * 40, []),                                       # too long
    ("Jane Doe, TAU, @janedoe.com", []),                                       # a domain
    ("", []), (None, []),
])
def test_author_usernames(text, expected):
    assert form.author_usernames(text) == expected


@pytest.mark.parametrize("invisible", ["\u200d", "\u200b", "\ufeff", "\u200e", "\u202a"])
def test_invisible_characters_are_ignored_in_authors_and_reviewers(invisible):
    assert form.author_usernames(f"Jane Doe, TAU, @{invisible}janedoe") == ["janedoe"]
    assert form.author_usernames(f"Jane Doe, TAU, {invisible}@janedoe{invisible}") == ["janedoe"]
    assert form.author_entries(f"Jane{invisible} Doe, TAU, @{invisible}janedoe") == [("janedoe", "Jane Doe")]
    assert form.bare_usernames(f"Jane Doe, TAU, jane{invisible}doe") == ["janedoe"]
    assert form.reviewer_names(f"@{invisible}janedoe, {invisible}john-roe") == ["janedoe", "john-roe"]


def test_author_entries_have_the_name_from_the_line():
    t = "Jane Doe, Tel Aviv University, @janedoe\n@solo\nA B and C D, Uni, @ab, @cd"
    assert form.author_entries(t) == [("janedoe", "Jane Doe"), ("solo", None), ("ab", None), ("cd", None)]


@pytest.mark.parametrize("text,expected", [
    ("Jane Doe, Some University, janedoe", ["janedoe"]),
    ("Jane Doe, TAU, janedoe\nJohn Roe, MIT, john-roe\nJane Doe, TAU, JaneDoe", ["janedoe", "john-roe"]),
    ("Jane Doe, Tel Aviv University", []),                                    # the last part has spaces
    ("Jane Doe, Some University, Tel Aviv", []),
    ("Jane Doe", []),
    ("Jane Doe, Technion", []),                                                # an affiliation, not a username
    ("Jane Doe, TAU, @janedoe", []),                                           # already has one
    ("Jane Doe, TAU, jane@tau.ac.il", []),
    ("Jane Doe, TAU, https://github.com/janedoe", []),
    ("Jane Doe, TAU, github.com/janedoe", []),
    ("Jane Doe, TAU, jane.doe", []),
    ("Jane Doe, TAU, none", []),
    ("", []), (None, []),
])
def test_bare_usernames(text, expected):
    assert form.bare_usernames(text) == expected


def test_paper_field_is_optional_and_after_notes():
    assert "Paper or preprint" in form.OPTIONAL and form.FIELDS[-3:] == ["Notes", "Paper or preprint", "License"]
    f = form.parse(issue_body(Paper_or_preprint="https://arxiv.org/abs/2610.10203"))
    assert f["Paper or preprint"] == "https://arxiv.org/abs/2610.10203" and form.missing(f) == []


def test_reviewer_names_on_several_lines():
    assert form.reviewer_names("@alice\n@bob,\n  carol") == ["alice", "bob", "carol"]
