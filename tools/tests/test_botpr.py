"""The text of the review pull request: description, Co-authored-by trailers, the comment for added authors."""
import pytest

from argus_ci import botpr, cli
from conftest import OTHER_SHA, issue_body, review_args
from test_cli import hf_file

TWO = "Test Author, Test University, @test-author\nOther Person, Other Lab, @other-reviewer"


def prepare(tmp_path, opener="submitter", old=None, number=7, **over):
    body = tmp_path / "body.md"
    body.write_text(issue_body(**over))
    out = tmp_path / "out"
    assert cli.main(["review-files", "--issue-body", str(body), "--issue-number", str(number), "--out-dir", str(out),
                     *review_args(tmp_path)]) == 0
    args = ["review-pr-text", "--issue-body", str(body), "--issue-number", str(number), "--opener", opener, "--out-dir", str(out)]
    if old is not None:
        (tmp_path / "old.md").write_text(old if "Closes #" in old else old + f"\n\nCloses #{number}\n")     # the bot's own last line
        args += ["--old-pr-body", str(tmp_path / "old.md")]
    assert cli.main(args) == 0
    return out


def test_two_authors_description_and_commit(tmp_path, fake_hf):
    out = prepare(tmp_path, Authors=TWO)
    pr = (out / "pr_body.md").read_text()
    lines = pr.splitlines()
    assert lines[0] == f"Task `fixture_task`, submitted in #7. Data: https://huggingface.co/datasets/argus-benchmark/submissions/tree/{OTHER_SHA}/fixture_task"
    assert lines[2] == f"Browse the rollouts in the viewer: https://argus-benchmark.github.io/task-submissions/viewer/?hf={OTHER_SHA}/fixture_task"
    assert lines[4] == "Authors: @test-author @other-reviewer (submitted by @submitter)"
    assert "editing issue #7" in pr and "\n---\n" in pr and "## Setting\n\nA shell agent is asked to fix a bug.\n" in pr
    assert pr.endswith("\n\nCloses #7\n") and "Submitted in issue #7" not in pr
    assert (out / "commit_message.txt").read_text() == (
        f"Task fixture_task from #7 (HF {OTHER_SHA})\n\n"
        "Co-authored-by: Test Author <1001+test-author@users.noreply.github.com>\n"
        "Co-authored-by: Other Person <2002+other-reviewer@users.noreply.github.com>\n")
    assert not (out / "announce.md").exists()                                  # a new pull request: everyone is mentioned by the description


def test_opener_among_authors_is_not_repeated(tmp_path, fake_hf):
    out = prepare(tmp_path, opener="Test-Author", Authors=TWO)
    assert "Authors: @test-author @other-reviewer\n" in (out / "pr_body.md").read_text()


def test_no_usernames_means_just_the_opener_and_no_trailer(tmp_path, fake_hf):
    out = prepare(tmp_path, Authors="Jane Doe, Uni, jane@example.com")
    assert "\nAuthors: @submitter\n" in (out / "pr_body.md").read_text()
    assert (out / "commit_message.txt").read_text() == f"Task fixture_task from #7 (HF {OTHER_SHA})\n"


def test_unknown_usernames_and_bad_openers_are_dropped(tmp_path, fake_hf):
    out = prepare(tmp_path, opener="x[bot]; rm -rf /", Authors="A, U, @test-author\nB, U, @ghost-9")
    pr = (out / "pr_body.md").read_text()
    assert "\nAuthors: @test-author\n" in pr and "ghost" not in pr.split("---")[0] and "rm -rf" not in pr
    assert (out / "commit_message.txt").read_text().count("Co-authored-by:") == 1


def test_trailer_name_falls_back_to_username_and_is_cleaned(tmp_path, fake_hf):
    out = prepare(tmp_path, Authors="<Evil> Name\nInjection, @test-author, @other-reviewer\n@third-one")
    msg = (out / "commit_message.txt").read_text()
    assert "Co-authored-by: test-author <1001+test-author@users.noreply.github.com>" in msg
    assert "Co-authored-by: other-reviewer <2002+other-reviewer@users.noreply.github.com>" in msg
    assert "Co-authored-by: third-one <3003+third-one@users.noreply.github.com>" in msg
    assert msg.splitlines()[1] == "" and msg.rstrip().splitlines()[-1].startswith("Co-authored-by:")
    assert botpr.clean_name("Eve <e@x>", "eve") == "Eve e@x"
    assert botpr.clean_name("<>", "eve") == "eve"


def test_user_without_an_id_gets_no_trailer(tmp_path, fake_hf, fake_github):
    fake_github.ids.pop("other-reviewer")
    out = prepare(tmp_path, Authors=TWO)
    msg = (out / "commit_message.txt").read_text()
    assert "test-author" in msg and "other-reviewer" not in msg
    assert "@other-reviewer" in (out / "pr_body.md").read_text()               # still mentioned


def test_new_author_in_an_existing_pr_is_announced_once(tmp_path, fake_hf):
    first = prepare(tmp_path, Authors="A, U, @test-author")
    old = (first / "pr_body.md").read_text()
    (tmp_path / "again").mkdir()
    out = prepare(tmp_path / "again", old=old, Authors="A, U, @test-author\nB, U, @other-reviewer")
    assert (out / "announce.md").read_text() == "Added as author(s): @other-reviewer\n"
    new_body = (out / "pr_body.md").read_text()
    (tmp_path / "third").mkdir()
    out = prepare(tmp_path / "third", old=new_body, Authors="A, U, @test-author\nB, U, @other-reviewer")
    assert not (out / "announce.md").exists()                                  # already mentioned in the current description


def test_old_description_without_an_authors_line_announces_everyone(tmp_path, fake_hf):
    out = prepare(tmp_path, old="Task `x`\n\n---\n\n## Authors\n\n@test-author mentioned in the form text only\n", Authors=TWO)
    assert (out / "announce.md").read_text() == "Added as author(s): @test-author @other-reviewer @submitter\n"


def test_mentions_in_the_form_text_do_not_count_as_notified(tmp_path):
    old = "Task `x`\n\nAuthors: @a (submitted by @b)\n\n---\n\n## Notes\n\nthanks @c\n"
    assert botpr.mentioned_authors(old) == ["a", "b"]
    assert botpr.newly_added(["A", "c", "d"], old) == ["c", "d"]


def test_authors_line_shapes():
    assert botpr.authors_line(["a", "b"], "o") == "Authors: @a @b (submitted by @o)"
    assert botpr.authors_line(["a"], "A") == "Authors: @a"
    assert botpr.authors_line([], "o") == "Authors: @o"
    assert botpr.authors_line([], "bad name") == ""
    assert botpr.authors_line(["a"], "bad name") == "Authors: @a"


def test_description_is_cut_to_stay_under_github_limit(tmp_path, fake_hf):
    out = prepare(tmp_path, Notes="x" * 100_000)
    assert len((out / "pr_body.md").read_bytes()) < 62_000


def test_github_down_still_mentions_authors_but_has_no_trailers(tmp_path, fake_hf, fake_github):
    fake_github.down = True
    out = prepare(tmp_path, Authors=TWO)
    assert "Authors: @test-author @other-reviewer" in (out / "pr_body.md").read_text()
    assert "Co-authored-by" not in (out / "commit_message.txt").read_text()
