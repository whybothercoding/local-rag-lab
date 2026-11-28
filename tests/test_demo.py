"""`make demo` adds the invented bike shop in folders of its own and takes out only what it put there."""
import shutil
import subprocess
from pathlib import Path

import pytest

from rag_lab.config import ROOT, settings
from rag_lab.ops import demo

SOURCE = ROOT / "eval" / "business" / "corpus"


def _files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


@pytest.fixture
def knowledge(tmp_path, monkeypatch):
    """A knowledge base as a fresh clone has it: the help files only."""
    root = tmp_path / "kb"
    for name in demo.HELP_FILES:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"# {name}\n\nHelp about this system.\n", encoding="utf-8")
    monkeypatch.setattr(settings, "knowledge_base_dir", str(root))
    return root


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_the_help_files_the_demo_expects_are_exactly_the_shipped_ones():
    """A help file added without listing it here would make `make demo` refuse as if it were the user's own."""
    tracked = subprocess.run(["git", "ls-files", "knowledge_base"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert sorted(f"knowledge_base/{name}" for name in demo.HELP_FILES) == sorted(tracked.stdout.split())


def test_every_demo_file_lands_under_a_demo_folder_with_its_clearance_kept(knowledge):
    assert demo.add() == len(_files(SOURCE))
    added = [f for f in _files(knowledge) if f not in (*demo.HELP_FILES, demo.RECORD)]
    assert sorted(added) == sorted(f"{top}/demo/{rest}" for top, rest in (f.split("/", 1) for f in _files(SOURCE)))
    assert demo.add() == len(_files(SOURCE)), "running it again is harmless"


@pytest.mark.parametrize("own", ["everyone/our_prices.md", "admins/pay/2026.xlsx", "loose.txt"])
def test_invented_documents_are_never_mixed_with_real_ones(knowledge, own):
    (knowledge / own).parent.mkdir(parents=True, exist_ok=True)
    (knowledge / own).write_text("ours", encoding="utf-8")
    with pytest.raises(demo.DemoError, match="your own"):
        demo.add()
    assert not (knowledge / "everyone" / "demo").exists()


def test_removal_returns_to_how_it_was(knowledge):
    before = _files(knowledge)
    demo.add()
    (knowledge / "everyone" / "demo" / ".DS_Store").write_bytes(b"finder")
    removed, kept = demo.remove()
    assert removed == len(_files(SOURCE)) and kept == []
    assert _files(knowledge) == before
    assert not (knowledge / "everyone" / "demo").exists() and not (knowledge / "admins" / "demo").exists()


def test_removal_keeps_what_you_changed_or_added(knowledge):
    demo.add()
    edited = knowledge / "everyone" / "demo" / "closing.md"
    edited.write_text("my own wording", encoding="utf-8")
    mine = knowledge / "everyone" / "demo" / "mine.md"
    mine.write_text("mine", encoding="utf-8")
    removed, kept = demo.remove()
    assert removed == len(_files(SOURCE)) - 1
    assert sorted(kept) == ["everyone/demo/closing.md", "everyone/demo/mine.md"]
    assert edited.read_text(encoding="utf-8") == "my own wording" and mine.exists()
    mine.unlink()
    with pytest.raises(demo.DemoError, match="changed"):
        demo.add()  # never overwritten


def test_the_command_signs_an_administrator_in_before_touching_anything(knowledge, monkeypatch):
    with pytest.raises(SystemExit):
        demo.main(["add"])
    monkeypatch.setattr("getpass.getpass", lambda *a, **k: "wrong-password-value")
    with pytest.raises(SystemExit):
        demo.main(["add", "--as", "dave"])
    assert not (knowledge / "everyone" / "demo").exists()


def test_the_command_indexes_what_it_changed(knowledge, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(demo, "authenticate_admin", lambda name: name)
    assert demo.main(["add", "--as", "alice"]) == 0
    from rag_lab.storage.workspace_manager import get_stats

    assert get_stats()["files"] == len(_files(SOURCE)) + len(demo.HELP_FILES)
    assert demo.main(["remove", "--as", "alice"]) == 0
    assert get_stats()["files"] == len(demo.HELP_FILES)
    assert "removed" in capsys.readouterr().out.lower()


def _newer_corpus(tmp_path, monkeypatch) -> Path:
    """A copy of the corpus standing in for a later version of the project, installed first as it is."""
    source = tmp_path / "corpus"
    shutil.copytree(SOURCE, source)
    monkeypatch.setattr(demo, "SOURCE", source)
    return source


def test_files_changed_or_dropped_by_an_update_are_still_removed(knowledge, tmp_path, monkeypatch):
    source = _newer_corpus(tmp_path, monkeypatch)
    before = _files(knowledge)
    count = demo.add()
    (source / "everyone" / "closing.md").write_text("A later wording.", encoding="utf-8")
    (source / "everyone" / "opening.md").unlink()
    assert demo.remove() == (count, [])
    assert _files(knowledge) == before, "nothing of the demo, its record included, is left"


def test_adding_again_after_an_update_replaces_the_old_copies(knowledge, tmp_path, monkeypatch):
    source = _newer_corpus(tmp_path, monkeypatch)
    count = demo.add()
    (source / "everyone" / "closing.md").write_text("A later wording.", encoding="utf-8")
    (source / "everyone" / "opening.md").unlink()
    assert demo.add() == count - 1
    assert (knowledge / "everyone" / "demo" / "closing.md").read_text(encoding="utf-8") == "A later wording."
    assert not (knowledge / "everyone" / "demo" / "opening.md").exists()


def test_the_record_never_leads_removal_outside_the_demo_folders(knowledge):
    import hashlib
    import json

    demo.add()
    own = knowledge / "everyone" / "overview.md"
    record = knowledge / demo.RECORD
    entries = json.loads(record.read_text(encoding="utf-8"))
    entries["everyone/overview.md"] = hashlib.sha256(own.read_bytes()).hexdigest()
    entries["everyone/demo/../overview.md"] = entries["everyone/overview.md"]
    record.write_text(json.dumps(entries), encoding="utf-8")
    demo.remove()
    assert own.exists()


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_git_takes_the_help_files_and_nothing_else_in_the_knowledge_base():
    ours = ["everyone/real_prices.xlsx", "admins/salaries.md", "everyone/sub/overview.md", "loose.txt",
            "everyone/demo/closing.md", "admins/demo/salaries.md", ".demo.json"]
    names = [f"knowledge_base/{n}" for n in [*ours, *demo.HELP_FILES]]
    done = subprocess.run(["git", "check-ignore", "--no-index", *names], cwd=ROOT, capture_output=True, text=True)
    assert sorted(done.stdout.split()) == sorted(f"knowledge_base/{n}" for n in ours)
