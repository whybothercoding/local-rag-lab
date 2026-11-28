"""The shipped knowledge base is what a first-time user asks about; it must not drift from the project."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "knowledge_base"


def test_it_ships_documents_for_everyone_and_for_admins_only():
    assert len(list((KB / "everyone").glob("*.md"))) >= 4
    assert list((KB / "admins").glob("*.md"))
    assert sorted(p.name for p in KB.iterdir() if not p.name.startswith(".")) == ["admins", "everyone"]


def test_every_make_target_it_names_exists():
    phony = set((ROOT / "Makefile").read_text().split(".PHONY:")[1].split("\n")[0].split())
    named = set()
    for doc in KB.rglob("*.md"):
        named |= set(re.findall(r"`make ([a-z][a-z-]*)", doc.read_text()))
    assert named, "the knowledge base should document commands"
    assert named <= phony, sorted(named - phony)
