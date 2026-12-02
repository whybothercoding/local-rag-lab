"""Tests for package layout and pyproject.toml compliance.

Verifies:
1. Valid PEP 517 / PEP 518 / PEP 621 declarative metadata in pyproject.toml.
2. Every module imports cleanly.
3. Pytest options are correctly defined in pyproject.toml without deprecation warnings.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import re
import tomllib

from rag_lab.config import ROOT


def test_pyproject_toml_structure_and_metadata():
    pyproject_path = ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), "pyproject.toml must exist in the repository root"

    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    # 1. Build system
    assert "build-system" in data
    assert data["build-system"]["build-backend"] == "setuptools.build_meta"
    assert "setuptools>=61.0" in data["build-system"]["requires"]

    # 2. Project metadata
    project = data.get("project", {})
    assert project.get("name") == "local-rag-lab"
    assert project.get("version") == "0.1.0"
    assert project.get("requires-python") == ">=3.11"
    deps = project.get("dependencies", [])
    assert len(deps) > 10
    assert any(d.startswith("langgraph-checkpoint-sqlite") for d in deps)
    assert "langgraph-checkpoint-sqlite" in (ROOT / "requirements.txt").read_text(encoding="utf-8")

    # 3. Tool configs
    assert "tool" in data
    assert "pytest" in data["tool"]
    assert "ini_options" in data["tool"]["pytest"]
    assert data["tool"]["pytest"]["ini_options"]["pythonpath"] == ["."]


def test_package_modules_import_and_ship_their_data():
    """Every module under rag_lab/ imports cleanly; the password denylist ships as package data."""
    import pkgutil

    import rag_lab

    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["tool"]["setuptools"]["packages"]["find"]["include"] == ["rag_lab*"]
    assert {"common_passwords.txt", "injection_patterns.tsv"} <= set(data["tool"]["setuptools"]["package-data"]["rag_lab.security"])
    assert "data/*.json" in data["tool"]["setuptools"]["package-data"]["rag_lab.lang"]

    names = [m.name for m in pkgutil.walk_packages(rag_lab.__path__, "rag_lab.")]
    assert len(names) >= 30
    for name in names:
        # The Streamlit page runs only inside a Streamlit session (see the root ui.py launcher).
        if name == "rag_lab.ui.streamlit_app":
            continue
        assert importlib.import_module(name) is not None


def test_no_flat_modules_are_left_at_the_repository_root():
    """Only the Streamlit launcher stays at the root; a stray copy would shadow the package module."""
    assert sorted(p.name for p in ROOT.glob("*.py")) == ["ui.py"]


def test_tool_configurations_in_pyproject():
    pyproject_path = ROOT / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    tool = data.get("tool", {})
    assert "ruff" in tool
    assert tool["ruff"]["line-length"] == 100
    assert "mypy" in tool
    assert tool["mypy"]["python_version"] == "3.11"


def test_runtime_data_defaults_resolve_to_the_repository_root(monkeypatch):
    """Moving code into rag_lab/ must not move data: keys, policy, stores, and models stay at the root.

    A default inside the package would silently create fresh keys there, so the real policy would fail
    its integrity check and existing audit and checkpoint data could not be decrypted.
    """
    import rag_lab
    from rag_lab.config import DEFAULT_SQLITE_PATH, Settings

    repo = Path(__file__).resolve().parent.parent
    assert rag_lab.ROOT == repo
    path_fields = ("index_path", "knowledge_base_dir", "audit_db_path",
                   "access_policy_path", "access_key_path", "data_key_path", "anchor_path", "backup_dir", "models_dir")
    for field in path_fields + ("db_uri",):
        monkeypatch.delenv(field.upper(), raising=False)
    # A fresh instance, never a reload: every module holds the one shared settings object.
    defaults = Settings.from_env()
    paths = {field: getattr(defaults, field) for field in path_fields}
    paths["db_uri"] = defaults.db_uri.removeprefix("sqlite:///")
    paths["DEFAULT_SQLITE_PATH"] = DEFAULT_SQLITE_PATH
    for name, raw in paths.items():
        path = Path(raw).resolve()
        assert path.is_relative_to(repo), name
        assert not path.is_relative_to(repo / "rag_lab"), f"{name} points inside the package: {path}"


def test_rag_lab_home_overrides_the_root(monkeypatch, tmp_path):
    import importlib

    import rag_lab

    monkeypatch.setenv("RAG_LAB_HOME", str(tmp_path))
    try:
        assert importlib.reload(rag_lab).ROOT == tmp_path.resolve()
    finally:
        monkeypatch.undo()
        importlib.reload(rag_lab)


def test_package_import_switches_off_the_model_hub():
    import subprocess
    import sys

    code = "import os, rag_lab; print(os.environ['HF_HUB_OFFLINE'])"
    env = {"PATH": "/usr/bin:/bin"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         cwd=Path(__file__).resolve().parent.parent)
    assert out.stdout.split() == ["1"], out.stderr


def test_password_denylist_ships_with_the_package():
    from rag_lab.security.access import _DENYLIST_PATH, _common_passwords

    assert _DENYLIST_PATH.is_file()
    assert len(_common_passwords()) >= 30  # only entries of at least MIN_PASSWORD_LENGTH matter


def test_settings_are_read_at_call_time(monkeypatch, tmp_path):
    """Overriding one settings field redirects every module that uses it; no module keeps a copy."""
    import ast

    from dataclasses import fields

    from rag_lab.config import Settings, settings
    from rag_lab.storage.vector_store import get_vector_store

    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    assert get_vector_store().describe() == f"SQLite index at {tmp_path / 'index.db'}"

    # No module may import a setting as a module constant.
    constants = {f.name.upper() for f in fields(Settings)} | {"OLLAMA_MODEL", "CHAT_MODEL"}
    for path in (Path(__file__).resolve().parent.parent / "rag_lab").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "rag_lab.config":
                stale = [a.name for a in node.names if a.name in constants]
                assert not stale, f"{path.name} imports {stale}; read settings.<field> at call time instead"


def test_requirements_lock_is_hash_pinned():
    """Verify that dependencies in requirements.lock are cryptographically pinned with SHA-256 hashes."""
    import re

    lock_path = Path(__file__).resolve().parent.parent / "requirements.lock"
    assert lock_path.is_file(), "requirements.lock must exist"
    content = lock_path.read_text(encoding="utf-8")

    pkg_matches = re.findall(r"^([a-zA-Z0-9_\-\[\]]+==[^\s\\]+)", content, re.MULTILINE)
    hash_matches = re.findall(r"--hash=sha256:[a-f0-9]{64}", content)

    assert len(pkg_matches) >= 100, f"Expected at least 100 pinned packages, found {len(pkg_matches)}"
    assert len(hash_matches) >= len(pkg_matches), "Every package must have at least one cryptographic hash"
    assert len(hash_matches) > 1000, f"Expected full multi-platform hash coverage, found {len(hash_matches)}"



def test_make_status_passes_arguments_the_command_accepts(monkeypatch):
    from rag_lab.storage import workspace_manager

    recipe = (ROOT / "Makefile").read_text(encoding="utf-8").split("\nstatus:\n", 1)[1].splitlines()[0]
    monkeypatch.setattr(workspace_manager, "print_status", lambda: 0)
    assert workspace_manager.main(recipe.split("rag_lab.storage.workspace_manager", 1)[1].split()) == 0


def test_requirements_txt_lists_every_runtime_dependency():
    wanted = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    listed = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert [d for d in wanted if d not in listed] == []


def test_ci_runs_the_oldest_and_newest_supported_python():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert all(f'"{version}"' in workflow for version in ("3.11", "3.12", "3.13", "3.14"))


def test_the_ui_listens_on_this_machine_only():
    """Colleagues connect through the TLS proxy (make lan-tls); plain HTTP never leaves the machine."""
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["address"] == "127.0.0.1"
    assert config["browser"]["gatherUsageStats"] is False
    assert config["client"]["toolbarMode"] == "minimal"
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    recipe = makefile.split("\nui:\n", 1)[1].split("\n\n", 1)[0]
    assert "0.0.0.0" not in recipe
    assert "lan-tls" in recipe, "LAN=1 says what to do instead"
    assert "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false" in recipe


def test_account_names_reach_commands_quoted():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    bare = [line for line in makefile.splitlines() if re.search(r'--as \$\((ADMIN|ACCOUNT)\)|-n \$\(or ', line)]
    assert bare == []


def test_a_shell_value_cannot_switch_the_model_hub_back_on():
    import subprocess
    import sys

    code = "import os, rag_lab; print(os.environ['HF_HUB_OFFLINE'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "0"},
                         cwd=Path(__file__).resolve().parent.parent)
    assert out.stdout.split() == ["1"], out.stderr
