"""The remaining optional services are off by default, loopback-only, validated, documented, and cannot leak into tests."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from rag_lab.config import settings

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")


def test_make_up_starts_only_the_checkpoint_database():
    assert {name for name, svc in SERVICES.items() if "profiles" not in svc} == {"postgres"}
    up = MAKEFILE.split("\nup:")[1].split("\n\n")[0]
    assert "caddy" not in up and "--profile" not in up


def test_the_optional_proxy_has_its_own_profile():
    assert SERVICES["caddy"]["profiles"] == ["caddy"]


def test_no_secret_is_written_into_compose():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "rag_password" not in text
    assert SERVICES["postgres"]["environment"]["POSTGRES_PASSWORD"].startswith("${POSTGRES_PASSWORD:?"), "no default password"


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
@pytest.mark.parametrize("profile", ["caddy"])
def test_every_profile_is_a_valid_compose_configuration(profile):
    env = {**os.environ, "POSTGRES_PASSWORD": "not-a-real-password"}
    done = subprocess.run(["docker", "compose", "--profile", profile, "config", "--quiet"], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    if done.returncode != 0 and "Cannot connect to the Docker daemon" in done.stderr:
        pytest.skip("the docker daemon is not running")
    assert done.returncode == 0, done.stderr


# --- defaults and isolation ----------------------------------------------------------------------------------------

def test_every_option_is_off_by_default():
    assert settings.cache_backend == "sqlite"
    assert settings.llm_provider == "deterministic", "tests run on the in-process synthesizer"
    assert not settings.cache_db_uri


def test_the_eval_redirect_cannot_be_hijacked_by_an_env_file():
    source = (ROOT / "rag_lab" / "ops" / "eval.py").read_text(encoding="utf-8")
    assert 'os.environ["CACHE_BACKEND"] = "sqlite"' in source and 'os.environ["CACHE_DB_URI"] = ""' in source


# --- documentation does not drift from the code ------------------------------------------------------------------------------

SETTING_VARS = ("CACHE_BACKEND", "CACHE_DB_URI")


@pytest.mark.parametrize("variable", SETTING_VARS)
def test_every_scaling_variable_is_read_by_the_code_and_documented_twice(variable):
    assert f'"{variable}"' in (ROOT / "rag_lab" / "config.py").read_text(encoding="utf-8")
    assert f"{variable}" in (ROOT / ".env.example").read_text(encoding="utf-8")
    assert variable in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_docs_state_what_does_not_scale():
    docs = (ROOT / "README.md").read_text(encoding="utf-8")
    for local_file in ("bm25_indices/", "audit.db", "access_policy.json"):
        assert local_file in docs
    assert "same data key" in docs and "KEY_STORE=file" in docs
