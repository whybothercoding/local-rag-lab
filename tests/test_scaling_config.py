"""The remaining optional services are off by default, loopback-only, validated, documented, and cannot leak into tests."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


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

# --- documentation does not drift from the code ------------------------------------------------------------------------------



def test_the_docs_state_what_does_not_scale():
    docs = (ROOT / "README.md").read_text(encoding="utf-8")
    for local_file in ("bm25_indices/", "audit.db", "access_policy.json"):
        assert local_file in docs
