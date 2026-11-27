"""The optional HTTPS proxy: its own profile, a local certificate authority, no secrets."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parent.parent
SERVICES = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]


def test_the_lan_tls_proxy_is_a_profile_with_a_local_certificate_authority():
    assert list(SERVICES) == ["caddy"] and SERVICES["caddy"]["profiles"] == ["caddy"]
    assert "./deploy/Caddyfile:/etc/caddy/Caddyfile:ro" in SERVICES["caddy"]["volumes"]
    caddyfile = (ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    assert "tls internal" in caddyfile and "local_certs" in caddyfile, "no public ACME, no internet"
    assert "reverse_proxy" in caddyfile
    assert "docker compose --profile caddy up -d caddy" in (ROOT / "Makefile").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not installed")
def test_the_profile_is_a_valid_compose_configuration():
    done = subprocess.run(["docker", "compose", "--profile", "caddy", "config", "--quiet"], cwd=ROOT, env={**os.environ},
                          capture_output=True, text=True)
    if done.returncode != 0 and "Cannot connect to the Docker daemon" in done.stderr:
        pytest.skip("the docker daemon is not running")
    assert done.returncode == 0, done.stderr


def test_env_files_stay_out_of_git():
    assert ".env" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_the_docs_state_what_does_not_scale():
    docs = (ROOT / "README.md").read_text(encoding="utf-8")
    for local_file in ("bm25_indices/", "audit.db", "access_policy.json"):
        assert local_file in docs
