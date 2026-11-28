"""The optional HTTPS proxy: native Caddy, a local certificate authority, a loopback upstream, no secrets."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CADDYFILE = ROOT / "deploy" / "Caddyfile"


def test_the_lan_tls_proxy_uses_its_own_certificate_authority_and_a_loopback_upstream():
    caddyfile = CADDYFILE.read_text(encoding="utf-8")
    assert "tls internal" in caddyfile and "local_certs" in caddyfile, "no public ACME, no internet"
    assert "reverse_proxy 127.0.0.1:8501" in caddyfile
    assert "auto_https disable_redirects" in caddyfile, "nothing listens on port 80"
    assert "caddy start --config deploy/Caddyfile" in (ROOT / "Makefile").read_text(encoding="utf-8")
    assert not (ROOT / "docker-compose.yml").exists()


@pytest.mark.skipif(shutil.which("caddy") is None, reason="caddy is not installed")
def test_the_caddyfile_is_valid(tmp_path):
    # Validating creates the certificate authority the file points at (a relative path): not in the real data/.
    done = subprocess.run(["caddy", "validate", "--config", str(CADDYFILE), "--adapter", "caddyfile"], cwd=tmp_path,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_env_files_stay_out_of_git():
    assert ".env" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_the_docs_state_what_does_not_scale():
    docs = (ROOT / "README.md").read_text(encoding="utf-8")
    for local_file in ("index.db", "audit.db", "access_policy.json"):
        assert local_file in docs
