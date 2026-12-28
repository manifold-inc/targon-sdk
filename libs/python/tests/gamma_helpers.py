import json
from pathlib import Path

import pytest

# These fixture-driven suites exercise real btauth signing; skip cleanly when
# the optional native bindings (the ``btauth`` extra) are not installed.
pytest.importorskip("sr25519")
pytest.importorskip("ed25519_zebra")
pytest.importorskip("bip39")

GAMMA_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "gamma"

CONFIG_ENV_VARS = (
    "TARGON_API_KEY",
    "TARGON_ORG",
    "TARGON_HOTKEY",
    "TARGON_SERVICE_HOTKEY",
    "TARGON_SERVICE_DOCUMENT_URL",
    "TARGON_BALANCE_URL",
    "TARGON_WALLET_PATH",
)


def load_fixture(name):
    return json.loads((GAMMA_FIXTURES / name).read_text(encoding="utf-8"))


def isolate_targon_config(monkeypatch, tmp_path):
    """Keep tests independent of the developer's ~/.targon and env."""
    from targon.core import auth

    for name in CONFIG_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(auth, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(auth, "CONFIG_FILE", tmp_path / "config.toml")


class RawResponse:
    """Minimal ``requests.Response`` stand-in for mock transports."""

    def __init__(
        self,
        status=200,
        body=None,
        *,
        raw=None,
        headers=None,
        content_type="application/json",
        chunks=None,
    ):
        self.status_code = status
        self._json_body = body
        self.headers = {"Content-Type": content_type}
        if headers:
            self.headers.update(headers)
        if raw is not None:
            self._content = raw
        elif body is None:
            self._content = b""
        else:
            self._content = json.dumps(body).encode("utf-8")
        self._chunks = chunks
        self.closed = False

    @property
    def content(self):
        return self._content

    @property
    def text(self):
        return self._content.decode("utf-8")

    def json(self):
        if self._json_body is not None:
            return self._json_body
        return json.loads(self._content.decode("utf-8"))

    def iter_content(self, chunk_size=65536):
        if self._chunks is not None:
            yield from self._chunks
            return
        for index in range(0, len(self._content), chunk_size):
            yield self._content[index : index + chunk_size]

    def close(self):
        self.closed = True
