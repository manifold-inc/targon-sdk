import json
from types import SimpleNamespace

import pytest
from gamma_helpers import isolate_targon_config, load_fixture

from targon import (
    Client,
    ConfigurationError,
    HotkeyLoadError,
    KeypairSigner,
    SignerError,
    UnsupportedCryptoTypeError,
    load_keyfile,
    load_signer,
    load_wallet_signer,
    resolve_signer,
)
from targon.btauth import sign_request, verify_request
from targon.core import signers as signers_module

FIXTURE = load_fixture("btauth-v1.json")
KEYS = FIXTURE["keys"]
ALICE_SR = KEYS["alice_sr25519"]
BOB_SR = KEYS["bob_sr25519"]
ALICE_ED = KEYS["alice_ed25519"]


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch, tmp_path):
    isolate_targon_config(monkeypatch, tmp_path)


def test_seed_and_uri_derivation_matches_fixture():
    alice = KeypairSigner.from_seed(ALICE_SR["seed_hex"])
    bob = KeypairSigner.from_seed(bytes.fromhex(BOB_SR["seed_hex"]), scheme="sr25519")
    assert alice.ss58_address == ALICE_SR["ss58"]
    assert alice.public_key.hex() == ALICE_SR["public_key_hex"]
    assert bob.ss58_address == BOB_SR["ss58"]
    assert KeypairSigner.from_uri("//Alice").ss58_address == ALICE_SR["ss58"]
    assert KeypairSigner.from_uri("//Bob").ss58_address == BOB_SR["ss58"]
    assert (
        KeypairSigner.from_uri("//Alice/soft").ss58_address
        == "5C8PhJPLE54x23RjmqBcEEnALryCDWdTJM5xLaoL9W8XEpnt"
    )
    assert (
        KeypairSigner.from_uri("//Alice//hard").ss58_address
        == "5F7R7hrxyMiZNNz6fWJ2Dtitbq5r4GTbz5gcreDDQzbFvkE1"
    )
    assert (
        KeypairSigner.from_uri("//0").ss58_address
        == "5D34dL5prEUaGNQtPPZ3yN5Y6BnkfXunKXXz6fo7ZJbLwRRH"
    )


def test_ed25519_seed_matches_fixture_and_uri_is_rejected():
    signer = KeypairSigner.from_seed(ALICE_ED["seed_hex"], scheme="ed25519")
    assert signer.ss58_address == ALICE_ED["ss58"]
    assert signer.public_key.hex() == ALICE_ED["public_key_hex"]
    with pytest.raises(SignerError, match="seed"):
        KeypairSigner.from_uri("//Alice", scheme="ed25519")


@pytest.mark.parametrize(
    "vector", FIXTURE["mnemonic_vectors"], ids=lambda v: v["label"]
)
def test_mnemonic_vectors_sr_and_ed(vector):
    sr = KeypairSigner.from_mnemonic(
        vector["mnemonic"], scheme="sr25519", passphrase=vector["password"]
    )
    ed = KeypairSigner.from_mnemonic(
        vector["mnemonic"], scheme="ed25519", passphrase=vector["password"]
    )
    assert sr.ss58_address == vector["sr25519_ss58"]
    assert ed.ss58_address == vector["ed25519_ss58"]
    seed = signers_module.KeypairSigner.from_seed(
        vector["mini_secret_hex"], scheme="sr25519"
    )
    assert seed.ss58_address == vector["sr25519_ss58"]
    headers = sign_request(sr, method="GET", path="/x", body=b"")
    verify_request(
        headers,
        b"",
        method="GET",
        path="/x",
        self_hotkey_ss58=BOB_SR["ss58"],
        require_receiver=False,
        now_ns=int(headers["X-Bittensor-Nonce"]) + 1,
    )


def test_invalid_seed_and_mnemonic_rejected():
    with pytest.raises(SignerError):
        KeypairSigner.from_seed("00" * 31)
    with pytest.raises(SignerError):
        KeypairSigner.from_seed("zz" * 32)
    with pytest.raises(SignerError):
        KeypairSigner.from_mnemonic("not a valid mnemonic phrase")


def _write_keyfile(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_keyfile_valid_sr_and_ed(tmp_path):
    mnemonic_vector = FIXTURE["mnemonic_vectors"][0]
    sr_path = _write_keyfile(
        tmp_path / "sr.json",
        {
            "ss58Address": mnemonic_vector["sr25519_ss58"],
            "cryptoType": 1,
            "secretPhrase": mnemonic_vector["mnemonic"],
        },
    )
    sr = load_keyfile(sr_path)
    assert sr.ss58_address == mnemonic_vector["sr25519_ss58"]

    ed_path = _write_keyfile(
        tmp_path / "ed.json",
        {
            "ss58Address": ALICE_ED["ss58"],
            "cryptoType": 0,
            "secretSeed": "0x" + ALICE_ED["seed_hex"],
        },
    )
    ed = load_keyfile(ed_path)
    assert ed.scheme == "ed25519"
    assert ed.ss58_address == ALICE_ED["ss58"]

    pk_path = _write_keyfile(
        tmp_path / "pk.json",
        {
            "cryptoType": 1,
            "privateKey": "0x" + ALICE_SR["seed_hex"],
        },
    )
    assert load_keyfile(pk_path).ss58_address == ALICE_SR["ss58"]


def test_keyfile_prefers_secret_seed_over_secret_phrase(tmp_path):
    mnemonic_vector = FIXTURE["mnemonic_vectors"][0]
    path = _write_keyfile(
        tmp_path / "both.json",
        {
            "ss58Address": ALICE_SR["ss58"],
            "cryptoType": 1,
            "secretSeed": ALICE_SR["seed_hex"],
            "secretPhrase": mnemonic_vector["mnemonic"],
        },
    )
    assert load_keyfile(path).ss58_address == ALICE_SR["ss58"]


def test_hotkey_only_defaults_to_signing_and_both_keeps_explicit_selection():
    hotkey_only = Client(seed=ALICE_SR["seed_hex"], base_url="https://api.test")
    try:
        assert hotkey_only.config.sign_requests is True
    finally:
        hotkey_only.close()

    disabled = Client(
        seed=ALICE_SR["seed_hex"], base_url="https://api.test", sign_requests=False
    )
    try:
        assert disabled.config.sign_requests is False
    finally:
        disabled.close()

    hotkey_env = Client(hotkey=ALICE_SR["ss58"], base_url="https://api.test")
    try:
        assert hotkey_env.config.sign_requests is True
    finally:
        hotkey_env.close()

    both = Client(
        api_key="pat_test", seed=ALICE_SR["seed_hex"], base_url="https://api.test"
    )
    try:
        assert both.config.sign_requests is False
    finally:
        both.close()

    explicit = Client(
        api_key="pat_test",
        seed=ALICE_SR["seed_hex"],
        base_url="https://api.test",
        sign_requests=True,
    )
    try:
        assert explicit.config.sign_requests is True
    finally:
        explicit.close()


def test_load_keyfile_mismatch_and_public_only_rejected(tmp_path):
    mismatch = _write_keyfile(
        tmp_path / "mismatch.json",
        {
            "ss58Address": BOB_SR["ss58"],
            "cryptoType": 1,
            "secretSeed": ALICE_SR["seed_hex"],
        },
    )
    with pytest.raises(HotkeyLoadError, match="does not match"):
        load_keyfile(mismatch)

    public_only = _write_keyfile(
        tmp_path / "public.json",
        {"ss58Address": ALICE_SR["ss58"], "cryptoType": 1},
    )
    with pytest.raises(HotkeyLoadError, match="no secretPhrase"):
        load_keyfile(public_only)


@pytest.mark.parametrize("prefix", ["$NACL", "$ANSIBLE_VAULT", "gAAAAA"])
def test_load_keyfile_encrypted_rejected(tmp_path, prefix):
    path = tmp_path / "enc.json"
    path.write_text(prefix + "encrypted-blob", encoding="utf-8")
    with pytest.raises(HotkeyLoadError, match="encrypted"):
        load_keyfile(path)


@pytest.mark.parametrize("crypto_type", [2, 4, 6, 7, 8, 13, 99])
def test_load_keyfile_unsupported_crypto_types_rejected(tmp_path, crypto_type):
    path = _write_keyfile(
        tmp_path / "ct.json",
        {
            "cryptoType": crypto_type,
            "secretSeed": ALICE_SR["seed_hex"],
        },
    )
    with pytest.raises(UnsupportedCryptoTypeError):
        load_keyfile(path)


def test_load_keyfile_bad_json_and_bad_private_key(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(HotkeyLoadError):
        load_keyfile(broken)
    with pytest.raises(HotkeyLoadError):
        load_keyfile(tmp_path / "missing.json")

    bad_pk = _write_keyfile(
        tmp_path / "bad_pk.json",
        {"cryptoType": 1, "privateKey": "00" * 16},
    )
    with pytest.raises(HotkeyLoadError):
        load_keyfile(bad_pk)

    ed_64 = _write_keyfile(
        tmp_path / "ed64.json",
        {
            "cryptoType": 0,
            "privateKey": ALICE_ED["seed_hex"] + "ff" * 32,
        },
    )
    with pytest.raises(HotkeyLoadError, match="public half"):
        load_keyfile(ed_64)


def test_load_wallet_signer_and_env_wallet_path(tmp_path, monkeypatch):
    hotkeys = tmp_path / "alice-wallet" / "hotkeys"
    hotkeys.mkdir(parents=True)
    _write_keyfile(
        hotkeys / "default",
        {"cryptoType": 1, "secretSeed": ALICE_SR["seed_hex"]},
    )
    _write_keyfile(
        hotkeys / "signer",
        {"cryptoType": 1, "secretSeed": BOB_SR["seed_hex"]},
    )
    assert (
        load_wallet_signer("alice-wallet", wallet_path=str(tmp_path)).ss58_address
        == ALICE_SR["ss58"]
    )
    assert (
        load_wallet_signer(
            "alice-wallet", "signer", wallet_path=str(tmp_path)
        ).ss58_address
        == BOB_SR["ss58"]
    )
    monkeypatch.setenv("TARGON_WALLET_PATH", str(tmp_path))
    assert load_wallet_signer("alice-wallet").ss58_address == ALICE_SR["ss58"]


def test_resolve_signer_duck_typed_objects():
    signed_payloads = []

    class FakeKeypair:
        ss58_address = ALICE_SR["ss58"]
        crypto_type = 1

        def sign(self, payload):
            signed_payloads.append(payload)
            return b"\x01" * 64

    signer = resolve_signer(FakeKeypair())
    assert signer.scheme == "sr25519"
    assert signer.sign(b"abc") == b"\x01" * 64
    assert signed_payloads == [b"abc"]

    wrapped = SimpleNamespace(hotkey=FakeKeypair())
    assert resolve_signer(wrapped).ss58_address == ALICE_SR["ss58"]

    with pytest.raises(UnsupportedCryptoTypeError):
        resolve_signer(
            SimpleNamespace(
                ss58_address=ALICE_SR["ss58"], crypto_type=2, sign=lambda p: b""
            )
        )
    with pytest.raises(SignerError, match="scheme or crypto_type"):
        resolve_signer(SimpleNamespace(ss58_address=ALICE_SR["ss58"]))
    with pytest.raises(SignerError, match="sign\\(payload\\)"):
        resolve_signer(SimpleNamespace(ss58_address=ALICE_SR["ss58"], scheme="sr25519"))
    with pytest.raises(ConfigurationError):
        resolve_signer(SimpleNamespace(ss58_address="not-ss58", scheme="sr25519"))


def test_load_signer_source_rules():
    with pytest.raises(ConfigurationError, match="only one"):
        load_signer(uri="//Alice", seed=ALICE_SR["seed_hex"])
    signer = load_signer(uri="//Alice")
    assert signer.ss58_address == ALICE_SR["ss58"]
    with pytest.raises(ConfigurationError, match="does not match"):
        load_signer(uri="//Alice", hotkey=BOB_SR["ss58"])
    assert load_signer() is None


def test_missing_native_binding_error_is_actionable(monkeypatch):
    def fail_import(name):
        raise ImportError(f"no module {name}")

    monkeypatch.setattr(signers_module.importlib, "import_module", fail_import)
    with pytest.raises(SignerError, match=r"targon-sdk\[btauth\]"):
        KeypairSigner.from_uri("//Alice")


def test_config_defaults_org_to_signer_hotkey_and_validates_hotkey():
    client = Client(seed=ALICE_SR["seed_hex"], sign_requests=True)
    try:
        assert client.config.org == ALICE_SR["ss58"]
        assert client.config.hotkey == ALICE_SR["ss58"]
        assert "Authorization" not in client.signed_session.headers
        assert "Authorization" not in client.session.headers
    finally:
        client.close()

    scoped = Client(seed=ALICE_SR["seed_hex"], org="acme")
    try:
        assert scoped.config.org == "acme"
    finally:
        scoped.close()

    with pytest.raises(ConfigurationError, match="does not match"):
        Client(uri="//Alice", hotkey=BOB_SR["ss58"])
    with pytest.raises(ConfigurationError, match="API key is required"):
        Client()
    with pytest.raises(ConfigurationError):
        Client(seed=ALICE_SR["seed_hex"], service_hotkey="not-ss58")
    with pytest.raises(ConfigurationError, match="must agree"):
        Client(
            seed=ALICE_SR["seed_hex"],
            service_hotkey=ALICE_SR["ss58"],
            receiver=BOB_SR["ss58"],
        )
    with pytest.raises(ConfigurationError):
        Client(seed=ALICE_SR["seed_hex"], service_hotkey=123, receiver=456)
    with pytest.raises(ConfigurationError):
        Client(api_key="pat_test", service_hotkey=123)


def test_blank_api_key_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("TARGON_API_KEY", "pat_env")
    client = Client(api_key="", base_url="https://api.test")
    try:
        assert client.config.api_key == "pat_env"
        assert client.config.headers["Authorization"] == "Bearer pat_env"
    finally:
        client.close()
