package targon

import (
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const (
	aliceSRSeed = "e5be9a5092b81bca64be81d212e7f2f9eba183bb7a90954f7b76361f6edb5c0a"
	bobSRSeed   = "398f0c28f98885e046333d4a41c19cee4c37368a9832c6502f6cfd182e2aef89"
	aliceEDSeed = "abf8e5bdbe30c65656c0a3cbd181ff8a56294a69dfedd27982aace4a76909115"
	aliceSS58   = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
	bobSS58     = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"
	aliceEDSS58 = "5FA9nQDVg267DEd8m1ZypXLBnvN7SFxYwV7ndqSYGiN9TTpu"
)

func TestKeypairFromURIAndSeed(t *testing.T) {
	alice, err := KeypairFromURI("//Alice", "")
	if err != nil {
		t.Fatal(err)
	}
	if alice.SS58Address() != aliceSS58 || alice.Scheme() != SchemeSr25519 {
		t.Fatalf("alice: %s %s", alice.SS58Address(), alice.Scheme())
	}
	bob, err := KeypairFromURI("//Bob", SchemeSr25519)
	if err != nil {
		t.Fatal(err)
	}
	if bob.SS58Address() != bobSS58 {
		t.Fatalf("bob: %s", bob.SS58Address())
	}
	seedKey, err := KeypairFromURI("0x"+aliceSRSeed, SchemeSr25519)
	if err != nil {
		t.Fatal(err)
	}
	if seedKey.SS58Address() != aliceSS58 {
		t.Fatalf("seed: %s", seedKey.SS58Address())
	}
	edSeed, err := KeypairFromURI("0x"+aliceEDSeed, SchemeEd25519)
	if err != nil {
		t.Fatal(err)
	}
	if edSeed.SS58Address() != aliceEDSS58 {
		t.Fatalf("ed seed: %s", edSeed.SS58Address())
	}
	if _, err := KeypairFromURI("//Alice", SchemeEd25519); err == nil || !strings.Contains(err.Error(), "ed25519 SURI derivation") {
		t.Fatalf("expected clear ed25519 SURI error, got %v", err)
	}
	if _, err := KeypairFromURI(" ", SchemeSr25519); err == nil {
		t.Fatal("expected empty URI error")
	}
	if _, err := KeypairFromURI("not a valid uri!!!", SchemeSr25519); err == nil {
		t.Fatal("expected invalid URI error")
	}
	if kp, err := KeypairFromURI("//Alice//stash", SchemeSr25519); err != nil || kp.SS58Address() == aliceSS58 {
		t.Fatalf("derived stash: %v %v", kp, err)
	}
	if kp, err := KeypairFromURI("//Alice///password", SchemeSr25519); err != nil || kp.SS58Address() == aliceSS58 {
		t.Fatalf("password-protected URI: %v %v", kp, err)
	}
}

// Pinned from @polkadot/keyring 14.0.3 (offline), which uses the reference
// Substrate sr25519 hard/soft HDKD derivation. These cover soft junctions,
// multi-junction paths, and numeric hard junctions beyond //Alice and //Bob.
func TestSr25519DerivedAddressPins(t *testing.T) {
	const mnemonic = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
	cases := map[string]string{
		"//Alice//stash":     "5GNJqTPyNqANBkUVMN1LPPrxXnFouWXoe2wNSmmEoLctxiZY",
		"//Alice/soft":       "5C8PhJPLE54x23RjmqBcEEnALryCDWdTJM5xLaoL9W8XEpnt",
		"//Alice//0":         "5Dc96kiTPTfZHmq6yTFSqejJzfUNfQQjneNesRWf9MDppJsd",
		"//Bob//0":           "5FucGphioymmpRDbfjzVnbaxzCXQAwLcV3foFJdG9TLtR2iU",
		"//Alice/soft//hard": "5E2B3eUBkvnGakUuHBXHpfRURYWgCXaUPdxrVtXMMHLYNV3b",
		mnemonic + "/soft":   "5CnncmpEwiXZ6NwSoMKJEXzuXS3McuBgyw95jqPnpboek17x",
	}
	for uri, want := range cases {
		t.Run(uri, func(t *testing.T) {
			kp, err := KeypairFromURI(uri, SchemeSr25519)
			if err != nil {
				t.Fatal(err)
			}
			if kp.SS58Address() != want {
				t.Fatalf("ss58: got %s want %s", kp.SS58Address(), want)
			}
		})
	}
}

func TestParseSchemeRejections(t *testing.T) {
	for _, name := range []string{"hashed", "hashed-ed25519"} {
		_, err := ParseScheme(name)
		var ce *ConfigError
		if !errors.As(err, &ce) || !strings.Contains(strings.ToLower(ce.Message), "hashed") {
			t.Fatalf("%s: %v", name, err)
		}
	}
	for _, name := range []string{"mldsa", "falcon", "slhdsa"} {
		_, err := ParseScheme(name)
		if err == nil || !strings.Contains(strings.ToLower(err.Error()), "post-quantum") {
			t.Fatalf("%s: %v", name, err)
		}
	}
	if s, err := ParseScheme(""); err != nil || s != SchemeSr25519 {
		t.Fatalf("default scheme: %q %v", s, err)
	}
	if s, err := ParseScheme("ED25519"); err != nil || s != SchemeEd25519 {
		t.Fatalf("ed25519 scheme: %q %v", s, err)
	}
	if _, err := ParseScheme("bogus"); err == nil {
		t.Fatal("expected unknown scheme error")
	}
}

func TestSS58PrefixRoundTrip(t *testing.T) {
	pub, _ := hex.DecodeString("d43593c715fdd31c61141abd04a99fd6822c8558854ccde39a5684e7a56da27d")
	addr, err := SS58Encode(pub)
	if err != nil || addr != aliceSS58 {
		t.Fatalf("encode prefix 42: %q %v", addr, err)
	}
	acct, err := SS58Decode(addr)
	if err != nil || acct.Prefix != SS58Format || acct.PublicKey != [32]byte(pub) {
		t.Fatalf("decode prefix 42: %+v %v", acct, err)
	}
	if err := ValidateSS58(addr); err != nil {
		t.Fatalf("validate prefix 42: %v", err)
	}
	// Two-byte SS58 prefix (e.g. Polkadot 0) encodes/decodes correctly.
	polka, err := SS58EncodePrefix(0, pub)
	if err != nil {
		t.Fatal(err)
	}
	if polka == addr {
		t.Fatal("prefix 0 address must differ from prefix 42")
	}
	acct, err = SS58Decode(polka)
	if err != nil || acct.Prefix != 0 {
		t.Fatalf("decode prefix 0: %+v %v", acct, err)
	}
	err = ValidateSS58(polka)
	var ss58Err *SS58Error
	if !errors.As(err, &ss58Err) || ss58Err.Reason != "wrong_prefix" || ss58Err.Prefix != 0 {
		t.Fatalf("expected wrong_prefix, got %v", err)
	}
	// Two-byte prefix >= 64.
	large, err := SS58EncodePrefix(64, pub)
	if err != nil {
		t.Fatal(err)
	}
	acct, err = SS58Decode(large)
	if err != nil || acct.Prefix != 64 || acct.PublicKey != [32]byte(pub) {
		t.Fatalf("decode prefix 64: %+v %v", acct, err)
	}
	if _, err := SS58EncodePrefix(20000, pub); err == nil {
		t.Fatal("expected out-of-range prefix error")
	}
}

func TestKeypairFromSeedLengthValidation(t *testing.T) {
	if _, err := KeypairFromSeed([]byte("short"), SchemeSr25519); err == nil {
		t.Fatal("expected short sr25519 seed error")
	}
	if _, err := KeypairFromSeed(make([]byte, 64), SchemeEd25519); err == nil {
		t.Fatal("expected long ed25519 seed error")
	}
	if _, err := KeypairFromSeed(make([]byte, 32), "hashed"); err == nil {
		t.Fatal("expected hashed scheme error")
	}
}

func writeTempFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestKeyfileParsing(t *testing.T) {
	cases := []struct {
		name    string
		json    string
		scheme  Scheme
		address string
		wantErr string
	}{
		{
			name:    "sr phrase",
			json:    `{"ss58Address":"5EPCUjPxiHAcNooYipQFWr9NmmXJKpNG5RhcntXwbtUySrgH","secretPhrase":"abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about","cryptoType":1}`,
			scheme:  SchemeSr25519,
			address: "5EPCUjPxiHAcNooYipQFWr9NmmXJKpNG5RhcntXwbtUySrgH",
		},
		{
			name:    "sr seed",
			json:    `{"ss58Address":"` + bobSS58 + `","secretSeed":"0x` + bobSRSeed + `","cryptoType":1}`,
			scheme:  SchemeSr25519,
			address: bobSS58,
		},
		{
			name:    "ed seed",
			json:    `{"ss58Address":"` + aliceEDSS58 + `","secretSeed":"` + aliceEDSeed + `","cryptoType":0}`,
			scheme:  SchemeEd25519,
			address: aliceEDSS58,
		},
		{
			name:    "cryptoType string",
			json:    `{"ss58Address":"` + aliceSS58 + `","secretSeed":"` + aliceSRSeed + `","cryptoType":"1"}`,
			scheme:  SchemeSr25519,
			address: aliceSS58,
		},
		{
			name:    "signingScheme wins",
			json:    `{"ss58Address":"` + aliceEDSS58 + `","secretSeed":"` + aliceEDSeed + `","signingScheme":"ed25519"}`,
			scheme:  SchemeEd25519,
			address: aliceEDSS58,
		},
		{
			name:    "missing cryptoType defaults sr25519",
			json:    `{"secretSeed":"` + aliceSRSeed + `"}`,
			scheme:  SchemeSr25519,
			address: aliceSS58,
		},
		{
			name:    "ss58 mismatch",
			json:    `{"ss58Address":"` + bobSS58 + `","secretSeed":"` + aliceSRSeed + `","cryptoType":1}`,
			wantErr: "does not match",
		},
		{
			name:    "encrypted nacl",
			json:    `{"ss58Address":"` + aliceSS58 + `","secretSeed":"$NACL...","cryptoType":1}`,
			wantErr: "encrypted",
		},
		{
			name:    "encrypted file prefix",
			json:    `$ANSIBLE_VAULT;1.1;AES256`,
			wantErr: "encrypted",
		},
		{
			name:    "hashed cryptoType 4",
			json:    `{"secretSeed":"` + aliceSRSeed + `","cryptoType":4}`,
			wantErr: "hashed",
		},
		{
			name:    "hashed cryptoType 6",
			json:    `{"secretSeed":"` + aliceSRSeed + `","cryptoType":6}`,
			wantErr: "hashed",
		},
		{
			name:    "ecdsa cryptoType 2",
			json:    `{"secretSeed":"` + aliceSRSeed + `","cryptoType":2}`,
			wantErr: "ecdsa",
		},
		{
			name:    "post-quantum cryptoType 7",
			json:    `{"secretSeed":"` + aliceSRSeed + `","cryptoType":7}`,
			wantErr: "post-quantum",
		},
		{
			name:    "no secret material",
			json:    `{"ss58Address":"` + aliceSS58 + `","cryptoType":1}`,
			wantErr: "no secret material",
		},
		{
			name:    "invalid json",
			json:    `{not json`,
			wantErr: "invalid hotkey keyfile JSON",
		},
		{
			name:    "invalid derived address recorded",
			json:    `{"ss58Address":"not-an-address","secretSeed":"` + aliceSRSeed + `","cryptoType":1}`,
			wantErr: "is invalid",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kp, err := ParseKeyfile([]byte(tc.json))
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("expected error containing %q, got %v", tc.wantErr, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if kp.Scheme() != tc.scheme || kp.SS58Address() != tc.address {
				t.Fatalf("keypair: %s %s", kp.Scheme(), kp.SS58Address())
			}
		})
	}
}

func TestLoadKeyfileMissingFile(t *testing.T) {
	if _, err := LoadKeyfile(filepath.Join(t.TempDir(), "missing")); err == nil {
		t.Fatal("expected missing keyfile error")
	}
	if _, err := LoadKeyfile(""); err == nil {
		t.Fatal("expected empty path error")
	}
}

func TestWalletKeypairLoadingAndClientOptions(t *testing.T) {
	isolateTargonEnv(t)
	root := t.TempDir()
	dir := filepath.Join(root, "mywallet", "hotkeys")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	keyfile := `{"ss58Address":"` + aliceSS58 + `","secretSeed":"0x` + aliceSRSeed + `","cryptoType":1}`
	if err := os.WriteFile(filepath.Join(dir, "myhotkey"), []byte(keyfile), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "default"), []byte(keyfile), 0o600); err != nil {
		t.Fatal(err)
	}
	kp, err := LoadWalletKeypair(root, "mywallet", "myhotkey")
	if err != nil {
		t.Fatal(err)
	}
	if kp.SS58Address() != aliceSS58 {
		t.Fatalf("address: %s", kp.SS58Address())
	}
	// WithWallet("mywallet/myhotkey") + WithWalletPath
	c, err := New(Config{BaseURL: "http://127.0.0.1:1", Timeout: time.Second}, WithWallet("mywallet/myhotkey"), WithWalletPath(root))
	if err != nil {
		t.Fatal(err)
	}
	if c.Signer() == nil || c.Signer().SS58Address() != aliceSS58 {
		t.Fatalf("wallet signer: %v", c.Signer())
	}
	c.Close()
	// Bare wallet name uses the default hotkey.
	c2, err := New(Config{BaseURL: "http://127.0.0.1:1", Timeout: time.Second}, WithWallet("mywallet"), WithWalletPath(root))
	if err != nil {
		t.Fatal(err)
	}
	if c2.Signer() == nil || c2.Signer().SS58Address() != aliceSS58 {
		t.Fatalf("default wallet signer: %v", c2.Signer())
	}
	c2.Close()
	// WithHotkeyFile
	path := writeTempFile(t, "hotkey.json", keyfile)
	c3, err := New(Config{BaseURL: "http://127.0.0.1:1", Timeout: time.Second}, WithHotkeyFile(path))
	if err != nil {
		t.Fatal(err)
	}
	if c3.Signer() == nil || c3.Signer().SS58Address() != aliceSS58 {
		t.Fatalf("hotkey file signer: %v", c3.Signer())
	}
	c3.Close()
	// WithSigner with a custom signer.
	c4, err := New(Config{BaseURL: "http://127.0.0.1:1", Timeout: time.Second}, WithSigner(kp))
	if err != nil {
		t.Fatal(err)
	}
	if c4.Signer().SS58Address() != aliceSS58 {
		t.Fatal("custom signer not used")
	}
	c4.Close()
	if _, err := New(Config{BaseURL: "http://127.0.0.1:1"}, WithKeypair(nil)); err == nil {
		t.Fatal("expected nil keypair error")
	}
	if _, err := New(Config{BaseURL: "http://127.0.0.1:1"}, WithSigner(nil)); err == nil {
		t.Fatal("expected nil signer error")
	}
}

func TestConfigHotkeyEnvResolution(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	t.Setenv("TARGON_API_KEY", "")
	t.Setenv("TARGON_ORG", "")
	t.Setenv("TARGON_HOTKEY", "//Bob")
	t.Setenv("TARGON_HOTKEY_SCHEME", "")
	t.Setenv("TARGON_WALLET", "")
	t.Setenv("TARGON_WALLET_PATH", "")
	t.Setenv("TARGON_HOTKEY_FILE", "")
	t.Setenv("TARGON_SERVICE_HOTKEY", "")
	t.Setenv("TARGON_RECEIVER", "")
	t.Setenv("TARGON_SERVICE_DOCUMENT_URL", "")
	t.Setenv("TARGON_BALANCE_URL", "")

	c, err := New(Config{BaseURL: "http://127.0.0.1:1", Timeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	if c.Signer() == nil || c.Signer().SS58Address() != bobSS58 {
		t.Fatalf("env hotkey signer: %v", c.Signer())
	}
	if c.Config().Receiver != DefaultServiceHotkey {
		t.Fatalf("default receiver: %q", c.Config().Receiver)
	}
	if c.Config().ServiceDocumentURL != DefaultServiceDocumentURL {
		t.Fatalf("default doc URL: %q", c.Config().ServiceDocumentURL)
	}
	if c.Config().Org != bobSS58 {
		t.Fatalf("default org: %q", c.Config().Org)
	}
	c.Close()

	// Explicit config wins over env; receiver and URLs come from env.
	t.Setenv("TARGON_SERVICE_HOTKEY", aliceSS58)
	t.Setenv("TARGON_SERVICE_DOCUMENT_URL", "http://127.0.0.1:1/gamma.json")
	t.Setenv("TARGON_BALANCE_URL", "http://127.0.0.1:1/balance")
	t.Setenv("TARGON_HOTKEY_SCHEME", "ed25519")
	c2, err := New(Config{APIKey: "k", Hotkey: "0x" + aliceEDSeed, BaseURL: "http://127.0.0.1:1", Timeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer c2.Close()
	if c2.Signer() == nil || c2.Signer().SS58Address() != aliceEDSS58 || c2.Signer().Scheme() != SchemeEd25519 {
		t.Fatalf("config hotkey signer: %v", c2.Signer())
	}
	cfg := c2.Config()
	if cfg.Receiver != aliceSS58 || cfg.ServiceDocumentURL != "http://127.0.0.1:1/gamma.json" || cfg.BalanceURL != "http://127.0.0.1:1/balance" {
		t.Fatalf("env resolution: %+v", cfg)
	}
	// API-key mode keeps an empty org unless configured.
	if cfg.Org != "" {
		t.Fatalf("api-key mode org should be empty: %q", cfg.Org)
	}
}

func TestConfigRejectsInvalidReceiverAndScheme(t *testing.T) {
	isolateTargonEnv(t)
	t.Setenv("HOME", t.TempDir())
	t.Setenv("TARGON_API_KEY", "k")
	t.Setenv("TARGON_HOTKEY", "")
	t.Setenv("TARGON_WALLET", "")
	t.Setenv("TARGON_HOTKEY_FILE", "")
	t.Setenv("TARGON_SERVICE_HOTKEY", "")
	t.Setenv("TARGON_RECEIVER", "")
	if _, err := New(Config{APIKey: "k", BaseURL: "http://127.0.0.1:1", Receiver: "bogus"}); err == nil {
		t.Fatal("expected invalid receiver error")
	}
	if _, err := New(Config{BaseURL: "http://127.0.0.1:1", Hotkey: "//Alice", HotkeyScheme: "hashed"}); err == nil {
		t.Fatal("expected hashed scheme error")
	}
	if _, err := New(Config{BaseURL: "http://127.0.0.1:1", Hotkey: "//Alice", HotkeyScheme: "mldsa"}); err == nil {
		t.Fatal("expected post-quantum scheme error")
	}
}
