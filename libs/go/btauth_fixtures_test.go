package targon

import (
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	schnorrkel "github.com/ChainSafe/go-schnorrkel"
)

type btauthFixture struct {
	SchemaVersion int               `json:"schema_version"`
	Protocol      string            `json:"protocol"`
	Version       string            `json:"version"`
	Headers       map[string]string `json:"headers"`
	Service       struct {
		DocumentURL string `json:"document_url"`
		NetUID      int    `json:"netuid"`
		Receiver    string `json:"receiver"`
		BalanceURL  string `json:"balance_url"`
	} `json:"service"`
	Addresses map[string]string `json:"addresses"`
	Keys      map[string]struct {
		URI          string `json:"uri"`
		SS58         string `json:"ss58"`
		PublicKeyHex string `json:"public_key_hex"`
		SeedHex      string `json:"seed_hex"`
	} `json:"keys"`
	Vectors struct {
		Sr25519 struct {
			Scheme              string   `json:"scheme"`
			SenderURI           string   `json:"sender_uri"`
			SenderSS58          string   `json:"sender_ss58"`
			ReceiverURI         string   `json:"receiver_uri"`
			ReceiverSS58        string   `json:"receiver_ss58"`
			Method              string   `json:"method"`
			Target              string   `json:"target"`
			Body                string   `json:"body"`
			BodySHA256          string   `json:"body_sha256"`
			Nonce               string   `json:"nonce"`
			Payload             string   `json:"payload"`
			ReferenceSignatures []string `json:"reference_signatures"`
		} `json:"sr25519"`
		Ed25519 struct {
			Scheme       string `json:"scheme"`
			SenderURI    string `json:"sender_uri"`
			SenderSS58   string `json:"sender_ss58"`
			ReceiverURI  string `json:"receiver_uri"`
			ReceiverSS58 string `json:"receiver_ss58"`
			Method       string `json:"method"`
			Target       string `json:"target"`
			Body         string `json:"body"`
			BodySHA256   string `json:"body_sha256"`
			Nonce        string `json:"nonce"`
			Payload      string `json:"payload"`
			Signature    string `json:"signature"`
		} `json:"ed25519"`
	} `json:"vectors"`
	MnemonicVectors []struct {
		Label         string `json:"label"`
		Mnemonic      string `json:"mnemonic"`
		Password      string `json:"password"`
		MiniSecretHex string `json:"mini_secret_hex"`
		Sr25519SS58   string `json:"sr25519_ss58"`
		Ed25519SS58   string `json:"ed25519_ss58"`
	} `json:"mnemonic_vectors"`
	InvalidSS58 []struct {
		Label        string `json:"label"`
		Value        string `json:"value"`
		Reason       string `json:"reason"`
		Prefix       uint16 `json:"prefix"`
		PublicKeyHex string `json:"public_key_hex"`
	} `json:"invalid_ss58"`
}

func fixturePath(t *testing.T, name string) string {
	t.Helper()
	path := filepath.Join("..", "..", "fixtures", "gamma", name)
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("fixture %s not found: %v", path, err)
	}
	return path
}

func readFixture(t *testing.T, name string) []byte {
	t.Helper()
	data, err := os.ReadFile(fixturePath(t, name))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	return data
}

func loadBtauthFixture(t *testing.T) btauthFixture {
	t.Helper()
	var fx btauthFixture
	if err := json.Unmarshal(readFixture(t, "btauth-v1.json"), &fx); err != nil {
		t.Fatalf("parse btauth fixture: %v", err)
	}
	return fx
}

func pubKeyHex(kp *Keypair) string {
	pub := kp.PublicKey()
	return hex.EncodeToString(pub[:])
}

func verifySr25519Signature(pubkey [32]byte, payload []byte, sigWithPrefix string) error {
	raw, err := hex.DecodeString(strings.TrimPrefix(sigWithPrefix, "0x"))
	if err != nil {
		return err
	}
	if len(raw) != 64 {
		return errors.New("sr25519 signature must be 64 bytes")
	}
	var sigBytes [64]byte
	copy(sigBytes[:], raw)
	sig := new(schnorrkel.Signature)
	if err := sig.Decode(sigBytes); err != nil {
		return err
	}
	pub, err := schnorrkel.NewPublicKey(pubkey)
	if err != nil {
		return err
	}
	ok, err := pub.Verify(sig, schnorrkel.NewSigningContext([]byte("substrate"), payload))
	if err != nil {
		return err
	}
	if !ok {
		return errors.New("sr25519 signature did not verify")
	}
	return nil
}

func TestFixturesProtocolConstants(t *testing.T) {
	fx := loadBtauthFixture(t)
	if fx.Protocol != BTAuthProtocol || fx.Version != BTAuthVersion {
		t.Fatalf("protocol/version mismatch: %q %q", fx.Protocol, fx.Version)
	}
	want := map[string]string{
		"version":   HeaderBittensorVersion,
		"hotkey":    HeaderBittensorHotkey,
		"receiver":  HeaderBittensorReceiver,
		"nonce":     HeaderBittensorNonce,
		"crypto":    HeaderBittensorCrypto,
		"signature": HeaderBittensorSignature,
	}
	for k, v := range want {
		if fx.Headers[k] != v {
			t.Fatalf("header %s: got %q want %q", k, fx.Headers[k], v)
		}
	}
	if fx.Service.DocumentURL != DefaultServiceDocumentURL {
		t.Fatalf("document url: %q", fx.Service.DocumentURL)
	}
	if fx.Service.Receiver != DefaultServiceHotkey {
		t.Fatalf("receiver: %q", fx.Service.Receiver)
	}
	if fx.Addresses["alice_sr25519"] != "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY" {
		t.Fatalf("alice address: %q", fx.Addresses["alice_sr25519"])
	}
}

func TestFixturesGoldenPayloads(t *testing.T) {
	fx := loadBtauthFixture(t)

	sr := fx.Vectors.Sr25519
	if sr.Scheme != string(SchemeSr25519) {
		t.Fatalf("sr scheme: %q", sr.Scheme)
	}
	nonce, err := strconv.ParseInt(sr.Nonce, 10, 64)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256([]byte(sr.Body))
	if hex.EncodeToString(sum[:]) != sr.BodySHA256 {
		t.Fatalf("body sha256: %s", hex.EncodeToString(sum[:]))
	}
	gotSR := string(BuildPayload(SchemeSr25519, strings.ToLower(sr.Method), sr.Target, []byte(sr.Body), nonce, sr.SenderSS58, sr.ReceiverSS58))
	if gotSR != sr.Payload {
		t.Fatalf("sr25519 payload mismatch:\ngot  %q\nwant %q", gotSR, sr.Payload)
	}
	if strings.HasSuffix(gotSR, "\n") {
		t.Fatal("payload must not have a trailing newline")
	}

	ed := fx.Vectors.Ed25519
	edNonce, err := strconv.ParseInt(ed.Nonce, 10, 64)
	if err != nil {
		t.Fatal(err)
	}
	gotED := string(BuildPayload(SchemeEd25519, ed.Method, ed.Target, []byte(ed.Body), edNonce, ed.SenderSS58, ed.ReceiverSS58))
	if gotED != ed.Payload {
		t.Fatalf("ed25519 payload mismatch:\ngot  %q\nwant %q", gotED, ed.Payload)
	}
}

func TestFixturesEd25519GoldenSignature(t *testing.T) {
	fx := loadBtauthFixture(t)
	ed := fx.Vectors.Ed25519
	key := fx.Keys["alice_ed25519"]
	seed, err := hex.DecodeString(key.SeedHex)
	if err != nil {
		t.Fatal(err)
	}
	kp, err := KeypairFromSeed(seed, SchemeEd25519)
	if err != nil {
		t.Fatal(err)
	}
	if kp.SS58Address() != ed.SenderSS58 || kp.SS58Address() != key.SS58 {
		t.Fatalf("ed25519 address: got %s want %s", kp.SS58Address(), ed.SenderSS58)
	}
	pubHex := pubKeyHex(kp)
	if pubHex != key.PublicKeyHex {
		t.Fatalf("ed25519 public key: got %s want %s", pubHex, key.PublicKeyHex)
	}
	nonce, _ := strconv.ParseInt(ed.Nonce, 10, 64)
	headers, err := SignRequest(kp, ed.Method, ed.Target, []byte(ed.Body), nonce, ed.ReceiverSS58)
	if err != nil {
		t.Fatal(err)
	}
	if headers[HeaderBittensorSignature] != ed.Signature {
		t.Fatalf("ed25519 signature:\ngot  %s\nwant %s", headers[HeaderBittensorSignature], ed.Signature)
	}
	if headers[HeaderBittensorCrypto] != string(SchemeEd25519) {
		t.Fatalf("crypto header: %q", headers[HeaderBittensorCrypto])
	}
	if headers[HeaderBittensorVersion] != BTAuthVersion ||
		headers[HeaderBittensorHotkey] != ed.SenderSS58 ||
		headers[HeaderBittensorReceiver] != ed.ReceiverSS58 ||
		headers[HeaderBittensorNonce] != ed.Nonce {
		t.Fatalf("headers: %+v", headers)
	}
	// Verify with stdlib ed25519 against the pinned public key.
	rawSig, _ := hex.DecodeString(strings.TrimPrefix(ed.Signature, "0x"))
	var pub [32]byte
	pubBytes, _ := hex.DecodeString(key.PublicKeyHex)
	copy(pub[:], pubBytes)
	if !ed25519.Verify(ed25519.PublicKey(pub[:]), []byte(ed.Payload), rawSig) {
		t.Fatal("ed25519 signature does not verify")
	}
}

func TestFixturesSr25519ReferenceSignaturesAndSigning(t *testing.T) {
	fx := loadBtauthFixture(t)
	sr := fx.Vectors.Sr25519
	alice := fx.Keys["alice_sr25519"]
	var alicePub [32]byte
	pubBytes, _ := hex.DecodeString(alice.PublicKeyHex)
	copy(alicePub[:], pubBytes)
	if len(sr.ReferenceSignatures) < 1 {
		t.Fatal("expected reference signatures")
	}
	for i, sig := range sr.ReferenceSignatures {
		if err := verifySr25519Signature(alicePub, []byte(sr.Payload), sig); err != nil {
			t.Fatalf("reference signature %d did not verify: %v", i, err)
		}
	}
	// Derive //Alice and sign the golden payload; verify our own signature.
	kp, err := KeypairFromURI(sr.SenderURI, SchemeSr25519)
	if err != nil {
		t.Fatal(err)
	}
	if kp.SS58Address() != sr.SenderSS58 {
		t.Fatalf("//Alice address: got %s want %s", kp.SS58Address(), sr.SenderSS58)
	}
	if pubKeyHex(kp) != alice.PublicKeyHex {
		t.Fatalf("//Alice public key mismatch")
	}
	nonce, _ := strconv.ParseInt(sr.Nonce, 10, 64)
	headers, err := SignRequest(kp, sr.Method, sr.Target, []byte(sr.Body), nonce, sr.ReceiverSS58)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := headers[HeaderBittensorCrypto]; ok {
		t.Fatalf("sr25519 must omit X-Bittensor-Crypto, got %q", headers[HeaderBittensorCrypto])
	}
	if err := verifySr25519Signature(alicePub, []byte(sr.Payload), headers[HeaderBittensorSignature]); err != nil {
		t.Fatalf("generated sr25519 signature did not verify: %v", err)
	}
	// Seed hex expands to the same //Alice key.
	seed, _ := hex.DecodeString(alice.SeedHex)
	fromSeed, err := KeypairFromSeed(seed, SchemeSr25519)
	if err != nil {
		t.Fatal(err)
	}
	if fromSeed.SS58Address() != sr.SenderSS58 {
		t.Fatalf("seed address: got %s want %s", fromSeed.SS58Address(), sr.SenderSS58)
	}
}

func TestFixturesKeyDerivation(t *testing.T) {
	fx := loadBtauthFixture(t)
	for name, want := range fx.Keys {
		key := want
		t.Run(name, func(t *testing.T) {
			seed, err := hex.DecodeString(key.SeedHex)
			if err != nil {
				t.Fatal(err)
			}
			scheme := SchemeSr25519
			if strings.Contains(name, "ed25519") {
				scheme = SchemeEd25519
			}
			kp, err := KeypairFromSeed(seed, scheme)
			if err != nil {
				t.Fatal(err)
			}
			if kp.SS58Address() != key.SS58 {
				t.Fatalf("seed ss58: got %s want %s", kp.SS58Address(), key.SS58)
			}
			if pubKeyHex(kp) != key.PublicKeyHex {
				t.Fatalf("public key: got %s want %s", pubKeyHex(kp), key.PublicKeyHex)
			}
			if scheme == SchemeSr25519 {
				fromURI, err := KeypairFromURI(key.URI, scheme)
				if err != nil {
					t.Fatal(err)
				}
				if fromURI.SS58Address() != key.SS58 {
					t.Fatalf("URI ss58: got %s want %s", fromURI.SS58Address(), key.SS58)
				}
			} else {
				// ed25519 SURI derivation is not supported in Go; pin the seed instead.
				if _, err := KeypairFromURI(key.URI, SchemeEd25519); err == nil {
					t.Fatal("expected ed25519 //URI derivation to be rejected")
				}
			}
		})
	}
}

func TestFixturesMnemonicVectors(t *testing.T) {
	fx := loadBtauthFixture(t)
	if len(fx.MnemonicVectors) == 0 {
		t.Fatal("no mnemonic vectors")
	}
	for _, v := range fx.MnemonicVectors {
		t.Run(v.Label, func(t *testing.T) {
			ms, err := schnorrkel.MiniSecretKeyFromMnemonic(v.Mnemonic, v.Password)
			if err != nil {
				t.Fatal(err)
			}
			enc := ms.Encode()
			if hex.EncodeToString(enc[:]) != v.MiniSecretHex {
				t.Fatalf("mini secret: got %x want %s", enc, v.MiniSecretHex)
			}
			sr, err := KeypairFromMnemonic(v.Mnemonic, v.Password, SchemeSr25519)
			if err != nil {
				t.Fatal(err)
			}
			if sr.SS58Address() != v.Sr25519SS58 {
				t.Fatalf("sr25519 ss58: got %s want %s", sr.SS58Address(), v.Sr25519SS58)
			}
			ed, err := KeypairFromMnemonic(v.Mnemonic, v.Password, SchemeEd25519)
			if err != nil {
				t.Fatal(err)
			}
			if ed.SS58Address() != v.Ed25519SS58 {
				t.Fatalf("ed25519 ss58: got %s want %s", ed.SS58Address(), v.Ed25519SS58)
			}
			// A bare mnemonic URI (or a ///password junction) derives the same key.
			uri := v.Mnemonic
			if v.Password != "" {
				uri += "///" + v.Password
			}
			uriSR, err := KeypairFromURI(uri, SchemeSr25519)
			if err != nil {
				t.Fatal(err)
			}
			if uriSR.SS58Address() != v.Sr25519SS58 {
				t.Fatalf("URI sr25519 ss58: got %s want %s", uriSR.SS58Address(), v.Sr25519SS58)
			}
		})
	}
}

func TestFixturesInvalidSS58(t *testing.T) {
	fx := loadBtauthFixture(t)
	if len(fx.InvalidSS58) == 0 {
		t.Fatal("no invalid ss58 vectors")
	}
	for _, tc := range fx.InvalidSS58 {
		t.Run(tc.Label, func(t *testing.T) {
			err := ValidateSS58(tc.Value)
			if err == nil {
				t.Fatalf("expected error for %q", tc.Value)
			}
			var ss58Err *SS58Error
			if !errors.As(err, &ss58Err) {
				t.Fatalf("expected *SS58Error, got %T %v", err, err)
			}
			if ss58Err.Reason != tc.Reason {
				t.Fatalf("reason: got %q want %q", ss58Err.Reason, tc.Reason)
			}
			if tc.Reason == "wrong_prefix" {
				// The address still decodes with its own prefix and public key.
				acct, err := SS58Decode(tc.Value)
				if err != nil {
					t.Fatalf("decode wrong_prefix: %v", err)
				}
				if acct.Prefix != tc.Prefix {
					t.Fatalf("prefix: got %d want %d", acct.Prefix, tc.Prefix)
				}
				if hex.EncodeToString(acct.PublicKey[:]) != tc.PublicKeyHex {
					t.Fatalf("public key: %x want %s", acct.PublicKey, tc.PublicKeyHex)
				}
			}
		})
	}
}

func TestFixturesServiceDocuments(t *testing.T) {
	valid := []string{
		"service-document.json",
		"service-document-minimal.json",
		"service-document-unknown-fields.json",
		"service-document-other-publisher.json",
		"service-document-relative-urls.json",
	}
	for _, name := range valid {
		t.Run("valid/"+name, func(t *testing.T) {
			data := readFixture(t, name)
			doc, err := ParseServiceDocument(data, "https://example.com/services/gamma.json")
			if err != nil {
				t.Fatalf("expected valid document: %v", err)
			}
			payment, err := doc.GammaPayment()
			if err != nil {
				t.Fatalf("gamma payment: %v", err)
			}
			if payment.Signature != BTAuthProtocol || payment.Balance == "" {
				t.Fatalf("payment: %+v", payment)
			}
			if doc.Version != 1 || len(doc.Raw) != len(data) {
				t.Fatalf("version/raw: %d %d", doc.Version, len(doc.Raw))
			}
		})
	}

	t.Run("targon document", func(t *testing.T) {
		doc, err := ParseServiceDocument(readFixture(t, "service-document.json"), "https://targon.com/bittensor/gamma.json")
		if err != nil {
			t.Fatal(err)
		}
		fx := loadBtauthFixture(t)
		payment, err := doc.GammaPayment()
		if err != nil {
			t.Fatal(err)
		}
		if payment.Balance != fx.Service.BalanceURL {
			t.Fatalf("balance url: got %s want %s", payment.Balance, fx.Service.BalanceURL)
		}
		if !doc.HasPublisher(fx.Service.Receiver) {
			t.Fatal("expected Targon service hotkey in publishers")
		}
		if doc.Name != "Targon" || len(doc.Services) != 1 || doc.Services[0].Type != "openapi" {
			t.Fatalf("document: %+v", doc)
		}
	})

	t.Run("unknown fields and types", func(t *testing.T) {
		doc, err := ParseServiceDocument(readFixture(t, "service-document-unknown-fields.json"), "https://example.com/gamma.json")
		if err != nil {
			t.Fatal(err)
		}
		if len(doc.Services) != 3 || doc.Services[1].Type != "grpc" {
			t.Fatalf("services: %+v", doc.Services)
		}
		if len(doc.Payments) != 2 || doc.Payments[0].Type != "x402" {
			t.Fatalf("payments: %+v", doc.Payments)
		}
		payment, err := doc.GammaPayment()
		if err != nil || payment.Balance != "https://example.com/balance" {
			t.Fatalf("gamma payment: %+v err=%v", payment, err)
		}
		if doc.Keys == nil || doc.Keys.Create == nil || doc.Keys.Create.OperationID != "createApiKey" ||
			doc.Keys.List == nil || doc.Keys.List.OperationID != "listApiKeys" ||
			doc.Keys.Revoke == nil || doc.Keys.Revoke.OperationID != "deleteApiKey" {
			t.Fatalf("keys: %+v", doc.Keys)
		}
		if len(doc.Publishers) != 2 || doc.Publishers[1].NetUID != 999 {
			t.Fatalf("publishers: %+v", doc.Publishers)
		}
	})

	t.Run("relative urls", func(t *testing.T) {
		doc, err := ParseServiceDocument(readFixture(t, "service-document-relative-urls.json"), "https://example.com/services/gamma.json")
		if err != nil {
			t.Fatal(err)
		}
		checks := map[string]string{
			"services[0].endpoint": doc.Services[0].Endpoint,
			"services[1].endpoint": doc.Services[1].Endpoint,
			"services[1].spec":     doc.Services[1].Spec,
			"payments[0].balance":  doc.Payments[0].Balance,
			"pricing":              doc.Pricing,
			"docs":                 doc.Docs,
		}
		want := map[string]string{
			"services[0].endpoint": "https://example.com/services/openapi.json",
			"services[1].endpoint": "https://example.com/api",
			"services[1].spec":     "https://example.com/services/spec.json",
			"payments[0].balance":  "https://example.com/balance",
			"pricing":              "https://example.com/services/pricing.json",
			"docs":                 "https://example.com/docs",
		}
		for k, w := range want {
			if checks[k] != w {
				t.Fatalf("%s: got %q want %q", k, checks[k], w)
			}
		}
	})

	t.Run("other publisher", func(t *testing.T) {
		doc, err := ParseServiceDocument(readFixture(t, "service-document-other-publisher.json"), "https://example.com/services/gamma.json")
		if err != nil {
			t.Fatal(err)
		}
		alice := loadBtauthFixture(t).Addresses["alice_sr25519"]
		if !doc.HasPublisher(alice) {
			t.Fatal("expected Alice as publisher")
		}
		if doc.HasPublisher(DefaultServiceHotkey) {
			t.Fatal("Targon service hotkey must not be listed")
		}
	})

	invalid := []string{
		"service-document-invalid-missing-balance.json",
		"service-document-invalid-missing-btauth.json",
		"service-document-invalid-no-publishers.json",
	}
	for _, name := range invalid {
		t.Run("invalid/"+name, func(t *testing.T) {
			if _, err := ParseServiceDocument(readFixture(t, name), "https://example.com/gamma.json"); err == nil {
				t.Fatalf("expected %s to be rejected", name)
			}
		})
	}

	t.Run("invalid version", func(t *testing.T) {
		data := []byte(`{"version":2,"publishers":[{"netuid":4,"hotkey":"5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8"}],"payments":[{"type":"gamma","signature":"btauth/1","balance":"https://example.com/balance"}]}`)
		if _, err := ParseServiceDocument(data, "https://example.com/gamma.json"); err == nil {
			t.Fatal("expected version 2 document to be rejected")
		}
	})
}

func TestFixturesBalanceSamples(t *testing.T) {
	var samples map[string]json.RawMessage
	if err := json.Unmarshal(readFixture(t, "balance-samples.json"), &samples); err != nil {
		t.Fatal(err)
	}
	strPtr := func(s string) *string { return &s }
	cases := []struct {
		name      string
		credited  *string
		used      *string
		remaining *string
		hotkey    string
	}{
		{"full", strPtr("5.00"), strPtr("1.25"), strPtr("3.75"), "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"},
		{"zeros", strPtr("0.00"), strPtr("0.00"), strPtr("0.00"), "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"},
		{"unknown_hotkey_zeros", strPtr("0.00"), strPtr("0.00"), strPtr("0.00"), "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"},
		{"missing_fields", nil, nil, strPtr("3.75"), ""},
		{"only_hotkey", nil, nil, nil, "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"},
		{"empty", nil, nil, nil, ""},
		{"unknown_fields", strPtr("5.00"), strPtr("1.25"), strPtr("3.75"), "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"},
	}
	eq := func(a, b *string) bool {
		if a == nil || b == nil {
			return a == b
		}
		return *a == *b
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw, ok := samples[tc.name]
			if !ok {
				t.Fatalf("missing sample %s", tc.name)
			}
			var bal Balance
			if err := json.Unmarshal(raw, &bal); err != nil {
				t.Fatal(err)
			}
			if bal.Hotkey != tc.hotkey || !eq(bal.CreditedUSD, tc.credited) || !eq(bal.UsedUSD, tc.used) || !eq(bal.RemainingUSD, tc.remaining) {
				t.Fatalf("decoded %+v", bal)
			}
		})
	}
}
