package targon

import (
	"crypto/ed25519"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	schnorrkel "github.com/ChainSafe/go-schnorrkel"
	"github.com/gtank/merlin"
	"golang.org/x/crypto/blake2b"
)

// DevPhrase is the standard Substrate development phrase used by //Alice and //Bob.
const DevPhrase = "bottom drive obey lake curtain smoke basket hold race lonely fit walk"

const (
	defaultBittensorWalletPath = ".bittensor/wallets"
	miniSecretKeyLength        = 32
)

// Keypair is an in-memory sr25519 or ed25519 hotkey that implements [Signer].
type Keypair struct {
	scheme    Scheme
	address   string
	publicKey [32]byte
	srSecret  *schnorrkel.SecretKey
	edPrivate ed25519.PrivateKey
}

// SS58Address returns the hotkey's SS58 address (prefix 42).
func (k *Keypair) SS58Address() string {
	if k == nil {
		return ""
	}
	return k.address
}

// Scheme returns the keypair's signing scheme.
func (k *Keypair) Scheme() Scheme {
	if k == nil {
		return ""
	}
	return k.scheme
}

// PublicKey returns the 32-byte public key.
func (k *Keypair) PublicKey() [32]byte {
	if k == nil {
		return [32]byte{}
	}
	return k.publicKey
}

// Sign signs the exact payload bytes. sr25519 uses the Substrate signing
// context (b"substrate"); ed25519 is plain RFC 8032.
func (k *Keypair) Sign(payload []byte) ([]byte, error) {
	if k == nil {
		return nil, &ConfigError{Message: "hotkey signer is nil", ConfigKey: "hotkey"}
	}
	switch k.scheme {
	case SchemeSr25519:
		if k.srSecret == nil {
			return nil, &ConfigError{Message: "sr25519 keypair has no secret key", ConfigKey: "hotkey"}
		}
		tr := schnorrkel.NewSigningContext([]byte("substrate"), payload)
		sig, err := k.srSecret.Sign(tr)
		if err != nil {
			return nil, err
		}
		encoded := sig.Encode()
		out := make([]byte, len(encoded))
		copy(out, encoded[:])
		return out, nil
	case SchemeEd25519:
		if len(k.edPrivate) != ed25519.PrivateKeySize {
			return nil, &ConfigError{Message: "ed25519 keypair has no private key", ConfigKey: "hotkey"}
		}
		return ed25519.Sign(k.edPrivate, payload), nil
	default:
		return nil, validateSigningScheme(k.scheme)
	}
}

func keypairFromSrSecret(secret *schnorrkel.SecretKey) (*Keypair, error) {
	pub, err := secret.Public()
	if err != nil {
		return nil, err
	}
	raw := pub.Encode()
	var pubBytes [32]byte
	copy(pubBytes[:], raw[:])
	address, err := SS58Encode(pubBytes[:])
	if err != nil {
		return nil, err
	}
	return &Keypair{
		scheme:    SchemeSr25519,
		address:   address,
		publicKey: pubBytes,
		srSecret:  secret,
	}, nil
}

// KeypairFromSeed builds a keypair from a raw seed. sr25519 accepts a 32-byte
// mini secret or a 64-byte secret key (key||nonce); ed25519 accepts a 32-byte seed.
func KeypairFromSeed(seed []byte, scheme Scheme) (*Keypair, error) {
	if scheme == "" {
		scheme = SchemeSr25519
	}
	if err := validateSigningScheme(scheme); err != nil {
		return nil, err
	}
	switch scheme {
	case SchemeSr25519:
		switch len(seed) {
		case miniSecretKeyLength:
			var raw [32]byte
			copy(raw[:], seed)
			ms, err := schnorrkel.NewMiniSecretKeyFromRaw(raw)
			if err != nil {
				return nil, err
			}
			return keypairFromSrSecret(ms.ExpandEd25519())
		case 64:
			var key, nonce [32]byte
			copy(key[:], seed[:32])
			copy(nonce[:], seed[32:64])
			return keypairFromSrSecret(schnorrkel.NewSecretKey(key, nonce))
		default:
			return nil, &ValidationError{
				Message: fmt.Sprintf("sr25519 seed must be 32 or 64 bytes, got %d", len(seed)),
				Field:   "seed",
			}
		}
	case SchemeEd25519:
		if len(seed) != ed25519.SeedSize {
			return nil, &ValidationError{
				Message: fmt.Sprintf("ed25519 seed must be 32 bytes, got %d", len(seed)),
				Field:   "seed",
			}
		}
		priv := ed25519.NewKeyFromSeed(seed)
		pub, ok := priv.Public().(ed25519.PublicKey)
		if !ok || len(pub) != 32 {
			return nil, errors.New("ed25519: failed to derive public key")
		}
		var pubBytes [32]byte
		copy(pubBytes[:], pub)
		address, err := SS58Encode(pubBytes[:])
		if err != nil {
			return nil, err
		}
		return &Keypair{
			scheme:    SchemeEd25519,
			address:   address,
			publicKey: pubBytes,
			edPrivate: priv,
		}, nil
	default:
		return nil, validateSigningScheme(scheme)
	}
}

// KeypairFromMnemonic derives a keypair from a BIP39 mnemonic using
// substrate-bip39 (PBKDF2 over the entropy with "mnemonic"+password).
func KeypairFromMnemonic(phrase, password string, scheme Scheme) (*Keypair, error) {
	if scheme == "" {
		scheme = SchemeSr25519
	}
	if err := validateSigningScheme(scheme); err != nil {
		return nil, err
	}
	phrase = strings.TrimSpace(phrase)
	if phrase == "" {
		return nil, &ValidationError{Message: "mnemonic phrase must be non-empty", Field: "mnemonic"}
	}
	switch scheme {
	case SchemeSr25519:
		ms, err := schnorrkel.MiniSecretKeyFromMnemonic(phrase, password)
		if err != nil {
			return nil, &ValidationError{Message: fmt.Sprintf("invalid mnemonic: %v", err), Field: "mnemonic"}
		}
		return keypairFromSrSecret(ms.ExpandEd25519())
	case SchemeEd25519:
		seed, err := schnorrkel.SeedFromMnemonic(phrase, password)
		if err != nil {
			return nil, &ValidationError{Message: fmt.Sprintf("invalid mnemonic: %v", err), Field: "mnemonic"}
		}
		return KeypairFromSeed(seed[:32], SchemeEd25519)
	default:
		return nil, validateSigningScheme(scheme)
	}
}

var (
	suriRegex    = regexp.MustCompile(`^(?P<phrase>[\d\w ]+)?(?P<path>(//?[^/]+)*)(///(?P<password>.*))?$`)
	suriJunction = regexp.MustCompile(`/(/?[^/]+)`)
)

// KeypairFromURI derives a keypair from a Substrate URI: a 0x-prefixed seed, a
// bare mnemonic, or a dev URI such as //Alice with optional hard/soft junctions
// and a ///password. Empty scheme defaults to sr25519.
//
// ed25519 hard/soft junction derivation is not available from a library here, so
// ed25519 URIs with junctions are rejected; pass a 0x-prefixed 32-byte seed or a
// bare mnemonic instead.
func KeypairFromURI(uri string, scheme Scheme) (*Keypair, error) {
	if scheme == "" {
		scheme = SchemeSr25519
	}
	if err := validateSigningScheme(scheme); err != nil {
		return nil, err
	}
	uri = strings.TrimSpace(uri)
	if uri == "" {
		return nil, &ValidationError{Message: "hotkey URI must be non-empty", Field: "hotkey"}
	}
	if strings.HasPrefix(uri, "0x") || strings.HasPrefix(uri, "0X") {
		raw, err := hex.DecodeString(uri[2:])
		if err != nil {
			return nil, &ValidationError{Message: fmt.Sprintf("invalid hex seed: %v", err), Field: "hotkey"}
		}
		return KeypairFromSeed(raw, scheme)
	}
	phrase, path, password, err := splitSURI(uri)
	if err != nil {
		return nil, &ValidationError{Message: err.Error(), Field: "hotkey"}
	}
	if path == "" {
		return KeypairFromMnemonic(phrase, password, scheme)
	}
	if scheme == SchemeEd25519 {
		return nil, &ConfigError{
			Message:   "ed25519 SURI derivation (hard/soft junctions) is not supported in the Go SDK; pass a 0x-prefixed 32-byte seed or a bare mnemonic instead",
			ConfigKey: "hotkey",
		}
	}
	junctions, err := parseDeriveJunctions(path)
	if err != nil {
		return nil, &ValidationError{Message: err.Error(), Field: "hotkey"}
	}
	ms, err := schnorrkel.MiniSecretKeyFromMnemonic(phrase, password)
	if err != nil {
		return nil, &ValidationError{Message: fmt.Sprintf("invalid mnemonic: %v", err), Field: "hotkey"}
	}
	secret := ms.ExpandEd25519()
	for _, j := range junctions {
		if j.hard {
			secret, err = deriveSr25519Hard(secret, j.chainCode)
		} else {
			secret, err = deriveSr25519Soft(secret, j.chainCode)
		}
		if err != nil {
			return nil, err
		}
	}
	return keypairFromSrSecret(secret)
}

func splitSURI(uri string) (phrase, path, password string, err error) {
	match := suriRegex.FindStringSubmatch(uri)
	if match == nil {
		return "", "", "", fmt.Errorf("invalid Substrate URI %q", uri)
	}
	phrase = strings.TrimSpace(match[1])
	if phrase == "" {
		phrase = DevPhrase
	}
	return phrase, match[2], match[5], nil
}

type deriveJunction struct {
	chainCode [32]byte
	hard      bool
}

func parseDeriveJunctions(path string) ([]deriveJunction, error) {
	parts := suriJunction.FindAllStringSubmatch(path, -1)
	out := make([]deriveJunction, 0, len(parts))
	for _, p := range parts {
		code := p[1]
		hard := false
		if strings.HasPrefix(code, "/") {
			hard = true
			code = strings.TrimPrefix(code, "/")
		}
		if code == "" {
			return nil, fmt.Errorf("empty derivation junction in %q", path)
		}
		var bc []byte
		if n, err := strconv.ParseUint(code, 10, 64); err == nil {
			bc = make([]byte, 8)
			binary.LittleEndian.PutUint64(bc, n)
		} else {
			cl, err := scaleCompactUint(uint64(len(code)))
			if err != nil {
				return nil, err
			}
			bc = append(cl, code...)
		}
		if len(bc) > 32 {
			sum := blake2b.Sum256(bc)
			bc = sum[:]
		}
		var cc [32]byte
		copy(cc[:], bc)
		out = append(out, deriveJunction{chainCode: cc, hard: hard})
	}
	return out, nil
}

func scaleCompactUint(n uint64) ([]byte, error) {
	switch {
	case n < 1<<6:
		return []byte{byte(n) << 2}, nil
	case n < 1<<14:
		return []byte{byte(n<<2) | 0b01, byte(n >> 6)}, nil
	case n < 1<<30:
		buf := make([]byte, 4)
		binary.LittleEndian.PutUint32(buf, uint32(n<<2)|0b10)
		return buf, nil
	default:
		return nil, fmt.Errorf("junction too long: %d", n)
	}
}

// deriveSr25519Hard mirrors Substrate's hard derivation transcript:
// "SchnorrRistrettoHDKD" with sign-bytes nil, chain-code, and the encoded
// secret key, extracting "HDKD-hard".
func deriveSr25519Hard(secret *schnorrkel.SecretKey, cc [32]byte) (*schnorrkel.SecretKey, error) {
	t := merlin.NewTranscript("SchnorrRistrettoHDKD")
	t.AppendMessage([]byte("sign-bytes"), nil)
	t.AppendMessage([]byte("chain-code"), cc[:])
	s := secret.Encode()
	t.AppendMessage([]byte("secret-key"), s[:])
	mskb := t.ExtractBytes([]byte("HDKD-hard"), miniSecretKeyLength)
	var msk [miniSecretKeyLength]byte
	copy(msk[:], mskb)
	ms, err := schnorrkel.NewMiniSecretKeyFromRaw(msk)
	if err != nil {
		return nil, err
	}
	return ms.ExpandEd25519(), nil
}

func deriveSr25519Soft(secret *schnorrkel.SecretKey, cc [32]byte) (*schnorrkel.SecretKey, error) {
	t := merlin.NewTranscript("SchnorrRistrettoHDKD")
	t.AppendMessage([]byte("sign-bytes"), nil)
	ek, err := secret.DeriveKey(t, cc)
	if err != nil {
		return nil, err
	}
	return ek.Secret()
}

type keyfileJSON struct {
	SS58Address   string          `json:"ss58Address"`
	SecretPhrase  string          `json:"secretPhrase"`
	SecretSeed    string          `json:"secretSeed"`
	PrivateKey    string          `json:"privateKey"`
	CryptoType    json.RawMessage `json:"cryptoType"`
	SigningScheme string          `json:"signingScheme"`
}

func isEncryptedSecret(value string) bool {
	v := strings.TrimSpace(value)
	return strings.HasPrefix(v, "$NACL") ||
		strings.HasPrefix(v, "$ANSIBLE_VAULT") ||
		strings.HasPrefix(v, "gAAAAA")
}

func isEncryptedKeyfile(data []byte) bool {
	return isEncryptedSecret(strings.TrimSpace(string(data[:min(len(data), 64)])))
}

// ParseKeyfile parses a Bittensor wallet hotkey JSON keyfile.
func ParseKeyfile(data []byte) (*Keypair, error) {
	if isEncryptedKeyfile(data) {
		return nil, &ConfigError{
			Message:   "encrypted keyfiles are not supported; use an unencrypted hotkey file or supply the seed/phrase directly",
			ConfigKey: "hotkey_file",
		}
	}
	var kf keyfileJSON
	if err := json.Unmarshal(data, &kf); err != nil {
		return nil, &ConfigError{
			Message:   fmt.Sprintf("invalid hotkey keyfile JSON: %v", err),
			ConfigKey: "hotkey_file",
		}
	}
	if isEncryptedSecret(kf.SecretPhrase) || isEncryptedSecret(kf.SecretSeed) || isEncryptedSecret(kf.PrivateKey) {
		return nil, &ConfigError{
			Message:   "encrypted keyfiles are not supported; use an unencrypted hotkey file or supply the seed/phrase directly",
			ConfigKey: "hotkey_file",
		}
	}
	scheme, err := keyfileScheme(&kf)
	if err != nil {
		return nil, err
	}
	var kp *Keypair
	switch {
	case strings.TrimSpace(kf.SecretPhrase) != "":
		kp, err = KeypairFromMnemonic(kf.SecretPhrase, "", scheme)
	case strings.TrimSpace(kf.SecretSeed) != "":
		seedHex := strings.TrimSpace(kf.SecretSeed)
		seedHex = strings.TrimPrefix(strings.TrimPrefix(seedHex, "0x"), "0X")
		raw, decErr := hex.DecodeString(seedHex)
		if decErr != nil {
			return nil, &ConfigError{Message: fmt.Sprintf("invalid secretSeed hex: %v", decErr), ConfigKey: "hotkey_file"}
		}
		kp, err = KeypairFromSeed(raw, scheme)
	case strings.TrimSpace(kf.PrivateKey) != "":
		privHex := strings.TrimSpace(kf.PrivateKey)
		privHex = strings.TrimPrefix(strings.TrimPrefix(privHex, "0x"), "0X")
		raw, decErr := hex.DecodeString(privHex)
		if decErr != nil {
			return nil, &ConfigError{Message: fmt.Sprintf("invalid privateKey hex: %v", decErr), ConfigKey: "hotkey_file"}
		}
		if scheme == SchemeEd25519 && len(raw) == ed25519.PrivateKeySize {
			kp, err = KeypairFromSeed(raw[:ed25519.SeedSize], SchemeEd25519)
		} else {
			kp, err = KeypairFromSeed(raw, scheme)
		}
	default:
		return nil, &ConfigError{
			Message:   "hotkey keyfile has no secret material (address-only keyfiles cannot sign)",
			ConfigKey: "hotkey_file",
		}
	}
	if err != nil {
		return nil, err
	}
	if recorded := strings.TrimSpace(kf.SS58Address); recorded != "" {
		if err := ValidateSS58(recorded); err != nil {
			return nil, &ConfigError{
				Message:   fmt.Sprintf("keyfile ss58Address %q is invalid: %v", recorded, err),
				ConfigKey: "hotkey_file",
			}
		}
		if recorded != kp.SS58Address() {
			return nil, &ConfigError{
				Message:   fmt.Sprintf("keyfile ss58Address %s does not match derived address %s", recorded, kp.SS58Address()),
				ConfigKey: "hotkey_file",
			}
		}
	}
	return kp, nil
}

func keyfileScheme(kf *keyfileJSON) (Scheme, error) {
	if s := strings.TrimSpace(kf.SigningScheme); s != "" {
		return ParseScheme(strings.ToLower(s))
	}
	raw := strings.TrimSpace(string(kf.CryptoType))
	if raw == "" || raw == "null" {
		// Legacy keyfiles may omit cryptoType; Bittensor hotkeys are sr25519 by default.
		return SchemeSr25519, nil
	}
	codeStr := raw
	if strings.HasPrefix(raw, `"`) {
		var s string
		if err := json.Unmarshal(kf.CryptoType, &s); err != nil {
			return "", &ConfigError{Message: fmt.Sprintf("invalid cryptoType %s", raw), ConfigKey: "hotkey_file"}
		}
		codeStr = s
	}
	code, err := strconv.Atoi(strings.TrimSpace(codeStr))
	if err != nil {
		return "", &ConfigError{Message: fmt.Sprintf("invalid cryptoType %s", raw), ConfigKey: "hotkey_file"}
	}
	switch code {
	case 0:
		return SchemeEd25519, nil
	case 1:
		return SchemeSr25519, nil
	case 4, 6:
		return "", &ConfigError{
			Message:   fmt.Sprintf("cryptoType %d is a hashed key, which is not supported for btauth/1 in the Go SDK", code),
			ConfigKey: "hotkey_file",
		}
	case 2:
		return "", &ConfigError{
			Message:   "cryptoType 2 (ecdsa) is not supported for btauth/1; use sr25519 or ed25519",
			ConfigKey: "hotkey_file",
		}
	case 7, 8, 9, 10, 11, 12:
		return "", &ConfigError{
			Message:   fmt.Sprintf("cryptoType %d is a post-quantum key, which is not supported for btauth/1 HTTP auth", code),
			ConfigKey: "hotkey_file",
		}
	default:
		return "", &ConfigError{
			Message:   fmt.Sprintf("unsupported keyfile cryptoType %d", code),
			ConfigKey: "hotkey_file",
		}
	}
}

// LoadKeyfile loads an unencrypted Bittensor hotkey JSON keyfile.
func LoadKeyfile(path string) (*Keypair, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, &ConfigError{Message: "hotkey keyfile path is empty", ConfigKey: "hotkey_file"}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, &ConfigError{
			Message:   fmt.Sprintf("failed to read hotkey keyfile: %v", err),
			ConfigKey: "hotkey_file",
		}
	}
	return ParseKeyfile(data)
}

// LoadWalletKeypair loads <root>/<wallet>/hotkeys/<hotkey>. root defaults to
// ~/.bittensor/wallets; empty wallet and hotkey default to "default".
func LoadWalletKeypair(root, wallet, hotkey string) (*Keypair, error) {
	if strings.TrimSpace(root) == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return nil, &ConfigError{Message: fmt.Sprintf("cannot determine home directory: %v", err), ConfigKey: "wallet_path"}
		}
		root = filepath.Join(home, defaultBittensorWalletPath)
	}
	wallet = strings.TrimSpace(wallet)
	hotkey = strings.TrimSpace(hotkey)
	if wallet == "" {
		wallet = "default"
	}
	if hotkey == "" {
		hotkey = "default"
	}
	path := filepath.Join(root, wallet, "hotkeys", hotkey)
	return LoadKeyfile(path)
}

// splitWalletSpec splits "wallet/hotkey" into its parts; a bare name uses the
// "default" hotkey.
func splitWalletSpec(spec string) (wallet, hotkey string) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return "default", "default"
	}
	if before, after, ok := strings.Cut(spec, "/"); ok {
		if strings.TrimSpace(before) == "" {
			before = "default"
		}
		if strings.TrimSpace(after) == "" {
			after = "default"
		}
		return strings.TrimSpace(before), strings.TrimSpace(after)
	}
	return spec, "default"
}
