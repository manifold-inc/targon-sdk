package targon

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// btauth/1 protocol constants.
const (
	BTAuthProtocol = "btauth/1"
	BTAuthVersion  = "1"

	HeaderBittensorVersion   = "X-Bittensor-Version"
	HeaderBittensorHotkey    = "X-Bittensor-Hotkey"
	HeaderBittensorReceiver  = "X-Bittensor-Receiver"
	HeaderBittensorNonce     = "X-Bittensor-Nonce"
	HeaderBittensorCrypto    = "X-Bittensor-Crypto"
	HeaderBittensorSignature = "X-Bittensor-Signature"

	// DefaultServiceHotkey is the Targon service hotkey for netuid 4 from the
	// published gamma service document.
	DefaultServiceHotkey = "5ERJLYPFSqWb7pv2NF64AnGjz5dL6DmJrsQ9WjiWy7ANrsJ8"

	// DefaultServiceDocumentURL is Targon's published gamma service document.
	DefaultServiceDocumentURL = "https://targon.com/bittensor/gamma.json"

	// MaxServiceDocumentBytes is the protocol limit for a service document.
	MaxServiceDocumentBytes = 8 << 20
)

// Scheme is a btauth/1 signing scheme.
type Scheme string

const (
	SchemeSr25519 Scheme = "sr25519"
	SchemeEd25519 Scheme = "ed25519"
)

// ParseScheme validates a signing scheme name. Empty defaults to sr25519.
// Hashed and post-quantum schemes are rejected with an actionable error.
func ParseScheme(name string) (Scheme, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", string(SchemeSr25519):
		return SchemeSr25519, nil
	case string(SchemeEd25519):
		return SchemeEd25519, nil
	case "hashed", "hashed-ed25519":
		return "", &ConfigError{
			Message:   "hashed btauth/1 keys are not supported: they require prepare_signer against finalized chain state and are not available in the Go SDK",
			ConfigKey: "hotkey_scheme",
		}
	case "ecdsa":
		return "", &ConfigError{
			Message:   "ecdsa keys are not supported for btauth/1; use sr25519 (default) or ed25519",
			ConfigKey: "hotkey_scheme",
		}
	case "mldsa", "mldsa44", "mldsa65", "mldsa87", "falcon", "falcon512", "slhdsa", "post-quantum":
		return "", &ConfigError{
			Message:   "post-quantum keys are not supported for btauth/1 HTTP auth; use sr25519 (default) or ed25519",
			ConfigKey: "hotkey_scheme",
		}
	default:
		return "", &ConfigError{
			Message:   fmt.Sprintf("unsupported btauth/1 scheme %q: use sr25519 (default) or ed25519", name),
			ConfigKey: "hotkey_scheme",
		}
	}
}

func validateSigningScheme(scheme Scheme) error {
	switch scheme {
	case SchemeSr25519, SchemeEd25519:
		return nil
	case "hashed", "hashed-ed25519":
		return &ConfigError{
			Message:   "hashed btauth/1 keys are not supported: they require prepare_signer against finalized chain state and are not available in the Go SDK",
			ConfigKey: "hotkey_scheme",
		}
	default:
		return &ConfigError{
			Message:   fmt.Sprintf("unsupported btauth/1 signing scheme %q: use sr25519 (default) or ed25519", scheme),
			ConfigKey: "hotkey_scheme",
		}
	}
}

// Signer signs btauth/1 payloads. Implementations must be safe for concurrent use.
type Signer interface {
	// SS58Address is the signer's hotkey address.
	SS58Address() string
	// Scheme is the btauth/1 signing scheme (sr25519 or ed25519).
	Scheme() Scheme
	// Sign returns the 64-byte signature over the exact payload bytes.
	Sign(payload []byte) ([]byte, error)
}

// BuildPayload returns the exact eight-line btauth/1 payload bytes (no trailing
// newline). method is uppercased; target must be the percent-encoded wire form
// (path plus ?query exactly as sent). An empty receiver addresses an unbound
// request with "-".
func BuildPayload(scheme Scheme, method, target string, body []byte, nonce int64, senderSS58, receiverSS58 string) []byte {
	sum := sha256.Sum256(body)
	receiver := receiverSS58
	if receiver == "" {
		receiver = "-"
	}
	lines := []string{
		BTAuthProtocol,
		string(scheme),
		strings.ToUpper(method),
		target,
		hex.EncodeToString(sum[:]),
		strconv.FormatInt(nonce, 10),
		senderSS58,
		receiver,
	}
	return []byte(strings.Join(lines, "\n"))
}

// SignPayload signs exact payload bytes with signer.
func SignPayload(signer Signer, payload []byte) ([]byte, error) {
	if signer == nil {
		return nil, &ConfigError{Message: "hotkey signer is required", ConfigKey: "hotkey"}
	}
	if err := validateSigningScheme(signer.Scheme()); err != nil {
		return nil, err
	}
	sig, err := signer.Sign(payload)
	if err != nil {
		return nil, err
	}
	if len(sig) != 64 {
		return nil, fmt.Errorf("btauth/1: unexpected signature length %d", len(sig))
	}
	return sig, nil
}

// SignRequest builds the btauth/1 payload and returns the X-Bittensor-* headers
// to set on a request with the given method, wire target, and raw body bytes.
// For sr25519, X-Bittensor-Crypto is omitted.
func SignRequest(signer Signer, method, target string, body []byte, nonce int64, receiverSS58 string) (map[string]string, error) {
	if signer == nil {
		return nil, &ConfigError{Message: "hotkey signer is required", ConfigKey: "hotkey"}
	}
	scheme := signer.Scheme()
	if err := validateSigningScheme(scheme); err != nil {
		return nil, err
	}
	payload := BuildPayload(scheme, method, target, body, nonce, signer.SS58Address(), receiverSS58)
	sig, err := signer.Sign(payload)
	if err != nil {
		return nil, err
	}
	if len(sig) != 64 {
		return nil, fmt.Errorf("btauth/1: unexpected signature length %d", len(sig))
	}
	headers := map[string]string{
		HeaderBittensorVersion:   BTAuthVersion,
		HeaderBittensorHotkey:    signer.SS58Address(),
		HeaderBittensorNonce:     strconv.FormatInt(nonce, 10),
		HeaderBittensorSignature: "0x" + hex.EncodeToString(sig),
	}
	if receiverSS58 != "" {
		headers[HeaderBittensorReceiver] = receiverSS58
	}
	if scheme == SchemeEd25519 {
		headers[HeaderBittensorCrypto] = string(SchemeEd25519)
	}
	return headers, nil
}

// nonceSource produces strictly increasing unix-nanosecond nonces so two
// concurrent or same-nanosecond attempts cannot reuse a nonce.
type nonceSource struct {
	last atomic.Int64
}

func (n *nonceSource) next(now int64) int64 {
	for {
		prev := n.last.Load()
		v := now
		if v <= prev {
			v = prev + 1
		}
		if n.last.CompareAndSwap(prev, v) {
			return v
		}
	}
}

// btauthTransport signs each request attempt with a fresh nonce and sends the
// exact bytes that were hashed. It sits below retryTransport so retries re-sign.
type btauthTransport struct {
	base     http.RoundTripper
	signer   Signer
	receiver string
	// resolveReceiver returns the receiver hotkey for this request when the
	// context carries no per-request override (defaults pinned Targon hotkey;
	// validates/adopts against the service document when configured).
	resolveReceiver func(context.Context) (string, error)
	nonces          *nonceSource
	now             func() time.Time
}

func (t *btauthTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	body, err := requestBodyBytes(req)
	// RoundTripper must close the caller's original request body, including on
	// the GetBody path where requestBodyBytes does not consume req.Body.
	if req.Body != nil {
		_ = req.Body.Close()
	}
	if err != nil {
		return nil, err
	}
	out := req.Clone(req.Context())
	out.Header = req.Header.Clone()
	// Signed requests never carry a bearer token alongside btauth headers.
	out.Header.Del("Authorization")
	if body != nil {
		out.Body = io.NopCloser(bytes.NewReader(body))
		out.GetBody = func() (io.ReadCloser, error) {
			return io.NopCloser(bytes.NewReader(body)), nil
		}
		out.ContentLength = int64(len(body))
	}
	method := strings.ToUpper(out.Method)
	out.Method = method

	now := time.Now
	if t.now != nil {
		now = t.now
	}
	nonces := t.nonces
	if nonces == nil {
		nonces = &nonceSource{}
	}
	nonce := nonces.next(now().UnixNano())
	receiver, ok := btauthReceiverFromContext(req.Context())
	if !ok {
		if t.resolveReceiver != nil {
			receiver, err = t.resolveReceiver(req.Context())
			if err != nil {
				return nil, err
			}
		} else {
			receiver = t.receiver
		}
	}
	headers, err := SignRequest(t.signer, method, out.URL.RequestURI(), body, nonce, receiver)
	if err != nil {
		return nil, err
	}
	out.Header.Del(HeaderBittensorCrypto)
	for k, v := range headers {
		out.Header.Set(k, v)
	}
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	return base.RoundTrip(out)
}

type btauthReceiverContextKey struct{}

// withBtauthReceiver overrides the receiver hotkey for one signed request
// (used when the service document selects the publisher).
func withBtauthReceiver(ctx context.Context, receiver string) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, btauthReceiverContextKey{}, receiver)
}

func btauthReceiverFromContext(ctx context.Context) (string, bool) {
	if ctx != nil {
		if v, ok := ctx.Value(btauthReceiverContextKey{}).(string); ok {
			return v, true
		}
	}
	return "", false
}

// requestBodyBytes returns the exact request body bytes and makes sure req can
// be replayed by later attempts.
func requestBodyBytes(req *http.Request) ([]byte, error) {
	if req.Body == nil || req.Body == http.NoBody {
		return nil, nil
	}
	if req.GetBody != nil {
		rc, err := req.GetBody()
		if err != nil {
			return nil, err
		}
		defer rc.Close()
		return io.ReadAll(rc)
	}
	buf, err := io.ReadAll(req.Body)
	req.Body.Close()
	if err != nil {
		return nil, err
	}
	req.Body = io.NopCloser(bytes.NewReader(buf))
	req.ContentLength = int64(len(buf))
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(buf)), nil
	}
	return buf, nil
}
