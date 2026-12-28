package targon

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
)

func isolateTargonEnv(t *testing.T) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	for _, key := range []string{
		"TARGON_API_KEY", "TARGON_ORG", "TARGON_PROFILE", "TARGON_BASE_URL",
		"TARGON_HOTKEY", "TARGON_HOTKEY_SCHEME", "TARGON_WALLET", "TARGON_WALLET_PATH",
		"TARGON_HOTKEY_FILE", "TARGON_SERVICE_HOTKEY", "TARGON_RECEIVER",
		"TARGON_SERVICE_DOCUMENT_URL", "TARGON_BALANCE_URL",
	} {
		t.Setenv(key, "")
	}
}

// testServiceDocument serves a minimal valid gamma service document published
// by publisher so signed gamma calls can validate their receiver without a
// live network.
func testServiceDocument(t *testing.T, publisher string) *httptest.Server {
	t.Helper()
	body := `{"version":1,"name":"test","publishers":[{"netuid":4,"hotkey":"` + publisher + `"}],"payments":[{"type":"gamma","signature":"btauth/1","balance":"https://example.com/balance"}]}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func newHotkeyTestClient(t *testing.T, baseURL string, opts ...Option) *Client {
	t.Helper()
	isolateTargonEnv(t)
	docSrv := testServiceDocument(t, bobSS58)
	all := append([]Option{
		WithHotkeyURI("//Alice"),
		WithReceiver(bobSS58), // //Bob as receiver
		WithServiceDocumentURL(docSrv.URL + "/gamma.json"),
	}, opts...)
	c, err := New(Config{
		BaseURL: baseURL,
		Timeout: 5 * time.Second,
	}, all...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return c
}

// verifySignedHTTP checks the btauth/1 headers on a received request against
// the exact method, wire target (path+query), and body bytes on the wire.
func verifySignedHTTP(t *testing.T, r *http.Request, body []byte) []string {
	t.Helper()
	if got := r.Header.Get(HeaderBittensorVersion); got != BTAuthVersion {
		t.Errorf("X-Bittensor-Version=%q", got)
	}
	hotkey := r.Header.Get(HeaderBittensorHotkey)
	if hotkey == "" {
		t.Errorf("missing %s", HeaderBittensorHotkey)
		return nil
	}
	nonceStr := r.Header.Get(HeaderBittensorNonce)
	nonce, err := strconv.ParseInt(nonceStr, 10, 64)
	if err != nil {
		t.Errorf("X-Bittensor-Nonce=%q: %v", nonceStr, err)
	}
	scheme := Scheme(r.Header.Get(HeaderBittensorCrypto))
	if scheme == "" {
		scheme = SchemeSr25519
	}
	sig := r.Header.Get(HeaderBittensorSignature)
	if !strings.HasPrefix(sig, "0x") {
		t.Errorf("signature must start with 0x: %q", sig)
	}
	if sig != strings.ToLower(sig) {
		t.Errorf("signature must be lowercase hex: %q", sig)
	}
	acct, err := SS58Decode(hotkey)
	if err != nil {
		t.Errorf("hotkey ss58: %v", err)
		return nil
	}
	payload := BuildPayload(scheme, r.Method, r.RequestURI, body, nonce, hotkey, r.Header.Get(HeaderBittensorReceiver))
	switch scheme {
	case SchemeSr25519:
		if err := verifySr25519Signature(acct.PublicKey, payload, sig); err != nil {
			t.Errorf("sr25519 signature verification failed: %v (payload=%q)", err, payload)
		}
	case SchemeEd25519:
		raw, err := hex.DecodeString(strings.TrimPrefix(sig, "0x"))
		if err != nil || len(raw) != ed25519.SignatureSize {
			t.Errorf("ed25519 signature hex: %v", err)
			return nil
		}
		if !ed25519.Verify(ed25519.PublicKey(acct.PublicKey[:]), payload, raw) {
			t.Errorf("ed25519 signature verification failed (payload=%q)", payload)
		}
	default:
		t.Errorf("unexpected scheme header %q", scheme)
	}
	return []string{nonceStr}
}

func TestSignRequestHeadersAndUnboundReceiver(t *testing.T) {
	kp, err := KeypairFromURI("//Alice", SchemeSr25519)
	if err != nil {
		t.Fatal(err)
	}
	headers, err := SignRequest(kp, "post", "/generate?stream=false", []byte(`{"prompt": "hello"}`), 1752076800000000000, "")
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := headers[HeaderBittensorCrypto]; ok {
		t.Fatalf("sr25519 must omit crypto header: %+v", headers)
	}
	if _, ok := headers[HeaderBittensorReceiver]; ok {
		t.Fatalf("unbound request must omit receiver header: %+v", headers)
	}
	if headers[HeaderBittensorVersion] != "1" ||
		headers[HeaderBittensorHotkey] != "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY" ||
		headers[HeaderBittensorNonce] != "1752076800000000000" {
		t.Fatalf("headers: %+v", headers)
	}
	payload := BuildPayload(SchemeSr25519, "POST", "/generate?stream=false", []byte(`{"prompt": "hello"}`), 1752076800000000000, "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY", "")
	if !strings.HasSuffix(string(payload), "\n-") {
		t.Fatalf("unbound payload must end with -: %q", payload)
	}
}

func TestSignRequestEmptyBodyHash(t *testing.T) {
	payload := string(BuildPayload(SchemeSr25519, "GET", "/me/balance", nil, 1, "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY", ""))
	lines := strings.Split(payload, "\n")
	if len(lines) != 8 {
		t.Fatalf("expected 8 lines, got %d: %q", len(lines), payload)
	}
	want := "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
	if lines[4] != want {
		t.Fatalf("empty body hash: got %s want %s", lines[4], want)
	}
}

func TestNonceSourceStrictlyIncreasing(t *testing.T) {
	var src nonceSource
	prev := int64(0)
	for range 100 {
		v := src.next(1000)
		if v <= prev {
			t.Fatalf("nonce not increasing: %d after %d", v, prev)
		}
		prev = v
	}
	if v := src.next(5000); v != 5000 {
		t.Fatalf("clock advance: got %d want 5000", v)
	}
}

func TestDoSignedSignsExactWireTargetAndBody(t *testing.T) {
	body := map[string]any{"prompt": "hello", "n": 1}
	var got *http.Request
	var gotBody []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r
		gotBody, _ = io.ReadAll(r.Body)
		verifySignedHTTP(t, r, gotBody)
		if gotAuth := r.Header.Get("Authorization"); gotAuth != "" {
			t.Errorf("signed request must not carry Authorization: %q", gotAuth)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL)
	var out map[string]bool
	if err := c.Gamma.DoSigned(context.Background(), "post", "/a b", url.Values{"q": {"1&2"}}, body, &out); err != nil {
		t.Fatal(err)
	}
	if !out["ok"] {
		t.Fatalf("out: %+v", out)
	}
	if got.RequestURI != "/a%20b?q=1%262" {
		t.Fatalf("wire target: %q", got.RequestURI)
	}
	wantJSON, _ := json.Marshal(body)
	if string(gotBody) != string(wantJSON) {
		t.Fatalf("wire body: got %q want %q", gotBody, wantJSON)
	}
	sum := sha256.Sum256(gotBody)
	if !strings.Contains(string(BuildPayload(SchemeSr25519, got.Method, got.RequestURI, gotBody, 0, "", "")), hex.EncodeToString(sum[:])) {
		t.Fatal("body hash mismatch")
	}
}

func TestDoSignedPreservesEncodedPath(t *testing.T) {
	var gotURI string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotURI = r.RequestURI
		verifySignedHTTP(t, r, nil)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL)
	if err := c.Gamma.DoSigned(context.Background(), http.MethodGet, "/a%20b/c?x=1%262", nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if gotURI != "/a%20b/c?x=1%262" {
		t.Fatalf("request URI: %q", gotURI)
	}
}

func TestSignedPostNotAutoRetried(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		body, _ := io.ReadAll(r.Body)
		verifySignedHTTP(t, r, body)
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"error":"unavailable","reason":"AUTH_UNAVAILABLE"}`))
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL)
	err := c.Gamma.DoSigned(context.Background(), http.MethodPost, "/paid", nil, map[string]string{"x": "y"}, nil)
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 APIError, got %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("signed POST must not be retried: calls=%d", calls.Load())
	}
}

func TestSignedGetRetryReSignsWithFreshNonce(t *testing.T) {
	var mu sync.Mutex
	var nonces []string
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		mu.Lock()
		nonces = append(nonces, verifySignedHTTP(t, r, nil)...)
		mu.Unlock()
		if n == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":"unavailable","reason":"AUTH_UNAVAILABLE"}`))
			return
		}
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL)
	var out map[string]bool
	if err := c.Gamma.DoSigned(context.Background(), http.MethodGet, "/me/balance", nil, nil, &out); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 {
		t.Fatalf("expected 2 attempts, got %d", calls.Load())
	}
	if len(nonces) != 2 || nonces[0] == nonces[1] {
		t.Fatalf("expected two distinct nonces, got %v", nonces)
	}
}

func TestSignedRedirectIsSurfacedNotFollowed(t *testing.T) {
	var followed atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/redirect":
			http.Redirect(w, r, "/other", http.StatusFound)
		default:
			followed.Add(1)
			_, _ = w.Write([]byte(`{}`))
		}
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL)
	err := c.Gamma.DoSigned(context.Background(), http.MethodGet, "/redirect", nil, nil, nil)
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusFound {
		t.Fatalf("expected 302 APIError, got %v", err)
	}
	if followed.Load() != 0 {
		t.Fatalf("signed redirect was followed: %d", followed.Load())
	}
}

func TestHotkeyModeDefaultsOrgAndOmitsAuthorization(t *testing.T) {
	var gotPath, gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotAuth = r.Header.Get("Authorization")
		verifySignedHTTP(t, r, nil)
		_, _ = w.Write([]byte(`{"items":[]}`))
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL)
	alice := "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
	if c.Org() != alice {
		t.Fatalf("default org: got %q want %q", c.Org(), alice)
	}
	if c.Config().Receiver != "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty" {
		t.Fatalf("receiver: %q", c.Config().Receiver)
	}
	if _, err := c.Projects.List(context.Background(), Page{}); err != nil {
		t.Fatal(err)
	}
	if gotPath != "/tha/v3/orgs/"+alice+"/projects" {
		t.Fatalf("path: %q", gotPath)
	}
	if gotAuth != "" {
		t.Fatalf("hotkey mode must omit Authorization, got %q", gotAuth)
	}
}

func TestOrgOverrideInHotkeyMode(t *testing.T) {
	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_, _ = w.Write([]byte(`{"items":[]}`))
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL)
	c.cfg.Org = "acme"
	if _, err := c.Projects.List(context.Background(), Page{}); err != nil {
		t.Fatal(err)
	}
	if gotPath != "/tha/v3/orgs/acme/projects" {
		t.Fatalf("path: %q", gotPath)
	}
}

func TestAPIKeyAndHotkeyNeverSendBothHeaders(t *testing.T) {
	isolateTargonEnv(t)
	docSrv := testServiceDocument(t, bobSS58)
	var mu sync.Mutex
	seen := map[string]http.Header{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen[r.URL.Path] = r.Header.Clone()
		mu.Unlock()
		if r.URL.Path == "/balance" {
			verifySignedHTTP(t, r, nil)
		}
		_, _ = w.Write([]byte(`{"items":[],"hotkey":"5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY","remaining_usd":"1.00"}`))
	}))
	defer srv.Close()
	c, err := New(Config{
		APIKey:  "test-key",
		Org:     "acme",
		BaseURL: srv.URL,
		Timeout: 5 * time.Second,
	}, WithHotkeyURI("//Alice"), WithReceiver(bobSS58), WithBalanceURL(srv.URL+"/balance"), WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := c.Projects.List(context.Background(), Page{}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Gamma.Balance(context.Background()); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	apiHeaders := seen["/tha/v3/orgs/acme/projects"]
	if apiHeaders.Get("Authorization") != "Bearer test-key" {
		t.Fatalf("bearer mode Authorization: %q", apiHeaders.Get("Authorization"))
	}
	if apiHeaders.Get(HeaderBittensorSignature) != "" {
		t.Fatalf("bearer request must not carry btauth headers: %+v", apiHeaders)
	}
	balHeaders := seen["/balance"]
	if balHeaders.Get("Authorization") != "" {
		t.Fatalf("signed request must not carry Authorization: %q", balHeaders.Get("Authorization"))
	}
	if balHeaders.Get(HeaderBittensorSignature) == "" {
		t.Fatalf("signed balance request missing signature: %+v", balHeaders)
	}
}

func TestSignedEd25519RequestOverWire(t *testing.T) {
	isolateTargonEnv(t)
	docSrv := testServiceDocument(t, bobSS58)
	seed, _ := hex.DecodeString("abf8e5bdbe30c65656c0a3cbd181ff8a56294a69dfedd27982aace4a76909115")
	kp, err := KeypairFromSeed(seed, SchemeEd25519)
	if err != nil {
		t.Fatal(err)
	}
	var schemeHeader string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		schemeHeader = r.Header.Get(HeaderBittensorCrypto)
		verifySignedHTTP(t, r, nil)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()
	c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second}, WithKeypair(kp), WithReceiver(bobSS58), WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if err := c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if schemeHeader != string(SchemeEd25519) {
		t.Fatalf("crypto header: %q", schemeHeader)
	}
}

func TestClockInjectionProducesMonotonicNonces(t *testing.T) {
	var mu sync.Mutex
	var nonces []int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n, _ := strconv.ParseInt(r.Header.Get(HeaderBittensorNonce), 10, 64)
		mu.Lock()
		nonces = append(nonces, n)
		mu.Unlock()
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()
	fixed := time.Unix(0, 1752076800000000000)
	c := newHotkeyTestClient(t, srv.URL, WithClock(func() time.Time { return fixed }))
	for range 2 {
		if err := c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil); err != nil {
			t.Fatal(err)
		}
	}
	if len(nonces) != 2 || nonces[0] != 1752076800000000000 || nonces[1] != 1752076800000000001 {
		t.Fatalf("nonces: %v", nonces)
	}
}

func TestExperimentalSignedWebSocketUpgrade(t *testing.T) {
	isolateTargonEnv(t)
	for _, tc := range []struct {
		name string
		opts []Option
		cfg  Config
	}{
		{name: "hotkey-mode", cfg: Config{}},
		{name: "api-key-and-hotkey", cfg: Config{APIKey: "test-key", Org: "acme"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			headersCh := make(chan http.Header, 1)
			uriCh := make(chan string, 1)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				verifySignedHTTP(t, r, body)
				headersCh <- r.Header.Clone()
				uriCh <- r.RequestURI
				conn, err := websocket.Accept(w, r, nil)
				if err != nil {
					return
				}
				conn.Close(websocket.StatusNormalClosure, "")
			}))
			defer srv.Close()
			docSrv := testServiceDocument(t, bobSS58)
			cfg := tc.cfg
			cfg.BaseURL = srv.URL
			cfg.Timeout = 5 * time.Second
			opts := []Option{
				WithHotkeyURI("//Alice"),
				WithReceiver(bobSS58),
				WithServiceDocumentURL(docSrv.URL + "/gamma.json"),
			}
			c, err := New(cfg, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			conn, err := c.Sandboxes.Terminals.Connect(ctx, "wrk-1", "term-1", ConnectTerminalOptions{Signed: true})
			if err != nil {
				t.Fatal(err)
			}
			_ = conn.Close()
			select {
			case uri := <-uriCh:
				if !strings.HasSuffix(uri, "/workloads/wrk-1/terminals/term-1/ws") {
					t.Fatalf("upgrade target: %q", uri)
				}
			case <-time.After(time.Second):
				t.Fatal("no websocket upgrade received")
			}
			headers := <-headersCh
			if headers.Get(HeaderBittensorSignature) == "" {
				t.Fatalf("upgrade request missing signature headers: %+v", headers)
			}
			if headers.Get("Authorization") != "" {
				t.Fatalf("signed upgrade must not carry Authorization: %q", headers.Get("Authorization"))
			}
		})
	}
}

func TestDoSignedResolvesReceiverFromDocument(t *testing.T) {
	t.Run("explicit receiver must be a publisher", func(t *testing.T) {
		isolateTargonEnv(t)
		docSrv := testServiceDocument(t, aliceSS58)
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			_, _ = w.Write([]byte(`{}`))
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second},
			WithHotkeyURI("//Alice"),
			WithReceiver(bobSS58),
			WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		err = c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil)
		var ce *ConfigError
		if !errors.As(err, &ce) || ce.ConfigKey != "receiver" {
			t.Fatalf("expected receiver ConfigError, got %v", err)
		}
		if calls.Load() != 0 {
			t.Fatalf("request must not be sent when receiver validation fails: calls=%d", calls.Load())
		}
	})

	t.Run("unset receiver adopts sole publisher", func(t *testing.T) {
		isolateTargonEnv(t)
		docSrv := testServiceDocument(t, aliceSS58)
		var gotReceiver string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotReceiver = r.Header.Get(HeaderBittensorReceiver)
			verifySignedHTTP(t, r, nil)
			_, _ = w.Write([]byte(`{}`))
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second},
			WithHotkeyURI("//Alice"),
			WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		if err := c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil); err != nil {
			t.Fatal(err)
		}
		if gotReceiver != aliceSS58 {
			t.Fatalf("receiver header: got %q want %q", gotReceiver, aliceSS58)
		}
	})

	t.Run("multiple publishers require explicit receiver", func(t *testing.T) {
		isolateTargonEnv(t)
		body := `{"version":1,"publishers":[{"netuid":4,"hotkey":"` + aliceSS58 + `"},{"netuid":4,"hotkey":"` + bobSS58 + `"}],"payments":[{"type":"gamma","signature":"btauth/1","balance":"https://example.com/balance"}]}`
		docSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(body))
		}))
		defer docSrv.Close()
		c, err := New(Config{BaseURL: "http://127.0.0.1:1", Timeout: time.Second},
			WithHotkeyURI("//Alice"),
			WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		err = c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil)
		var ce *ConfigError
		if !errors.As(err, &ce) || ce.ConfigKey != "receiver" {
			t.Fatalf("expected receiver ConfigError, got %v", err)
		}
	})
}

func TestSignedWebSocketUpgrade401PreservesReason(t *testing.T) {
	isolateTargonEnv(t)
	docSrv := testServiceDocument(t, bobSS58)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		verifySignedHTTP(t, r, nil)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":"Signature nonce is outside the accepted time window","reason":"STALE_SIGNATURE"}`))
	}))
	defer srv.Close()
	c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second},
		WithHotkeyURI("//Alice"),
		WithReceiver(bobSS58),
		WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, err = c.Sandboxes.Terminals.Connect(ctx, "wrk-1", "term-1", ConnectTerminalOptions{Signed: true})
	if err == nil {
		t.Fatal("expected 401 error")
	}
	var authErr *AuthenticationError
	if !errors.As(err, &authErr) || authErr.Reason != "STALE_SIGNATURE" || authErr.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected AuthenticationError with reason, got %T %v", err, err)
	}
	var ticketErr *AccessTicketError
	if errors.As(err, &ticketErr) {
		t.Fatalf("signed upgrade 401 must not be wrapped as AccessTicketError: %v", err)
	}
}

func TestDoSignedTrustsPinnedReceiverWithoutDocumentFetch(t *testing.T) {
	isolateTargonEnv(t)
	var gotReceiver string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotReceiver = r.Header.Get(HeaderBittensorReceiver)
		verifySignedHTTP(t, r, nil)
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()
	c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second}, WithHotkeyURI("//Alice"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if err := c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	if gotReceiver != DefaultServiceHotkey {
		t.Fatalf("receiver header: got %q want pinned %q", gotReceiver, DefaultServiceHotkey)
	}
	if c.Config().ServiceDocumentURL != DefaultServiceDocumentURL {
		t.Fatalf("default doc URL: %q", c.Config().ServiceDocumentURL)
	}
}

func TestSignedWebSocketTrustsPinnedReceiverWithoutDocumentFetch(t *testing.T) {
	isolateTargonEnv(t)
	var gotReceiver string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotReceiver = r.Header.Get(HeaderBittensorReceiver)
		verifySignedHTTP(t, r, nil)
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		conn.Close(websocket.StatusNormalClosure, "")
	}))
	defer srv.Close()
	c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second}, WithHotkeyURI("//Alice"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	conn, err := c.Sandboxes.Terminals.Connect(ctx, "wrk-1", "term-1", ConnectTerminalOptions{Signed: true})
	if err != nil {
		t.Fatal(err)
	}
	_ = conn.Close()
	if gotReceiver != DefaultServiceHotkey {
		t.Fatalf("receiver header: got %q want pinned %q", gotReceiver, DefaultServiceHotkey)
	}
}

func TestDoSignedValidatesPinnedReceiverAgainstCachedDocument(t *testing.T) {
	isolateTargonEnv(t)
	run := func(t *testing.T, publisher string) (string, error) {
		t.Helper()
		var gotReceiver string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotReceiver = r.Header.Get(HeaderBittensorReceiver)
			verifySignedHTTP(t, r, nil)
			_, _ = w.Write([]byte(`{}`))
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second}, WithHotkeyURI("//Alice"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		// Simulate an earlier ServiceDocument fetch populating the cache for the
		// default service document URL.
		docJSON := `{"version":1,"publishers":[{"netuid":4,"hotkey":"` + publisher + `"}],"payments":[{"type":"gamma","signature":"btauth/1","balance":"https://example.com/balance"}]}`
		doc, err := ParseServiceDocument([]byte(docJSON), DefaultServiceDocumentURL)
		if err != nil {
			t.Fatal(err)
		}
		c.docCache.mu.Lock()
		c.docCache.doc = doc
		c.docCache.url = DefaultServiceDocumentURL
		c.docCache.mu.Unlock()
		err = c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil)
		return gotReceiver, err
	}

	t.Run("cached publisher matches pinned receiver", func(t *testing.T) {
		receiver, err := run(t, DefaultServiceHotkey)
		if err != nil {
			t.Fatal(err)
		}
		if receiver != DefaultServiceHotkey {
			t.Fatalf("receiver header: got %q", receiver)
		}
	})

	t.Run("cached sole publisher adopted", func(t *testing.T) {
		receiver, err := run(t, aliceSS58)
		if err != nil {
			t.Fatal(err)
		}
		if receiver != aliceSS58 {
			t.Fatalf("receiver header: got %q want sole publisher %q", receiver, aliceSS58)
		}
	})

	t.Run("cached multiple publishers require explicit receiver", func(t *testing.T) {
		isolateTargonEnv(t)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			t.Errorf("request must not be sent when cached publishers are ambiguous")
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second}, WithHotkeyURI("//Alice"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		docJSON := `{"version":1,"publishers":[{"netuid":4,"hotkey":"` + aliceSS58 + `"},{"netuid":4,"hotkey":"` + bobSS58 + `"}],"payments":[{"type":"gamma","signature":"btauth/1","balance":"https://example.com/balance"}]}`
		doc, err := ParseServiceDocument([]byte(docJSON), DefaultServiceDocumentURL)
		if err != nil {
			t.Fatal(err)
		}
		c.docCache.mu.Lock()
		c.docCache.doc = doc
		c.docCache.url = DefaultServiceDocumentURL
		c.docCache.mu.Unlock()
		err = c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil)
		var ce *ConfigError
		if !errors.As(err, &ce) || ce.ConfigKey != "receiver" {
			t.Fatalf("expected receiver ConfigError, got %v", err)
		}
	})
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

type trackingBody struct {
	io.Reader
	closed atomic.Bool
}

func (b *trackingBody) Close() error {
	b.closed.Store(true)
	return nil
}

func TestSignedTransportClosesOriginalBody(t *testing.T) {
	isolateTargonEnv(t)
	kp, err := KeypairFromURI("//Alice", SchemeSr25519)
	if err != nil {
		t.Fatal(err)
	}
	var bodySeen string
	rt := &btauthTransport{
		base: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			raw, _ := io.ReadAll(req.Body)
			bodySeen = string(raw)
			nonce, _ := strconv.ParseInt(req.Header.Get(HeaderBittensorNonce), 10, 64)
			payload := BuildPayload(SchemeSr25519, req.Method, req.URL.RequestURI(), raw, nonce, aliceSS58, DefaultServiceHotkey)
			acct, err := SS58Decode(aliceSS58)
			if err != nil {
				t.Errorf("decode alice: %v", err)
			}
			if err := verifySr25519Signature(acct.PublicKey, payload, req.Header.Get(HeaderBittensorSignature)); err != nil {
				t.Errorf("signature: %v", err)
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{}`)),
				Request:    req,
			}, nil
		}),
		signer:   kp,
		receiver: DefaultServiceHotkey,
		nonces:   &nonceSource{},
	}
	tb := &trackingBody{Reader: strings.NewReader(`{"a":1}`)}
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, "https://example.com/paid", tb)
	if err != nil {
		t.Fatal(err)
	}
	// Exercise the GetBody path: requestBodyBytes reads a fresh copy from
	// GetBody and must still close the caller's original req.Body.
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(strings.NewReader(`{"a":1}`)), nil
	}
	resp, err := rt.RoundTrip(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if bodySeen != `{"a":1}` {
		t.Fatalf("wire body: %q", bodySeen)
	}
	if !tb.closed.Load() {
		t.Fatal("original request body was not closed")
	}
}

func TestHotkeyModeRegularCallValidatesReceiver(t *testing.T) {
	t.Run("explicit receiver must be a publisher", func(t *testing.T) {
		isolateTargonEnv(t)
		docSrv := testServiceDocument(t, bobSS58)
		var hits atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			_, _ = w.Write([]byte(`{"items":[]}`))
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second},
			WithHotkeyURI("//Alice"),
			WithReceiver(aliceSS58),
			WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		_, err = c.Projects.List(context.Background(), Page{})
		var ce *ConfigError
		if !errors.As(err, &ce) || ce.ConfigKey != "receiver" {
			t.Fatalf("expected receiver ConfigError, got %T %v", err, err)
		}
		if hits.Load() != 0 {
			t.Fatalf("API server must not be called when receiver validation fails: hits=%d", hits.Load())
		}
	})

	t.Run("cached sole publisher adopted for regular call", func(t *testing.T) {
		isolateTargonEnv(t)
		var gotReceiver string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotReceiver = r.Header.Get(HeaderBittensorReceiver)
			verifySignedHTTP(t, r, nil)
			_, _ = w.Write([]byte(`{"items":[]}`))
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second}, WithHotkeyURI("//Alice"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		docJSON := `{"version":1,"publishers":[{"netuid":4,"hotkey":"` + bobSS58 + `"}],"payments":[{"type":"gamma","signature":"btauth/1","balance":"https://example.com/balance"}]}`
		doc, err := ParseServiceDocument([]byte(docJSON), DefaultServiceDocumentURL)
		if err != nil {
			t.Fatal(err)
		}
		c.docCache.mu.Lock()
		c.docCache.doc = doc
		c.docCache.url = DefaultServiceDocumentURL
		c.docCache.mu.Unlock()
		if _, err := c.Projects.List(context.Background(), Page{}); err != nil {
			t.Fatal(err)
		}
		if gotReceiver != bobSS58 {
			t.Fatalf("receiver header: got %q want %q", gotReceiver, bobSS58)
		}
	})

	t.Run("cached multiple publishers rejected for regular call", func(t *testing.T) {
		isolateTargonEnv(t)
		var hits atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			_, _ = w.Write([]byte(`{"items":[]}`))
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second}, WithHotkeyURI("//Alice"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		docJSON := `{"version":1,"publishers":[{"netuid":4,"hotkey":"` + aliceSS58 + `"},{"netuid":4,"hotkey":"` + bobSS58 + `"}],"payments":[{"type":"gamma","signature":"btauth/1","balance":"https://example.com/balance"}]}`
		doc, err := ParseServiceDocument([]byte(docJSON), DefaultServiceDocumentURL)
		if err != nil {
			t.Fatal(err)
		}
		c.docCache.mu.Lock()
		c.docCache.doc = doc
		c.docCache.url = DefaultServiceDocumentURL
		c.docCache.mu.Unlock()
		_, err = c.Projects.List(context.Background(), Page{})
		var ce *ConfigError
		if !errors.As(err, &ce) || ce.ConfigKey != "receiver" {
			t.Fatalf("expected receiver ConfigError, got %T %v", err, err)
		}
		if hits.Load() != 0 {
			t.Fatalf("API server must not be called when cached publishers are ambiguous: hits=%d", hits.Load())
		}
	})
}

func TestHotkeyModeRegularCallRedirectIsAPIError(t *testing.T) {
	cases := []struct {
		name       string
		status     int
		contentTyp string
		body       string
		location   string
	}{
		{name: "empty 307", status: http.StatusTemporaryRedirect, location: "/next"},
		{name: "html 302", status: http.StatusFound, contentTyp: "text/html", body: "<html>moved</html>", location: "/next"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var followed atomic.Int32
			var srv *httptest.Server
			srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/next" {
					followed.Add(1)
					_, _ = w.Write([]byte(`{"items":[]}`))
					return
				}
				if tc.contentTyp != "" {
					w.Header().Set("Content-Type", tc.contentTyp)
				}
				w.Header().Set("Location", tc.location)
				w.WriteHeader(tc.status)
				if tc.body != "" {
					_, _ = w.Write([]byte(tc.body))
				}
			}))
			defer srv.Close()
			c := newHotkeyTestClient(t, srv.URL)
			_, err := c.Projects.List(context.Background(), Page{})
			var apiErr *APIError
			if !errors.As(err, &apiErr) || apiErr.StatusCode != tc.status {
				t.Fatalf("expected APIError %d, got %T %v", tc.status, err, err)
			}
			wantMsg := "request was redirected (" + strconv.Itoa(tc.status) + ") to " + tc.location
			if apiErr.Message != wantMsg {
				t.Fatalf("message: got %q want %q", apiErr.Message, wantMsg)
			}
			if followed.Load() != 0 {
				t.Fatalf("redirect was followed: %d", followed.Load())
			}
		})
	}

	t.Run("stream and getText", func(t *testing.T) {
		var followed atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/next" {
				followed.Add(1)
				_, _ = w.Write([]byte("ok"))
				return
			}
			w.Header().Set("Location", "/next")
			w.WriteHeader(http.StatusFound)
			_, _ = w.Write([]byte("redirect body"))
		}))
		defer srv.Close()
		c := newHotkeyTestClient(t, srv.URL)
		_, err := c.stream(context.Background(), http.MethodGet, "/stream", nil)
		var apiErr *APIError
		if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusFound {
			t.Fatalf("stream: expected APIError 302, got %T %v", err, err)
		}
		_, err = c.getText(context.Background(), "/text", nil)
		apiErr = nil
		if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusFound {
			t.Fatalf("getText: expected APIError 302, got %T %v", err, err)
		}
		if followed.Load() != 0 {
			t.Fatalf("redirect was followed: %d", followed.Load())
		}
	})
}

func TestSignedWebSocketUpgradeRedirectNotFollowed(t *testing.T) {
	isolateTargonEnv(t)
	docSrv := testServiceDocument(t, bobSS58)
	var followed atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/other") {
			followed.Add(1)
			_, _ = w.Write([]byte(`{}`))
			return
		}
		w.Header().Set("Location", "/other")
		w.WriteHeader(http.StatusFound)
	}))
	defer srv.Close()
	c, err := New(Config{APIKey: "test-key", Org: "acme", BaseURL: srv.URL, Timeout: 5 * time.Second},
		WithHotkeyURI("//Alice"),
		WithReceiver(bobSS58),
		WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, err = c.Sandboxes.Terminals.Connect(ctx, "wrk-1", "term-1", ConnectTerminalOptions{Signed: true})
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != http.StatusFound {
		t.Fatalf("expected APIError 302, got %T %v", err, err)
	}
	if followed.Load() != 0 {
		t.Fatalf("signed upgrade redirect was followed: %d", followed.Load())
	}
}

func TestAuthOriginTransportOnlyForwardsBearerToBaseOrigin(t *testing.T) {
	var gotAuth string
	base := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		gotAuth = req.Header.Get("Authorization")
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{}`)),
			Request:    req,
		}, nil
	})
	rt := newAuthOriginTransport(base, "https://api.targon.com/v1")
	cases := []struct {
		name   string
		target string
		want   string
	}{
		{"same origin", "https://api.targon.com/tha/v3/orgs/x/projects", "Bearer secret"},
		{"same origin default port", "https://api.targon.com:443/tha/v3/orgs/x/projects", "Bearer secret"},
		{"different host", "https://balance.example.com/balance", ""},
		{"subdomain of base host", "https://evil.api.targon.com/balance", ""},
		{"different scheme", "http://api.targon.com/balance", ""},
		{"different port", "https://api.targon.com:8443/balance", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotAuth = ""
			req, err := http.NewRequest(http.MethodGet, tc.target, nil)
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Authorization", "Bearer secret")
			resp, err := rt.RoundTrip(req)
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			if gotAuth != tc.want {
				t.Fatalf("Authorization: got %q want %q", gotAuth, tc.want)
			}
			if req.Header.Get("Authorization") != "Bearer secret" {
				t.Fatal("guard mutated the caller's request headers")
			}
		})
	}

	t.Run("non-canonical header key is stripped", func(t *testing.T) {
		gotAuth = ""
		req, err := http.NewRequest(http.MethodGet, "https://balance.example.com/balance", nil)
		if err != nil {
			t.Fatal(err)
		}
		req.Header["authorization"] = []string{"Bearer secret"}
		resp, err := rt.RoundTrip(req)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if gotAuth != "" {
			t.Fatalf("Authorization: got %q want empty", gotAuth)
		}
	})
}

func TestBearerKeyNotSentToThirdPartyBalanceHost(t *testing.T) {
	isolateTargonEnv(t)
	var mu sync.Mutex
	var thirdPartyHits int
	var thirdPartyAuth []string
	thirdParty := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		thirdPartyHits++
		thirdPartyAuth = append(thirdPartyAuth, r.Header.Get("Authorization"))
		mu.Unlock()
		if r.Header.Get(HeaderBittensorSignature) != "" {
			verifySignedHTTP(t, r, nil)
		}
		_, _ = w.Write([]byte(`{"items":[],"hotkey":"` + aliceSS58 + `","remaining_usd":"1.00"}`))
	}))
	defer thirdParty.Close()

	var apiAuth string
	apiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		apiAuth = r.Header.Get("Authorization")
		_, _ = w.Write([]byte(`{"items":[]}`))
	}))
	defer apiSrv.Close()

	var docAuth string
	docSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		docAuth = r.Header.Get("Authorization")
		_, _ = w.Write([]byte(`{"version":1,"publishers":[{"netuid":4,"hotkey":"` + bobSS58 + `"}],"payments":[{"type":"gamma","signature":"btauth/1","balance":"` + thirdParty.URL + `/balance"}]}`))
	}))
	defer docSrv.Close()

	c, err := New(Config{
		APIKey:  "test-key",
		Org:     "acme",
		BaseURL: apiSrv.URL,
		Timeout: 5 * time.Second,
	}, WithHotkeyURI("//Alice"), WithReceiver(bobSS58), WithServiceDocumentURL(docSrv.URL+"/gamma.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	if _, err := c.Projects.List(context.Background(), Page{}); err != nil {
		t.Fatal(err)
	}
	if apiAuth != "Bearer test-key" {
		t.Fatalf("API base origin should receive bearer, got %q", apiAuth)
	}
	if _, err := c.Gamma.Balance(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Gamma.BalanceFor(context.Background(), bobSS58); err != nil {
		t.Fatal(err)
	}
	if docAuth != "" {
		t.Fatalf("service document host received Authorization %q", docAuth)
	}
	mu.Lock()
	defer mu.Unlock()
	if thirdPartyHits != 2 {
		t.Fatalf("third-party balance hits: got %d want 2", thirdPartyHits)
	}
	for i, auth := range thirdPartyAuth {
		if auth != "" {
			t.Fatalf("third-party balance hit %d received Authorization %q", i, auth)
		}
	}
}

func TestBearerKeyNotForwardedOnCrossOriginRedirect(t *testing.T) {
	isolateTargonEnv(t)
	var mu sync.Mutex
	var landingAuth []string
	thirdParty := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		landingAuth = append(landingAuth, r.Header.Get("Authorization"))
		mu.Unlock()
		_, _ = w.Write([]byte(`{"items":[]}`))
	}))
	defer thirdParty.Close()
	apiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, thirdParty.URL+"/landing", http.StatusFound)
	}))
	defer apiSrv.Close()
	c, err := New(Config{APIKey: "test-key", Org: "acme", BaseURL: apiSrv.URL, Timeout: 5 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := c.Projects.List(context.Background(), Page{}); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(landingAuth) != 1 {
		t.Fatalf("cross-origin redirect hits: got %d want 1", len(landingAuth))
	}
	if landingAuth[0] != "" {
		t.Fatalf("cross-origin redirect target received Authorization %q", landingAuth[0])
	}
}

func TestBearerKeyPreservedOnSameOriginRedirect(t *testing.T) {
	isolateTargonEnv(t)
	var gotAuth string
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/redirected" {
			gotAuth = r.Header.Get("Authorization")
			_, _ = w.Write([]byte(`{"items":[]}`))
			return
		}
		http.Redirect(w, r, srv.URL+"/redirected", http.StatusFound)
	}))
	defer srv.Close()
	c, err := New(Config{APIKey: "test-key", Org: "acme", BaseURL: srv.URL, Timeout: 5 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := c.Projects.List(context.Background(), Page{}); err != nil {
		t.Fatal(err)
	}
	if gotAuth != "Bearer test-key" {
		t.Fatalf("same-origin redirect Authorization: got %q want bearer", gotAuth)
	}
}

func TestHotkeyOnlySignsByDefaultWithoutOptIn(t *testing.T) {
	isolateTargonEnv(t)
	var gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		verifySignedHTTP(t, r, nil)
		_, _ = w.Write([]byte(`{"items":[]}`))
	}))
	defer srv.Close()
	c, err := New(Config{Hotkey: "//Alice", Org: "acme", BaseURL: srv.URL, Timeout: 5 * time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if c.Config().APIKey != "" || c.Signer() == nil {
		t.Fatalf("hotkey-only setup: apiKey=%q signer=%v", c.Config().APIKey, c.Signer())
	}
	if _, err := c.Projects.List(context.Background(), Page{}); err != nil {
		t.Fatal(err)
	}
	if gotAuth != "" {
		t.Fatalf("hotkey-only client sent Authorization %q", gotAuth)
	}
}
