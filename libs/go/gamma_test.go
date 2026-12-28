package targon

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func decodeErrorSamples(t *testing.T) map[string]struct {
	Status int `json:"status"`
	Body   struct {
		Error  string `json:"error"`
		Reason string `json:"reason"`
	} `json:"body"`
} {
	t.Helper()
	var out map[string]struct {
		Status int `json:"status"`
		Body   struct {
			Error  string `json:"error"`
			Reason string `json:"reason"`
		} `json:"body"`
	}
	if err := json.Unmarshal(readFixture(t, "error-samples.json"), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestBalanceSignedDefaultsAndQuery(t *testing.T) {
	var samples map[string]json.RawMessage
	if err := json.Unmarshal(readFixture(t, "balance-samples.json"), &samples); err != nil {
		t.Fatal(err)
	}
	var got *http.Request
	var gotBody []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r
		gotBody, _ = io.ReadAll(r.Body)
		verifySignedHTTP(t, r, gotBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(samples["full"])
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL, WithBalanceURL(srv.URL+"/balance?existing=1"))
	bal, err := c.Gamma.Balance(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if bal.Hotkey != "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY" ||
		bal.CreditedUSD == nil || *bal.CreditedUSD != "5.00" ||
		bal.UsedUSD == nil || *bal.UsedUSD != "1.25" ||
		bal.RemainingUSD == nil || *bal.RemainingUSD != "3.75" {
		t.Fatalf("balance: %+v", bal)
	}
	if got.Method != http.MethodGet {
		t.Fatalf("method: %s", got.Method)
	}
	if got.URL.Path != "/balance" {
		t.Fatalf("path: %s", got.URL.Path)
	}
	if got.URL.RawQuery != "existing=1&hotkey=5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY" {
		t.Fatalf("query: %q", got.URL.RawQuery)
	}
	if got.Header.Get("Authorization") != "" {
		t.Fatalf("Authorization: %q", got.Header.Get("Authorization"))
	}
}

func TestBalanceForOtherHotkeyIsUnsigned(t *testing.T) {
	var auth, sig string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		sig = r.Header.Get(HeaderBittensorSignature)
		_, _ = w.Write([]byte(`{"hotkey":"5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty","credited_usd":"0.00","used_usd":"0.00","remaining_usd":"0.00"}`))
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL, WithBalanceURL(srv.URL+"/balance"))
	bal, err := c.Gamma.BalanceFor(context.Background(), "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty")
	if err != nil {
		t.Fatal(err)
	}
	if bal.RemainingUSD == nil || *bal.RemainingUSD != "0.00" {
		t.Fatalf("balance: %+v", bal)
	}
	if auth != "" || sig != "" {
		t.Fatalf("unsigned balance must send no credentials: auth=%q sig=%q", auth, sig)
	}
}

func TestBalanceRequiresSigner(t *testing.T) {
	isolateTargonEnv(t)
	c, err := New(Config{APIKey: "k", BaseURL: "http://127.0.0.1:1", Timeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	_, err = c.Gamma.Balance(context.Background())
	var ce *ConfigError
	if !errors.As(err, &ce) || ce.ConfigKey != "hotkey" {
		t.Fatalf("expected hotkey ConfigError, got %v", err)
	}
}

func TestBalanceErrorSamples(t *testing.T) {
	samples := decodeErrorSamples(t)
	for name, sample := range samples {
		t.Run(name, func(t *testing.T) {
			var calls atomic.Int32
			status := sample.Status
			body := map[string]string{"error": sample.Body.Error}
			if sample.Body.Reason != "" {
				body["reason"] = sample.Body.Reason
			}
			rawBody, _ := json.Marshal(body)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				verifySignedHTTP(t, r, nil)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(status)
				_, _ = w.Write(rawBody)
			}))
			defer srv.Close()
			c := newHotkeyTestClient(t, srv.URL, WithBalanceURL(srv.URL+"/balance"))
			_, err := c.Gamma.Balance(context.Background())
			if err == nil {
				t.Fatalf("expected error for status %d", status)
			}
			if calls.Load() != 1 {
				t.Fatalf("expected exactly one call, got %d", calls.Load())
			}
			var apiErr *APIError
			if !errors.As(err, &apiErr) {
				t.Fatalf("expected *APIError, got %T %v", err, err)
			}
			if apiErr.StatusCode != status || apiErr.Message != sample.Body.Error || apiErr.Reason != sample.Body.Reason {
				t.Fatalf("api error: %+v", apiErr)
			}
			switch status {
			case http.StatusPaymentRequired:
				var ib *InsufficientBalanceError
				if !errors.As(err, &ib) || !errors.Is(err, ErrInsufficientBalance) || !IsInsufficientBalance(err) {
					t.Fatalf("expected InsufficientBalanceError, got %T %v", err, err)
				}
				if apiErr.IsRetryable() {
					t.Fatal("402 must not be retryable")
				}
			case http.StatusUnauthorized:
				var authErr *AuthenticationError
				if !errors.As(err, &authErr) || !IsUnauthorized(err) {
					t.Fatalf("expected AuthenticationError, got %T %v", err, err)
				}
				if authErr.Reason != sample.Body.Reason {
					t.Fatalf("401 reason: got %q want %q", authErr.Reason, sample.Body.Reason)
				}
				if sample.Body.Reason != "" && !strings.Contains(err.Error(), sample.Body.Reason) {
					t.Fatalf("401 error text does not preserve reason: %v", err)
				}
			}
		})
	}
}

func TestBalanceReceiverResolutionFromDocument(t *testing.T) {
	docFor := func(publishers []map[string]any, balance string) []byte {
		var doc map[string]any
		if err := json.Unmarshal(readFixture(t, "service-document-relative-urls.json"), &doc); err != nil {
			t.Fatal(err)
		}
		doc["publishers"] = publishers
		doc["payments"] = []map[string]any{{"type": "gamma", "signature": "btauth/1", "balance": balance}}
		data, err := json.Marshal(doc)
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	run := func(t *testing.T, docData []byte, opts ...Option) (*Balance, string, int) {
		t.Helper()
		isolateTargonEnv(t)
		var balanceCalls atomic.Int32
		var gotReceiver string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/services/gamma.json":
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write(docData)
			case "/balance":
				balanceCalls.Add(1)
				verifySignedHTTP(t, r, nil)
				gotReceiver = r.Header.Get(HeaderBittensorReceiver)
				_, _ = w.Write([]byte(`{"hotkey":"5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY","remaining_usd":"2.50"}`))
			default:
				t.Errorf("unexpected path %s", r.URL.Path)
				w.WriteHeader(http.StatusNotFound)
			}
		}))
		t.Cleanup(srv.Close)
		all := append([]Option{WithHotkeyURI("//Alice"), WithServiceDocumentURL(srv.URL + "/services/gamma.json")}, opts...)
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second}, all...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(c.Close)
		bal, err := c.Gamma.Balance(context.Background())
		return bal, gotReceiver, int(balanceCalls.Load())
	}
	alicePub := []map[string]any{{"netuid": 4, "hotkey": aliceSS58}}
	bobPub := []map[string]any{{"netuid": 4, "hotkey": bobSS58}}
	targonPub := []map[string]any{{"netuid": 4, "hotkey": DefaultServiceHotkey}}

	t.Run("adopts sole publisher when receiver unset", func(t *testing.T) {
		bal, receiver, calls := run(t, docFor(alicePub, "/balance"))
		if bal.RemainingUSD == nil || *bal.RemainingUSD != "2.50" || calls != 1 {
			t.Fatalf("balance=%+v calls=%d", bal, calls)
		}
		if receiver != aliceSS58 {
			t.Fatalf("receiver header: got %q want %q", receiver, aliceSS58)
		}
	})

	t.Run("targon default document publisher", func(t *testing.T) {
		bal, receiver, calls := run(t, docFor(targonPub, "/balance"))
		if bal.RemainingUSD == nil || calls != 1 {
			t.Fatalf("balance=%+v calls=%d", bal, calls)
		}
		if receiver != DefaultServiceHotkey {
			t.Fatalf("receiver header: got %q want %q", receiver, DefaultServiceHotkey)
		}
	})

	t.Run("explicit receiver must be a publisher", func(t *testing.T) {
		isolateTargonEnv(t)
		var balanceCalls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/services/gamma.json":
				_, _ = w.Write(docFor(alicePub, "/balance"))
			case "/balance":
				balanceCalls.Add(1)
				_, _ = w.Write([]byte(`{}`))
			default:
				w.WriteHeader(http.StatusNotFound)
			}
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second},
			WithHotkeyURI("//Alice"),
			WithReceiver(DefaultServiceHotkey),
			WithServiceDocumentURL(srv.URL+"/services/gamma.json"))
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close()
		_, err = c.Gamma.Balance(context.Background())
		var ce *ConfigError
		if !errors.As(err, &ce) || ce.ConfigKey != "receiver" {
			t.Fatalf("expected receiver publisher mismatch, got %v", err)
		}
		if balanceCalls.Load() != 0 {
			t.Fatalf("balance must not be called when publisher validation fails")
		}
	})

	t.Run("multiple publishers require explicit receiver", func(t *testing.T) {
		multi := append(append([]map[string]any{}, alicePub...), bobPub...)
		isolateTargonEnv(t)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/services/gamma.json":
				_, _ = w.Write(docFor(multi, "/balance"))
			case "/balance":
				verifySignedHTTP(t, r, nil)
				if got := r.Header.Get(HeaderBittensorReceiver); got != bobSS58 {
					t.Errorf("receiver header: got %q want %q", got, bobSS58)
				}
				_, _ = w.Write([]byte(`{"remaining_usd":"1.00"}`))
			default:
				w.WriteHeader(http.StatusNotFound)
			}
		}))
		defer srv.Close()
		c, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second},
			WithHotkeyURI("//Alice"),
			WithServiceDocumentURL(srv.URL+"/services/gamma.json"))
		if err != nil {
			t.Fatal(err)
		}
		_, err = c.Gamma.Balance(context.Background())
		var ce *ConfigError
		if !errors.As(err, &ce) || ce.ConfigKey != "receiver" {
			t.Fatalf("expected multiple-publishers ConfigError, got %v", err)
		}
		c.Close()

		c2, err := New(Config{BaseURL: srv.URL, Timeout: 5 * time.Second},
			WithHotkeyURI("//Alice"),
			WithReceiver(bobSS58),
			WithServiceDocumentURL(srv.URL+"/services/gamma.json"))
		if err != nil {
			t.Fatal(err)
		}
		defer c2.Close()
		bal, err := c2.Gamma.Balance(context.Background())
		if err != nil || bal.RemainingUSD == nil || *bal.RemainingUSD != "1.00" {
			t.Fatalf("balance=%+v err=%v", bal, err)
		}
	})
}

func TestServiceDocumentCachingAndRefresh(t *testing.T) {
	isolateTargonEnv(t)
	var hits atomic.Int32
	docData := readFixture(t, "service-document.json")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if got := r.Header.Get("Authorization"); got != "" {
			t.Errorf("public document fetch must not send Authorization: %q", got)
		}
		if got := r.Header.Get(HeaderBittensorSignature); got != "" {
			t.Errorf("public document fetch must not send btauth headers")
		}
		_, _ = w.Write(docData)
	}))
	defer srv.Close()
	c, err := New(Config{APIKey: "k", BaseURL: srv.URL, Timeout: 5 * time.Second}, WithServiceDocumentURL(srv.URL+"/gamma.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	doc1, err := c.Gamma.ServiceDocument(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Gamma.ServiceDocument(context.Background()); err != nil {
		t.Fatal(err)
	}
	if hits.Load() != 1 {
		t.Fatalf("expected cached document (1 hit), got %d", hits.Load())
	}
	if _, err := c.Gamma.RefreshServiceDocument(context.Background()); err != nil {
		t.Fatal(err)
	}
	if hits.Load() != 2 {
		t.Fatalf("expected refresh (2 hits), got %d", hits.Load())
	}
	// ForOrg shares the document cache and HTTP transport.
	clone, err := c.ForOrg("acme")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := clone.Gamma.ServiceDocument(context.Background()); err != nil {
		t.Fatal(err)
	}
	if hits.Load() != 2 {
		t.Fatalf("expected ForOrg to share cache, got %d hits", hits.Load())
	}
	if doc1.Version != 1 {
		t.Fatalf("version: %d", doc1.Version)
	}
}

func TestServiceDocumentOversizeRejected(t *testing.T) {
	isolateTargonEnv(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"version":1,"name":"`))
		chunk := make([]byte, 1<<20)
		for range 9 {
			_, _ = w.Write(chunk)
		}
		_, _ = w.Write([]byte(`"}`))
	}))
	defer srv.Close()
	c, err := New(Config{APIKey: "k", BaseURL: srv.URL, Timeout: 10 * time.Second}, WithServiceDocumentURL(srv.URL+"/gamma.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := c.Gamma.ServiceDocument(context.Background()); err == nil {
		t.Fatal("expected oversize document error")
	}
}

func TestServiceDocumentHTTPError(t *testing.T) {
	isolateTargonEnv(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		_, _ = w.Write([]byte(`{"error":"not found","reason":"NOT_FOUND"}`))
	}))
	defer srv.Close()
	c, err := New(Config{APIKey: "k", BaseURL: srv.URL, Timeout: 5 * time.Second}, WithServiceDocumentURL(srv.URL+"/gamma.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	_, err = c.Gamma.ServiceDocument(context.Background())
	if !IsNotFound(err) {
		t.Fatalf("expected not found, got %v", err)
	}
}

func TestDoSignedAbsoluteURL(t *testing.T) {
	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.RequestURI
		verifySignedHTTP(t, r, nil)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()
	c := newHotkeyTestClient(t, srv.URL, WithBalanceURL(srv.URL+"/balance"))
	var out map[string]bool
	if err := c.Gamma.DoSigned(context.Background(), http.MethodGet, srv.URL+"/custom/path", nil, nil, &out); err != nil {
		t.Fatal(err)
	}
	if gotPath != "/custom/path" || !out["ok"] {
		t.Fatalf("path=%q out=%v", gotPath, out)
	}
}

func TestDoSignedRequiresSigner(t *testing.T) {
	isolateTargonEnv(t)
	c, err := New(Config{APIKey: "k", BaseURL: "http://127.0.0.1:1", Timeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	err = c.Gamma.DoSigned(context.Background(), http.MethodGet, "/x", nil, nil, nil)
	var ce *ConfigError
	if !errors.As(err, &ce) || ce.ConfigKey != "hotkey" {
		t.Fatalf("expected hotkey ConfigError, got %v", err)
	}
}
