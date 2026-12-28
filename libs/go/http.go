package targon

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

type retryTransport struct {
	base       http.RoundTripper
	maxRetries int
	// signed marks a transport chain that signs requests below it. Signed
	// POST/PUT/PATCH/DELETE requests are never retried automatically: a
	// re-signed paid call is not a replay and could double-charge.
	signed bool
}

type noRetryContextKey struct{}

func (t *retryTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	if t.maxRetries <= 0 || noRetryFromContext(req.Context()) || !t.canRetryMethod(req.Method) {
		return base.RoundTrip(req)
	}

	var lastErr error
	for attempt := 0; attempt <= t.maxRetries; attempt++ {
		if err := req.Context().Err(); err != nil {
			return nil, err
		}
		cloned, err := cloneRequest(req)
		if err != nil {
			return nil, err
		}
		resp, err := base.RoundTrip(cloned)
		if err != nil {
			if isNonRetryableTransportError(err) {
				return nil, err
			}
			lastErr = err
			if attempt == t.maxRetries {
				return nil, err
			}
			if err := sleepBackoff(req.Context(), attempt); err != nil {
				return nil, err
			}
			continue
		}
		if !retryableStatus(resp.StatusCode) || attempt == t.maxRetries {
			return resp, nil
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		if err := sleepBackoff(req.Context(), attempt); err != nil {
			return nil, err
		}
	}
	if lastErr != nil {
		return nil, lastErr
	}
	return base.RoundTrip(req)
}

// isNonRetryableTransportError reports errors raised while preparing a signed
// request (missing/invalid receiver, validation failures) that a retry cannot
// fix.
func isNonRetryableTransportError(err error) bool {
	var cfgErr *ConfigError
	var valErr *ValidationError
	var apiErr *APIError
	return errors.As(err, &cfgErr) || errors.As(err, &valErr) || errors.As(err, &apiErr)
}

func (t *retryTransport) canRetryMethod(method string) bool {
	if !retryableMethod(method) {
		return false
	}
	if t.signed {
		// A signed GET/HEAD is idempotent and re-signs with a fresh nonce on
		// each attempt because the signing transport sits below this one.
		switch method {
		case http.MethodGet, http.MethodHead, http.MethodOptions, http.MethodTrace:
			return true
		default:
			return false
		}
	}
	return true
}

func retryableMethod(method string) bool {
	switch method {
	case http.MethodGet, http.MethodPost, http.MethodPut, http.MethodPatch, http.MethodDelete:
		return true
	default:
		return false
	}
}

func retryableStatus(code int) bool {
	switch code {
	case http.StatusTooManyRequests, http.StatusInternalServerError, http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout:
		return true
	default:
		return false
	}
}

func sleepBackoff(ctx context.Context, attempt int) error {
	d := 500 * time.Millisecond * time.Duration(1<<uint(attempt))
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func cloneRequest(req *http.Request) (*http.Request, error) {
	cloned := req.Clone(req.Context())
	if req.Body == nil || req.Body == http.NoBody {
		return cloned, nil
	}
	if req.GetBody != nil {
		body, err := req.GetBody()
		if err != nil {
			return nil, err
		}
		cloned.Body = body
		return cloned, nil
	}
	buf, err := io.ReadAll(req.Body)
	req.Body.Close()
	if err != nil {
		return nil, err
	}
	req.Body = io.NopCloser(bytes.NewReader(buf))
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(buf)), nil
	}
	cloned.Body = io.NopCloser(bytes.NewReader(buf))
	cloned.GetBody = req.GetBody
	cloned.ContentLength = int64(len(buf))
	return cloned, nil
}

func newBaseTransport(cfg Config) http.RoundTripper {
	transport := http.DefaultTransport.(*http.Transport).Clone()
	if cfg.SkipTLSVerify {
		transport.TLSClientConfig = &tls.Config{InsecureSkipVerify: true} //nolint:gosec
	}
	return newAuthOriginTransport(transport, cfg.BaseURL)
}

// authOriginTransport strips the Authorization header from any request whose
// origin differs from the configured Targon API base origin. The Bearer API
// key is never sent to third-party hosts, including a balance URL taken from a
// service document or a cross-origin redirect target.
type authOriginTransport struct {
	base   http.RoundTripper
	origin *url.URL
}

func newAuthOriginTransport(base http.RoundTripper, baseURL string) http.RoundTripper {
	origin, err := url.Parse(strings.TrimSpace(baseURL))
	if err != nil || origin.Scheme == "" || origin.Host == "" {
		origin = nil
	}
	return &authOriginTransport{base: base, origin: origin}
}

func (t *authOriginTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if requestHasAuthorization(req.Header) && (req.URL == nil || t.origin == nil || !sameOrigin(req.URL, t.origin)) {
		out := req.Clone(req.Context())
		out.Header = req.Header.Clone()
		stripAuthorization(out.Header)
		req = out
	}
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	return base.RoundTrip(req)
}

func requestHasAuthorization(h http.Header) bool {
	for k := range h {
		if strings.EqualFold(k, "Authorization") {
			return true
		}
	}
	return false
}

func stripAuthorization(h http.Header) {
	for k := range h {
		if strings.EqualFold(k, "Authorization") {
			delete(h, k)
		}
	}
}

func sameOrigin(a, b *url.URL) bool {
	if a == nil || b == nil {
		return false
	}
	if !strings.EqualFold(a.Scheme, b.Scheme) || !strings.EqualFold(a.Hostname(), b.Hostname()) {
		return false
	}
	return effectivePort(a) == effectivePort(b)
}

func effectivePort(u *url.URL) string {
	if p := u.Port(); p != "" {
		return p
	}
	switch strings.ToLower(u.Scheme) {
	case "http":
		return "80"
	case "https":
		return "443"
	default:
		return ""
	}
}

func newHTTPClientFromTransport(cfg Config, base http.RoundTripper, retries bool) *http.Client {
	var rt http.RoundTripper = base
	if retries && cfg.MaxRetries > 0 {
		rt = &retryTransport{base: base, maxRetries: cfg.MaxRetries}
	}
	// Timeout stays 0. A client-wide limit would cap exec and file calls at the
	// default request deadline. doJSON applies Config.Timeout only when the
	// request context has no deadline of its own.
	return &http.Client{Transport: rt}
}

func newHTTPClient(cfg Config, retries bool) *http.Client {
	return newHTTPClientFromTransport(cfg, newBaseTransport(cfg), retries)
}

// newSignedHTTPClient wraps base with btauth/1 signing below retryTransport so
// every retry re-signs with a fresh nonce. Redirects are never followed for
// signed requests and are surfaced as errors instead.
func newSignedHTTPClient(cfg Config, base http.RoundTripper, signer Signer, receiver string, resolveReceiver func(context.Context) (string, error), nonces *nonceSource, now func() time.Time, retries bool) *http.Client {
	signed := &btauthTransport{
		base:            base,
		signer:          signer,
		receiver:        receiver,
		resolveReceiver: resolveReceiver,
		nonces:          nonces,
		now:             now,
	}
	var rt http.RoundTripper = signed
	if retries && cfg.MaxRetries > 0 {
		rt = &retryTransport{base: signed, maxRetries: cfg.MaxRetries, signed: true}
	}
	return &http.Client{
		Transport: rt,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

func (c *Client) withDefaultTimeout(ctx context.Context) (context.Context, context.CancelFunc) {
	return withTimeoutIfNone(ctx, c.cfg.Timeout)
}

func withTimeoutIfNone(ctx context.Context, d time.Duration) (context.Context, context.CancelFunc) {
	if d <= 0 {
		return ctx, func() {}
	}
	if _, ok := ctx.Deadline(); ok {
		return ctx, func() {}
	}
	return context.WithTimeout(ctx, d)
}

func (c *Client) do(ctx context.Context, method, path string, query url.Values, body any, out any) error {
	return c.doJSON(ctx, method, path, query, body, out)
}

// doNoRetry executes one request without transport retries. Sandbox operations
// use this for non-idempotent POSTs that could create duplicate resources or
// repeat side effects.
func (c *Client) doNoRetry(ctx context.Context, method, path string, query url.Values, body any, out any) error {
	return c.doJSON(context.WithValue(ctx, noRetryContextKey{}, true), method, path, query, body, out)
}

func noRetryFromContext(ctx context.Context) bool {
	disabled, _ := ctx.Value(noRetryContextKey{}).(bool)
	return disabled
}

func (c *Client) doJSON(ctx context.Context, method, path string, query url.Values, body any, out any) error {
	ctx, cancel := c.withDefaultTimeout(ctx)
	defer cancel()
	var reader io.Reader
	if body != nil {
		raw, err := json.Marshal(body)
		if err != nil {
			return fmt.Errorf("encode request: %w", err)
		}
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.url(path, query), reader)
	if err != nil {
		return &NetworkError{Message: "failed to build request", Cause: err}
	}
	for k, v := range c.cfg.headers() {
		req.Header.Set(k, v)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return &NetworkError{Message: "request failed", Cause: err}
	}
	defer resp.Body.Close()
	return c.handleJSON(resp, out)
}

// redirectError surfaces a 3xx response as an [APIError]. It is used on
// clients that do not follow redirects (signed requests) so a redirect is never
// mistaken for success.
func redirectError(resp *http.Response) error {
	if resp == nil || resp.StatusCode < 300 || resp.StatusCode >= 400 {
		return nil
	}
	message := fmt.Sprintf("request was redirected (%d)", resp.StatusCode)
	if loc := resp.Header.Get("Location"); loc != "" {
		message += " to " + loc
	}
	return &APIError{
		StatusCode: resp.StatusCode,
		Message:    message,
		RequestID:  resp.Header.Get("X-Request-Id"),
	}
}

func (c *Client) handleJSON(resp *http.Response, out any) error {
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return &NetworkError{Message: "failed to read response", Cause: err}
	}
	if err := redirectError(resp); err != nil {
		return err
	}
	if err := apiErrorFromResponse(resp, raw); err != nil {
		return err
	}
	return decodeResponseBody(resp, raw, out)
}

func decodeResponseBody(resp *http.Response, raw []byte, out any) error {
	if out == nil || resp.StatusCode == http.StatusNoContent || len(bytes.TrimSpace(raw)) == 0 {
		return nil
	}
	ct := resp.Header.Get("Content-Type")
	if strings.Contains(ct, "text/plain") {
		if s, ok := out.(*string); ok {
			*s = string(raw)
			return nil
		}
	}
	if err := json.Unmarshal(raw, out); err != nil {
		if s, ok := out.(*string); ok {
			*s = string(raw)
			return nil
		}
		return fmt.Errorf("decode response: %w", err)
	}
	return nil
}

func encodeJSONBody(body any) ([]byte, error) {
	if body == nil {
		return nil, nil
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return nil, fmt.Errorf("encode request: %w", err)
	}
	return raw, nil
}

// doSignedJSON sends one JSON request through the btauth/1-signed client. The
// body is marshalled once and the same bytes are hashed and sent. Signed
// redirects are surfaced as [APIError] (the signed client does not follow them).
func (c *Client) doSignedJSON(ctx context.Context, method, rawURL string, body any, out any) error {
	if c.signedHTTP == nil || c.signer == nil {
		return &ConfigError{
			Message:   "a hotkey signer is required for signed requests. Configure Config.Hotkey, Config.Wallet, or Config.HotkeyFile.",
			ConfigKey: "hotkey",
		}
	}
	ctx, cancel := c.withDefaultTimeout(ctx)
	defer cancel()
	raw, err := encodeJSONBody(body)
	if err != nil {
		return err
	}
	var reader io.Reader
	if raw != nil {
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, rawURL, reader)
	if err != nil {
		return &NetworkError{Message: "failed to build request", Cause: err}
	}
	if raw != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", c.cfg.UserAgent)
	resp, err := c.signedHTTP.Do(req)
	if err != nil {
		return &NetworkError{Message: "request failed", Cause: err}
	}
	defer resp.Body.Close()
	rawResp, err := io.ReadAll(resp.Body)
	if err != nil {
		return &NetworkError{Message: "failed to read response", Cause: err}
	}
	if err := redirectError(resp); err != nil {
		return err
	}
	if err := apiErrorFromResponse(resp, rawResp); err != nil {
		return err
	}
	return decodeResponseBody(resp, rawResp, out)
}

// doPublicJSON sends an unauthenticated JSON GET (for the public service
// document and public balance reads). No Authorization header is attached.
func (c *Client) doPublicJSON(ctx context.Context, method, rawURL string, out any) error {
	ctx, cancel := c.withDefaultTimeout(ctx)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, method, rawURL, nil)
	if err != nil {
		return &NetworkError{Message: "failed to build request", Cause: err}
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", c.cfg.UserAgent)
	resp, err := c.publicHTTP.Do(req)
	if err != nil {
		return &NetworkError{Message: "request failed", Cause: err}
	}
	defer resp.Body.Close()
	return c.handleJSON(resp, out)
}

func (c *Client) stream(ctx context.Context, method, path string, query url.Values) (io.ReadCloser, error) {
	req, err := http.NewRequestWithContext(ctx, method, c.url(path, query), nil)
	if err != nil {
		return nil, &NetworkError{Message: "failed to build request", Cause: err}
	}
	for k, v := range c.cfg.headers() {
		req.Header.Set(k, v)
	}
	req.Header.Set("Accept", "text/plain")
	resp, err := c.streamHTTP.Do(req)
	if err != nil {
		return nil, &NetworkError{Message: "request failed", Cause: err}
	}
	if err := redirectError(resp); err != nil {
		resp.Body.Close()
		return nil, err
	}
	if resp.StatusCode >= 400 {
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		return nil, apiErrorFromResponse(resp, raw)
	}
	return resp.Body, nil
}

func (c *Client) getText(ctx context.Context, path string, query url.Values) (string, error) {
	ctx, cancel := c.withDefaultTimeout(ctx)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.url(path, query), nil)
	if err != nil {
		return "", &NetworkError{Message: "failed to build request", Cause: err}
	}
	for k, v := range c.cfg.headers() {
		req.Header.Set(k, v)
	}
	req.Header.Set("Accept", "text/plain")
	resp, err := c.http.Do(req)
	if err != nil {
		return "", &NetworkError{Message: "request failed", Cause: err}
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", &NetworkError{Message: "failed to read response", Cause: err}
	}
	if err := redirectError(resp); err != nil {
		return "", err
	}
	if err := apiErrorFromResponse(resp, raw); err != nil {
		return "", err
	}
	return string(raw), nil
}

func (c *Client) url(path string, query url.Values) string {
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	u := c.cfg.BaseURL + path
	if len(query) > 0 {
		u += "?" + query.Encode()
	}
	return u
}

type errorBody struct {
	Error  string `json:"error"`
	Reason string `json:"reason"`
}

func apiErrorFromResponse(resp *http.Response, raw []byte) error {
	if resp.StatusCode < 400 {
		return nil
	}
	message := strings.TrimSpace(string(raw))
	reason := ""
	var parsed errorBody
	if json.Unmarshal(raw, &parsed) == nil {
		if parsed.Error != "" {
			message = parsed.Error
		}
		reason = parsed.Reason
	}
	if message == "" {
		message = resp.Status
	}
	return mapAPIError(resp.StatusCode, message, reason, resp.Header.Get("X-Request-Id"), workloadUIDFromResponse(resp))
}

func workloadUIDFromResponse(resp *http.Response) string {
	if resp == nil || resp.Request == nil || resp.Request.URL == nil {
		return ""
	}
	parts := strings.Split(strings.Trim(resp.Request.URL.Path, "/"), "/")
	for i := range parts {
		if parts[i] == "workloads" && i+1 < len(parts) {
			switch parts[i+1] {
			case "", "verify", "vm-images", "bm-images":
				return ""
			default:
				return parts[i+1]
			}
		}
	}
	return ""
}
