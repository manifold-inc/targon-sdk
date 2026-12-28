package targon

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"sync"
)

// GammaService exposes gamma payments: the service document, hotkey balance,
// and btauth/1-signed requests. It never submits chain transactions; mint and
// spend stay in btcli.
type GammaService struct {
	client *Client
}

type serviceDocCache struct {
	mu  sync.Mutex
	url string
	doc *ServiceDocument
}

// ServiceDocument fetches (and caches per client) the configured service
// document. The document is public and requested without credentials.
func (s *GammaService) ServiceDocument(ctx context.Context) (*ServiceDocument, error) {
	if s == nil || s.client == nil {
		return nil, &ConfigError{Message: "gamma service is not initialized", ConfigKey: "service_document_url"}
	}
	cache := s.client.docCache
	docURL := strings.TrimSpace(s.client.cfg.ServiceDocumentURL)
	if docURL == "" {
		return nil, &ConfigError{Message: "service document URL is not configured", ConfigKey: "service_document_url"}
	}
	if cache == nil {
		return s.fetchServiceDocument(ctx, docURL)
	}
	cache.mu.Lock()
	defer cache.mu.Unlock()
	if cache.doc != nil && cache.url == docURL {
		return cache.doc, nil
	}
	doc, err := s.fetchServiceDocument(ctx, docURL)
	if err != nil {
		return nil, err
	}
	cache.doc = doc
	cache.url = docURL
	return doc, nil
}

// RefreshServiceDocument bypasses the cache, fetches the document, and updates
// the cached copy.
func (s *GammaService) RefreshServiceDocument(ctx context.Context) (*ServiceDocument, error) {
	if s == nil || s.client == nil {
		return nil, &ConfigError{Message: "gamma service is not initialized", ConfigKey: "service_document_url"}
	}
	docURL := strings.TrimSpace(s.client.cfg.ServiceDocumentURL)
	if docURL == "" {
		return nil, &ConfigError{Message: "service document URL is not configured", ConfigKey: "service_document_url"}
	}
	doc, err := s.fetchServiceDocument(ctx, docURL)
	if err != nil {
		return nil, err
	}
	if cache := s.client.docCache; cache != nil {
		cache.mu.Lock()
		cache.doc = doc
		cache.url = docURL
		cache.mu.Unlock()
	}
	return doc, nil
}

func (s *GammaService) fetchServiceDocument(ctx context.Context, docURL string) (*ServiceDocument, error) {
	ctx, cancel := s.client.withDefaultTimeout(ctx)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, docURL, nil)
	if err != nil {
		return nil, &ValidationError{Message: fmt.Sprintf("invalid service document URL: %v", err), Field: "service_document_url"}
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", s.client.cfg.UserAgent)
	resp, err := s.client.publicHTTP.Do(req)
	if err != nil {
		return nil, &NetworkError{Message: "request failed", Cause: err}
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, MaxServiceDocumentBytes+1))
	if err != nil {
		return nil, &NetworkError{Message: "failed to read response", Cause: err}
	}
	if len(raw) > MaxServiceDocumentBytes {
		return nil, &ValidationError{Message: "service document exceeds the 8 MiB limit", Field: "service_document"}
	}
	if err := redirectError(resp); err != nil {
		return nil, err
	}
	if err := apiErrorFromResponse(resp, raw); err != nil {
		return nil, err
	}
	baseURL := docURL
	if resp.Request != nil && resp.Request.URL != nil {
		baseURL = resp.Request.URL.String()
	}
	return ParseServiceDocument(raw, baseURL)
}

// Balance reads the configured signer's gamma balance. It requires a hotkey
// signer.
func (s *GammaService) Balance(ctx context.Context) (*Balance, error) {
	if s == nil || s.client == nil || s.client.signer == nil {
		return nil, &ConfigError{
			Message:   "a hotkey signer is required to read the signer's balance. Configure Config.Hotkey, Config.Wallet, or Config.HotkeyFile.",
			ConfigKey: "hotkey",
		}
	}
	return s.BalanceFor(ctx, s.client.signer.SS58Address())
}

// BalanceFor reads the gamma balance for hotkeySS58. When the configured
// signer matches hotkeySS58 the request is signed with btauth/1; otherwise it
// is sent unsigned (public) without credentials.
func (s *GammaService) BalanceFor(ctx context.Context, hotkeySS58 string) (*Balance, error) {
	if s == nil || s.client == nil {
		return nil, &ConfigError{Message: "gamma service is not initialized", ConfigKey: "balance_url"}
	}
	hotkeySS58 = strings.TrimSpace(hotkeySS58)
	if err := ValidateSS58(hotkeySS58); err != nil {
		return nil, &ValidationError{Message: fmt.Sprintf("invalid hotkey ss58 address: %v", err), Field: "hotkey", Value: hotkeySS58}
	}
	balanceURL, receiver, err := s.resolveBalance(ctx)
	if err != nil {
		return nil, err
	}
	u, err := url.Parse(balanceURL)
	if err != nil {
		return nil, &ValidationError{Message: fmt.Sprintf("invalid balance URL %q: %v", balanceURL, err), Field: "balance_url"}
	}
	q := u.Query()
	q.Set("hotkey", hotkeySS58)
	u.RawQuery = q.Encode()

	var bal Balance
	signed := s.client.signer != nil && s.client.signer.SS58Address() == hotkeySS58
	if signed {
		err = s.client.doSignedJSON(withBtauthReceiver(ctx, receiver), http.MethodGet, u.String(), nil, &bal)
	} else {
		err = s.client.doPublicJSON(ctx, http.MethodGet, u.String(), &bal)
	}
	if err != nil {
		return nil, err
	}
	return &bal, nil
}

// resolveBalance returns the balance endpoint and the receiver hotkey to sign
// with. A configured BalanceURL with no receiver/doc validation needed skips the
// document and trusts the pinned Targon receiver. Otherwise the document is
// fetched and the receiver is validated against its publishers: an explicit
// receiver must be a publisher; an unset receiver adopts the sole publisher and
// errors when the document lists zero or multiple publishers.
func (s *GammaService) resolveBalance(ctx context.Context) (string, string, error) {
	override := strings.TrimSpace(s.client.cfg.BalanceURL)
	defaultReceiver := strings.TrimSpace(s.client.cfg.Receiver)
	if defaultReceiver == "" {
		defaultReceiver = DefaultServiceHotkey
	}
	if override != "" && !s.client.needsReceiverValidation() && s.cachedServiceDocument() == nil {
		return override, defaultReceiver, nil
	}
	doc, err := s.ServiceDocument(ctx)
	if err != nil {
		return "", "", err
	}
	if err := doc.Validate(); err != nil {
		return "", "", err
	}
	receiver, err := s.resolveReceiver(doc)
	if err != nil {
		return "", "", err
	}
	if override != "" {
		return override, receiver, nil
	}
	payment, err := doc.GammaPayment()
	if err != nil {
		return "", "", err
	}
	balanceURL := strings.TrimSpace(payment.Balance)
	if balanceURL == "" {
		return "", "", &ValidationError{Message: "gamma payment is missing a balance URL", Field: "payments"}
	}
	return balanceURL, receiver, nil
}

// resolveSignerReceiver resolves the receiver hotkey for a signed request. The
// pinned Targon receiver is trusted without fetching the service document when
// neither a custom receiver nor a custom service document URL is configured;
// otherwise the document is fetched and the receiver validated against its
// publishers (explicit receiver must be listed; unset adopts the sole
// publisher; zero or multiple publishers error).
func (s *GammaService) resolveSignerReceiver(ctx context.Context) (string, error) {
	if !s.client.needsReceiverValidation() {
		if doc := s.cachedServiceDocument(); doc != nil {
			// The client already fetched the service document: validate the
			// pinned receiver against its publishers without another request.
			if err := doc.Validate(); err != nil {
				return "", err
			}
			return s.resolveReceiver(doc)
		}
		return DefaultServiceHotkey, nil
	}
	doc, err := s.ServiceDocument(ctx)
	if err != nil {
		return "", err
	}
	if err := doc.Validate(); err != nil {
		return "", err
	}
	return s.resolveReceiver(doc)
}

// cachedServiceDocument returns the cached document for the configured URL, if
// a fetch has already populated the cache.
func (s *GammaService) cachedServiceDocument() *ServiceDocument {
	cache := s.client.docCache
	if cache == nil {
		return nil
	}
	docURL := strings.TrimSpace(s.client.cfg.ServiceDocumentURL)
	cache.mu.Lock()
	defer cache.mu.Unlock()
	if cache.doc != nil && cache.url == docURL {
		return cache.doc
	}
	return nil
}

func (s *GammaService) resolveReceiver(doc *ServiceDocument) (string, error) {
	if s.client.receiverExplicit {
		receiver := strings.TrimSpace(s.client.cfg.Receiver)
		if receiver == "" {
			receiver = DefaultServiceHotkey
		}
		if !doc.HasPublisher(receiver) {
			return "", &ConfigError{
				Message:   fmt.Sprintf("receiver hotkey %s is not listed in the service document publishers", receiver),
				ConfigKey: "receiver",
			}
		}
		return receiver, nil
	}
	switch len(doc.Publishers) {
	case 0:
		return "", &ConfigError{
			Message:   "service document has no publishers; configure Config.Receiver (or TARGON_SERVICE_HOTKEY) explicitly",
			ConfigKey: "receiver",
		}
	case 1:
		publisher := strings.TrimSpace(doc.Publishers[0].Hotkey)
		if err := ValidateSS58(publisher); err != nil {
			return "", &ConfigError{
				Message:   fmt.Sprintf("service document publisher %q is not a valid ss58 address: %v", publisher, err),
				ConfigKey: "receiver",
			}
		}
		return publisher, nil
	default:
		return "", &ConfigError{
			Message:   fmt.Sprintf("service document lists %d publishers; configure Config.Receiver (or TARGON_SERVICE_HOTKEY) explicitly", len(doc.Publishers)),
			ConfigKey: "receiver",
		}
	}
}

// DoSigned sends a btauth/1-signed JSON request. path is either an absolute
// http(s) URL or a path relative to Config.BaseURL; query is merged into the
// URL. body is marshalled once and the exact bytes are hashed and sent. Signed
// POST/PUT/PATCH/DELETE requests are never automatically retried; signed GET
// retries re-sign with a fresh nonce. Redirects are not followed and surface as
// an [APIError].
func (s *GammaService) DoSigned(ctx context.Context, method, path string, query url.Values, body any, out any) error {
	if s == nil || s.client == nil {
		return &ConfigError{Message: "gamma service is not initialized"}
	}
	if s.client.signer == nil {
		return &ConfigError{
			Message:   "a hotkey signer is required for signed requests. Configure Config.Hotkey, Config.Wallet, or Config.HotkeyFile.",
			ConfigKey: "hotkey",
		}
	}
	m := strings.ToUpper(strings.TrimSpace(method))
	if m == "" {
		return &ValidationError{Message: "method must be non-empty", Field: "method"}
	}
	rawURL, err := s.resolveSignedURL(path, query)
	if err != nil {
		return err
	}
	receiver, err := s.resolveSignerReceiver(ctx)
	if err != nil {
		return err
	}
	return s.client.doSignedJSON(withBtauthReceiver(ctx, receiver), m, rawURL, body, out)
}

func (s *GammaService) resolveSignedURL(path string, query url.Values) (string, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return "", &ValidationError{Message: "path must be non-empty", Field: "path"}
	}
	var rawURL string
	if strings.HasPrefix(path, "http://") || strings.HasPrefix(path, "https://") {
		rawURL = path
	} else {
		rawURL = s.client.url(path, nil)
	}
	if len(query) > 0 {
		u, err := url.Parse(rawURL)
		if err != nil {
			return "", &ValidationError{Message: fmt.Sprintf("invalid request URL %q: %v", rawURL, err), Field: "path"}
		}
		q := u.Query()
		for k, vals := range query {
			q[k] = vals
		}
		u.RawQuery = q.Encode()
		rawURL = u.String()
	}
	return rawURL, nil
}
