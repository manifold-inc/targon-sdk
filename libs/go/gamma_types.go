package targon

import (
	"encoding/json"
	"fmt"
	"net/url"
	"strings"
)

// ServiceDocument is a Bittensor subnet service document (the JSON published
// at a URL such as https://targon.com/bittensor/gamma.json). Unknown fields and
// unknown service/payment types are preserved in the typed slices without
// error and skipped by semantics such as [ServiceDocument.GammaPayment].
type ServiceDocument struct {
	Version     int                `json:"version"`
	Name        string             `json:"name,omitempty"`
	Description string             `json:"description,omitempty"`
	Publishers  []ServicePublisher `json:"publishers,omitempty"`
	Services    []ServiceOffering  `json:"services,omitempty"`
	Payments    []PaymentMethod    `json:"payments,omitempty"`
	Pricing     string             `json:"pricing,omitempty"`
	Docs        string             `json:"docs,omitempty"`
	Keys        *ServiceKeys       `json:"keys,omitempty"`

	// Raw is the original document bytes.
	Raw json.RawMessage `json:"-"`
}

// ServicePublisher is a hotkey allowed to publish the service document.
type ServicePublisher struct {
	NetUID int    `json:"netuid"`
	Hotkey string `json:"hotkey"`
}

// ServiceOffering is a service entry (for example type "openapi" or "http").
// Unknown types are kept with their Type set.
type ServiceOffering struct {
	Type     string `json:"type"`
	Endpoint string `json:"endpoint,omitempty"`
	Spec     string `json:"spec,omitempty"`
}

// PaymentMethod is a payment entry. Gamma payments using btauth/1 carry a
// Signature and a Balance URL; unknown types are kept with their Type set.
type PaymentMethod struct {
	Type      string `json:"type"`
	Signature string `json:"signature,omitempty"`
	Balance   string `json:"balance,omitempty"`
}

// ServiceKeys names the operations that issue API keys to hotkeys.
type ServiceKeys struct {
	Create *KeyOperation `json:"create,omitempty"`
	List   *KeyOperation `json:"list,omitempty"`
	Revoke *KeyOperation `json:"revoke,omitempty"`
}

// KeyOperation names an operation by its OpenAPI operationId.
type KeyOperation struct {
	OperationID string `json:"operationId"`
}

// Balance is a hotkey's gamma balance record at a service. Amounts are
// decimal strings; every field is optional.
type Balance struct {
	Hotkey       string  `json:"hotkey,omitempty"`
	Org          string  `json:"org,omitempty"`
	OrgType      string  `json:"org_type,omitempty"`
	Role         string  `json:"role,omitempty"`
	CreditedUSD  *string `json:"credited_usd,omitempty"`
	UsedUSD      *string `json:"used_usd,omitempty"`
	RemainingUSD *string `json:"remaining_usd,omitempty"`
}

// ParseServiceDocument decodes and validates a service document. Relative URLs
// are resolved against baseURL (the document's own URL).
func ParseServiceDocument(data []byte, baseURL string) (*ServiceDocument, error) {
	if len(data) == 0 {
		return nil, &ValidationError{Message: "service document is empty", Field: "service_document"}
	}
	if len(data) > MaxServiceDocumentBytes {
		return nil, &ValidationError{Message: "service document exceeds the 8 MiB limit", Field: "service_document"}
	}
	var doc ServiceDocument
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil, &ValidationError{Message: fmt.Sprintf("invalid service document JSON: %v", err), Field: "service_document"}
	}
	doc.Raw = append(json.RawMessage(nil), data...)
	doc.ResolveURLs(baseURL)
	if err := doc.Validate(); err != nil {
		return nil, err
	}
	return &doc, nil
}

// ResolveURLs resolves relative service, payment, pricing, and docs URLs
// against baseURL. Absolute URLs and empty values are left alone.
func (d *ServiceDocument) ResolveURLs(baseURL string) {
	if d == nil || strings.TrimSpace(baseURL) == "" {
		return
	}
	base, err := url.Parse(strings.TrimSpace(baseURL))
	if err != nil {
		return
	}
	resolve := func(ref string) string {
		ref = strings.TrimSpace(ref)
		if ref == "" {
			return ref
		}
		u, err := url.Parse(ref)
		if err != nil || u.IsAbs() {
			return ref
		}
		return base.ResolveReference(u).String()
	}
	d.Pricing = resolve(d.Pricing)
	d.Docs = resolve(d.Docs)
	for i := range d.Services {
		d.Services[i].Endpoint = resolve(d.Services[i].Endpoint)
		d.Services[i].Spec = resolve(d.Services[i].Spec)
	}
	for i := range d.Payments {
		d.Payments[i].Balance = resolve(d.Payments[i].Balance)
	}
}

// Validate checks the service document invariants needed to spend gamma:
// version 1, valid publisher hotkeys, gamma payments declaring btauth/1 with a
// balance URL, and publishers present whenever a gamma payment exists.
func (d *ServiceDocument) Validate() error {
	if d == nil {
		return &ValidationError{Message: "service document is nil", Field: "service_document"}
	}
	if d.Version != 1 {
		return &ValidationError{
			Message: fmt.Sprintf("unsupported service document version %d (want 1)", d.Version),
			Field:   "service_document",
		}
	}
	for _, p := range d.Publishers {
		if err := ValidateSS58(p.Hotkey); err != nil {
			return &ValidationError{
				Message: fmt.Sprintf("publisher hotkey %q is not a valid ss58 address: %v", p.Hotkey, err),
				Field:   "publishers",
				Value:   p.Hotkey,
			}
		}
	}
	hasGamma := false
	for _, p := range d.Payments {
		if p.Type != "gamma" {
			continue
		}
		hasGamma = true
		if p.Signature != BTAuthProtocol {
			return &ValidationError{
				Message: fmt.Sprintf("gamma payment must declare signature %q, got %q", BTAuthProtocol, p.Signature),
				Field:   "payments",
			}
		}
		balance := strings.TrimSpace(p.Balance)
		if balance == "" {
			return &ValidationError{Message: "gamma payment is missing a balance URL", Field: "payments"}
		}
		u, err := url.Parse(balance)
		if err != nil || u.Scheme == "" || u.Host == "" {
			return &ValidationError{
				Message: fmt.Sprintf("gamma payment balance URL %q is not an absolute URL", balance),
				Field:   "payments",
			}
		}
	}
	if hasGamma && len(d.Publishers) == 0 {
		return &ValidationError{
			Message: "service document has a gamma payment but no publishers",
			Field:   "publishers",
		}
	}
	return nil
}

// HasPublisher reports whether hotkey is listed in publishers.
func (d *ServiceDocument) HasPublisher(hotkey string) bool {
	if d == nil {
		return false
	}
	hotkey = strings.TrimSpace(hotkey)
	for _, p := range d.Publishers {
		if strings.TrimSpace(p.Hotkey) == hotkey {
			return true
		}
	}
	return false
}

// GammaPayment returns the first gamma payment that declares btauth/1 and has
// a balance URL. Unknown payment types are skipped.
func (d *ServiceDocument) GammaPayment() (*PaymentMethod, error) {
	if d == nil {
		return nil, &ValidationError{Message: "service document is nil", Field: "service_document"}
	}
	foundGamma := false
	for i := range d.Payments {
		p := &d.Payments[i]
		if p.Type != "gamma" {
			continue
		}
		foundGamma = true
		if p.Signature != BTAuthProtocol {
			return nil, &ValidationError{
				Message: fmt.Sprintf("gamma payment must declare signature %q, got %q", BTAuthProtocol, p.Signature),
				Field:   "payments",
			}
		}
		if strings.TrimSpace(p.Balance) == "" {
			return nil, &ValidationError{Message: "gamma payment is missing a balance URL", Field: "payments"}
		}
		return p, nil
	}
	if !foundGamma {
		return nil, &ValidationError{Message: "service document has no gamma payment", Field: "payments"}
	}
	return nil, &ValidationError{Message: "service document has no btauth/1 gamma payment", Field: "payments"}
}
