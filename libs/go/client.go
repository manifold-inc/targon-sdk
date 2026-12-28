package targon

import (
	"context"
	"net/http"
	"os"
	"strings"
	"time"
)

// Client is the Targon API client. Resource services share this client's
// HTTP transport and organization context.
type Client struct {
	cfg                        Config
	http                       *http.Client
	streamHTTP                 *http.Client
	signedHTTP                 *http.Client
	publicHTTP                 *http.Client
	upgradeHTTP                *http.Client
	signer                     Signer
	nonces                     *nonceSource
	clock                      func() time.Time
	receiverExplicit           bool
	serviceDocumentURLExplicit bool
	hotkeyMode                 bool
	ownsHTTP                   bool

	docCache *serviceDocCache

	Inventory     *InventoryService
	Workloads     *WorkloadService
	VMs           *VMService
	BareMetal     *BareMetalService
	Sandboxes     *SandboxesService
	SSHKeys       *SSHKeyService
	Projects      *ProjectService
	Orgs          *OrgService
	Members       *MemberService
	APITokens     *APITokenService
	ServiceTokens *ServiceTokenService
	Wallet        *WalletService
	Credits       *CreditsService
	Gamma         *GammaService
}

type clientOptions struct {
	cfg    Config
	signer Signer
	now    func() time.Time
}

// Option customizes a client at construction time. Options override Config
// fields and environment resolution.
type Option func(*clientOptions) error

// WithHotkeyURI sets a Substrate URI ("//Alice", a mnemonic, or a 0x-prefixed
// seed) for btauth/1 signing. Dev URIs are for tests only.
func WithHotkeyURI(uri string) Option {
	return func(o *clientOptions) error {
		o.cfg.Hotkey = uri
		return nil
	}
}

// WithHotkeyScheme selects sr25519 (default) or ed25519 for a URI/mnemonic/seed
// hotkey. Hashed and post-quantum schemes are rejected.
func WithHotkeyScheme(scheme Scheme) Option {
	return func(o *clientOptions) error {
		o.cfg.HotkeyScheme = string(scheme)
		return nil
	}
}

// WithKeypair supplies a programmatic hotkey keypair.
func WithKeypair(kp *Keypair) Option {
	return func(o *clientOptions) error {
		if kp == nil {
			return &ConfigError{Message: "keypair must not be nil", ConfigKey: "hotkey"}
		}
		o.signer = kp
		return nil
	}
}

// WithSigner supplies a custom [Signer] implementation.
func WithSigner(s Signer) Option {
	return func(o *clientOptions) error {
		if s == nil {
			return &ConfigError{Message: "signer must not be nil", ConfigKey: "hotkey"}
		}
		o.signer = s
		return nil
	}
}

// WithWallet selects a Bittensor wallet hotkey as "wallet" or "wallet/hotkey".
func WithWallet(name string) Option {
	return func(o *clientOptions) error {
		o.cfg.Wallet = name
		return nil
	}
}

// WithWalletPath overrides the ~/.bittensor/wallets root.
func WithWalletPath(root string) Option {
	return func(o *clientOptions) error {
		o.cfg.WalletPath = root
		return nil
	}
}

// WithHotkeyFile selects an unencrypted Bittensor hotkey JSON keyfile.
func WithHotkeyFile(path string) Option {
	return func(o *clientOptions) error {
		o.cfg.HotkeyFile = path
		return nil
	}
}

// WithReceiver sets the service hotkey SS58 (X-Bittensor-Receiver).
func WithReceiver(ss58 string) Option {
	return func(o *clientOptions) error {
		o.cfg.Receiver = ss58
		return nil
	}
}

// WithServiceDocumentURL sets the gamma service document URL.
func WithServiceDocumentURL(url string) Option {
	return func(o *clientOptions) error {
		o.cfg.ServiceDocumentURL = url
		return nil
	}
}

// WithBalanceURL overrides the balance endpoint discovered from the service
// document.
func WithBalanceURL(url string) Option {
	return func(o *clientOptions) error {
		o.cfg.BalanceURL = url
		return nil
	}
}

// WithClock overrides the time source used for nonces (tests only).
func WithClock(now func() time.Time) Option {
	return func(o *clientOptions) error {
		if now != nil {
			o.now = now
		}
		return nil
	}
}

// New builds a client from cfg. Empty APIKey/Org/hotkey fields fall back to the
// environment and the active CLI profile. A client needs either an API key or a
// hotkey signer; hotkey-only clients sign requests with btauth/1 and omit
// Authorization.
func New(cfg Config, opts ...Option) (*Client, error) {
	state := clientOptions{cfg: cfg, now: time.Now}
	for _, opt := range opts {
		if opt == nil {
			continue
		}
		if err := opt(&state); err != nil {
			return nil, err
		}
	}
	resolved, err := state.cfg.resolveFields()
	if err != nil {
		return nil, err
	}
	signer := state.signer
	if signer == nil {
		signer, err = resolveSigner(resolved)
		if err != nil {
			return nil, err
		}
	} else if err := validateSigner(signer); err != nil {
		return nil, err
	}
	if resolved.APIKey == "" && signer == nil {
		return nil, &ConfigError{
			Message:   "API key or hotkey is required. Provide Config.APIKey / TARGON_API_KEY, or configure a hotkey via Config.Hotkey, Config.Wallet, Config.HotkeyFile, or TARGON_HOTKEY.",
			ConfigKey: "api_key",
		}
	}
	receiverExplicit := strings.TrimSpace(state.cfg.Receiver) != "" ||
		strings.TrimSpace(os.Getenv(serviceHotkeyEnv)) != "" ||
		strings.TrimSpace(os.Getenv(receiverEnv)) != ""
	serviceDocumentURLExplicit := strings.TrimSpace(state.cfg.ServiceDocumentURL) != "" ||
		strings.TrimSpace(os.Getenv(serviceDocumentURLEnv)) != ""
	hotkeyMode := signer != nil && resolved.APIKey == ""
	if hotkeyMode && strings.TrimSpace(resolved.Org) == "" {
		// Hotkey mode defaults the org slug to the signer's ss58 address
		// (overridable). Pending backend confirmation.
		resolved.Org = signer.SS58Address()
	}

	base := newBaseTransport(resolved)
	publicHTTP := newHTTPClientFromTransport(resolved, base, true)
	publicStream := newHTTPClientFromTransport(resolved, base, false)
	nonces := &nonceSource{}

	c := &Client{
		cfg:                        resolved,
		publicHTTP:                 publicHTTP,
		signer:                     signer,
		nonces:                     nonces,
		clock:                      state.now,
		receiverExplicit:           receiverExplicit,
		serviceDocumentURLExplicit: serviceDocumentURLExplicit,
		hotkeyMode:                 hotkeyMode,
		ownsHTTP:                   true,
		docCache:                   &serviceDocCache{},
	}
	c.initServices()

	// Every signed request resolves its receiver through the service document
	// when a custom receiver/document URL is configured or a document is
	// cached; the pinned Targon receiver is trusted without a fetch otherwise.
	resolveReceiver := func(ctx context.Context) (string, error) {
		return c.Gamma.resolveSignerReceiver(ctx)
	}
	httpClient := publicHTTP
	streamClient := publicStream
	var signedHTTP, signedStream, upgradeHTTP *http.Client
	if signer != nil {
		signedHTTP = newSignedHTTPClient(resolved, base, signer, resolved.Receiver, resolveReceiver, nonces, state.now, true)
		signedStream = newSignedHTTPClient(resolved, base, signer, resolved.Receiver, resolveReceiver, nonces, state.now, false)
		if hotkeyMode {
			httpClient = signedHTTP
			streamClient = signedStream
			upgradeHTTP = signedStream
		} else {
			// API-key+hotkey mode signs WebSocket upgrades explicitly; use a
			// non-redirecting copy of the stream client so signed upgrade
			// headers are never forwarded to a redirect target.
			noRedirect := *streamClient
			noRedirect.CheckRedirect = func(req *http.Request, via []*http.Request) error {
				return http.ErrUseLastResponse
			}
			upgradeHTTP = &noRedirect
		}
	}
	c.http = httpClient
	c.streamHTTP = streamClient
	c.signedHTTP = signedHTTP
	c.upgradeHTTP = upgradeHTTP
	return c, nil
}

// NewFromEnv is [New] with credentials taken from the environment / CLI profile.
func NewFromEnv(opts ...Option) (*Client, error) {
	return New(DefaultConfig(), opts...)
}

func resolveSigner(cfg Config) (Signer, error) {
	if cfg.Hotkey != "" {
		scheme, err := ParseScheme(cfg.HotkeyScheme)
		if err != nil {
			return nil, err
		}
		return KeypairFromURI(cfg.Hotkey, scheme)
	}
	if cfg.HotkeyFile != "" {
		return LoadKeyfile(cfg.HotkeyFile)
	}
	if cfg.Wallet != "" {
		wallet, hotkey := splitWalletSpec(cfg.Wallet)
		return LoadWalletKeypair(cfg.WalletPath, wallet, hotkey)
	}
	if cfg.HotkeyScheme != "" {
		if _, err := ParseScheme(cfg.HotkeyScheme); err != nil {
			return nil, err
		}
	}
	return nil, nil
}

func validateSigner(signer Signer) error {
	if signer == nil {
		return &ConfigError{Message: "signer must not be nil", ConfigKey: "hotkey"}
	}
	if err := validateSigningScheme(signer.Scheme()); err != nil {
		return err
	}
	if err := ValidateSS58(signer.SS58Address()); err != nil {
		return &ConfigError{
			Message:   "signer ss58 address is invalid: " + err.Error(),
			ConfigKey: "hotkey",
		}
	}
	return nil
}

// needsReceiverValidation reports whether the configured receiver must be
// resolved/validated against the service document. The pinned Targon receiver
// with the default service document URL is trusted without fetching the
// document; a configured receiver or a custom service document URL triggers
// document fetch and publisher validation.
func (c *Client) needsReceiverValidation() bool {
	return c.receiverExplicit || c.serviceDocumentURLExplicit
}

func (c *Client) initServices() {
	c.Inventory = &InventoryService{client: c}
	c.Workloads = &WorkloadService{client: c}
	c.VMs = &VMService{client: c}
	c.BareMetal = &BareMetalService{client: c}
	c.Sandboxes = &SandboxesService{client: c}
	c.Sandboxes.Templates = &SandboxTemplatesService{client: c}
	c.Sandboxes.Files = &SandboxFilesService{sandboxes: c.Sandboxes}
	c.Sandboxes.Terminals = &SandboxTerminalsService{sandboxes: c.Sandboxes}
	c.SSHKeys = &SSHKeyService{client: c}
	c.Projects = &ProjectService{client: c}
	c.Orgs = &OrgService{client: c}
	c.Members = &MemberService{client: c}
	c.APITokens = &APITokenService{client: c}
	c.ServiceTokens = &ServiceTokenService{client: c}
	c.Wallet = &WalletService{client: c}
	c.Credits = &CreditsService{client: c}
	c.Gamma = &GammaService{client: c}
}

// Config returns a copy of the resolved client configuration.
func (c *Client) Config() Config {
	return c.cfg
}

// Signer returns the configured hotkey signer, or nil in API-key-only mode.
func (c *Client) Signer() Signer {
	return c.signer
}

// Org returns the bound organization slug, which may be empty.
func (c *Client) Org() string {
	return c.cfg.Org
}

// RequireOrg returns the bound organization or a [ConfigError].
func (c *Client) RequireOrg() (string, error) {
	return c.cfg.RequireOrg()
}

func (c *Client) orgResourcePath(resource string, parts ...string) (string, error) {
	org, err := c.RequireOrg()
	if err != nil {
		return "", err
	}
	path, err := orgPath(org, resource)
	if err != nil {
		return "", err
	}
	return joinPath(path, parts...), nil
}

// ForOrg returns a client bound to slug that shares this client's HTTP transport.
func (c *Client) ForOrg(slug string) (*Client, error) {
	slug = strings.TrimSpace(slug)
	if slug == "" {
		return nil, &ConfigError{Message: "Organization slug must be a non-empty string.", ConfigKey: "org"}
	}
	clone := *c
	clone.cfg.Org = slug
	clone.ownsHTTP = false
	clone.initServices()
	return &clone, nil
}

// Close idle connections. Safe to call on a ForOrg clone (it is a no-op).
func (c *Client) Close() {
	if c == nil || !c.ownsHTTP {
		return
	}
	closed := map[*http.Client]bool{}
	for _, hc := range []*http.Client{c.http, c.streamHTTP, c.signedHTTP, c.publicHTTP, c.upgradeHTTP} {
		if hc == nil || closed[hc] {
			continue
		}
		closed[hc] = true
		hc.CloseIdleConnections()
	}
}
