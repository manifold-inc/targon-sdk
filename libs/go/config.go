package targon

import (
	"fmt"
	"os"
	"strings"
	"time"
)

// Config holds client authentication and transport settings.
type Config struct {
	APIKey  string
	Org     string
	Profile string
	BaseURL string
	// Timeout is the default deadline for an ordinary JSON request when the
	// caller does not set one on the context. Exec, file transfer, and wait
	// loops use their own deadlines and are not capped by this value.
	Timeout    time.Duration
	MaxRetries int
	// SkipTLSVerify disables TLS certificate verification. Prefer leaving this
	// false except in tests.
	SkipTLSVerify bool
	UserAgent     string

	// Hotkey is a Substrate URI ("//Alice", a mnemonic, or a 0x-prefixed
	// 32-byte seed) used for btauth/1 signing. Dev URIs are for tests only.
	Hotkey string
	// HotkeyScheme selects "sr25519" (default) or "ed25519" for Hotkey.
	HotkeyScheme string
	// Wallet selects a Bittensor wallet hotkey as "wallet" or
	// "wallet/hotkey" under WalletPath.
	Wallet string
	// WalletPath overrides ~/.bittensor/wallets.
	WalletPath string
	// HotkeyFile is the path to an unencrypted Bittensor hotkey JSON keyfile.
	HotkeyFile string
	// Receiver is the service hotkey SS58 used in X-Bittensor-Receiver. It
	// defaults to DefaultServiceHotkey and is validated against the service
	// document's publishers.
	Receiver string
	// ServiceDocumentURL is the gamma service document URL. It defaults to
	// DefaultServiceDocumentURL.
	ServiceDocumentURL string
	// BalanceURL overrides the balance endpoint discovered from the service
	// document.
	BalanceURL string
}

// DefaultConfig returns production defaults. APIKey and Org are still resolved
// by [New] / [NewFromEnv].
func DefaultConfig() Config {
	return Config{
		BaseURL:    DefaultBaseURL,
		Timeout:    30 * time.Second,
		MaxRetries: 3,
	}
}

func (c Config) resolve() (Config, error) {
	resolved, err := c.resolveFields()
	if err != nil {
		return Config{}, err
	}
	if resolved.APIKey == "" && resolved.Hotkey == "" && resolved.Wallet == "" && resolved.HotkeyFile == "" {
		return Config{}, &ConfigError{
			Message:   "API key is required. Provide it via Config.APIKey or set TARGON_API_KEY.",
			ConfigKey: "api_key",
		}
	}
	return resolved, nil
}

// resolveFields fills defaults and environment fallbacks without requiring a
// credential, so New can validate options that supply a signer directly.
func (c Config) resolveFields() (Config, error) {
	if c.BaseURL == "" {
		c.BaseURL = DefaultBaseURL
	}
	c.BaseURL = strings.TrimRight(strings.TrimSpace(c.BaseURL), "/")
	if c.BaseURL == "" {
		return Config{}, &ConfigError{Message: "base_url must be a non-empty string", ConfigKey: "base_url"}
	}
	if c.Timeout < 0 {
		return Config{}, &ConfigError{Message: "timeout must be non-negative", ConfigKey: "timeout"}
	}
	if c.Timeout == 0 {
		c.Timeout = 30 * time.Second
	}
	if c.MaxRetries < 0 {
		return Config{}, &ConfigError{Message: "max_retries must be non-negative", ConfigKey: "max_retries"}
	}
	if c.MaxRetries == 0 {
		c.MaxRetries = 3
	}

	c.Profile = getProfile(c.Profile)
	key := strings.TrimSpace(c.APIKey)
	if key == "" {
		key = getAPIKey(c.Profile)
	}
	c.APIKey = key

	c.Hotkey = strings.TrimSpace(c.Hotkey)
	if c.Hotkey == "" {
		c.Hotkey = strings.TrimSpace(os.Getenv(hotkeyEnv))
	}
	c.HotkeyScheme = strings.TrimSpace(c.HotkeyScheme)
	if c.HotkeyScheme == "" {
		c.HotkeyScheme = strings.TrimSpace(os.Getenv(hotkeySchemeEnv))
	}
	c.Wallet = strings.TrimSpace(c.Wallet)
	if c.Wallet == "" {
		c.Wallet = strings.TrimSpace(os.Getenv(walletEnv))
	}
	c.WalletPath = strings.TrimSpace(c.WalletPath)
	if c.WalletPath == "" {
		c.WalletPath = strings.TrimSpace(os.Getenv(walletPathEnv))
	}
	c.HotkeyFile = strings.TrimSpace(c.HotkeyFile)
	if c.HotkeyFile == "" {
		c.HotkeyFile = strings.TrimSpace(os.Getenv(hotkeyFileEnv))
	}
	c.Receiver = firstNonEmpty(c.Receiver, os.Getenv(serviceHotkeyEnv), os.Getenv(receiverEnv), DefaultServiceHotkey)
	if err := ValidateSS58(c.Receiver); err != nil {
		return Config{}, &ConfigError{
			Message:   fmt.Sprintf("receiver hotkey %q is not a valid ss58 address: %v", c.Receiver, err),
			ConfigKey: "receiver",
		}
	}
	c.ServiceDocumentURL = firstNonEmpty(c.ServiceDocumentURL, os.Getenv(serviceDocumentURLEnv), DefaultServiceDocumentURL)
	c.BalanceURL = firstNonEmpty(c.BalanceURL, os.Getenv(balanceURLEnv))
	c.Org = getOrg(c.Org, c.Profile)
	c.UserAgent = strings.TrimSpace(c.UserAgent)
	if c.UserAgent == "" {
		c.UserAgent = fmt.Sprintf("targon-sdk-go/%s", Version)
	}
	return c, nil
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			return trimmed
		}
	}
	return ""
}

// RequireOrg returns the configured organization slug.
func (c Config) RequireOrg() (string, error) {
	if strings.TrimSpace(c.Org) != "" {
		return strings.TrimSpace(c.Org), nil
	}
	return "", &ConfigError{
		Message:   "organization is required. Pass Org on Config, set TARGON_ORG, or select one with `targon org use <slug>`.",
		ConfigKey: "org",
	}
}

func (c Config) headers() map[string]string {
	headers := map[string]string{
		"Content-Type": "application/json",
		"Accept":       "application/json",
		"User-Agent":   c.UserAgent,
	}
	if c.APIKey != "" {
		headers["Authorization"] = "Bearer " + c.APIKey
	}
	return headers
}
