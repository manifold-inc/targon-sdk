package targon

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"time"

	"github.com/coder/websocket"
)

type SandboxTerminalsService struct {
	sandboxes *SandboxesService
}

func (s *SandboxTerminalsService) List(ctx context.Context, workloadUID string) ([]TerminalSession, error) {
	workloadUID, err := requireNonEmpty(workloadUID, "workload_uid")
	if err != nil {
		return nil, err
	}
	path, err := s.sandboxes.path(workloadUID, "terminals")
	if err != nil {
		return nil, err
	}
	var out []TerminalSession
	if err := s.sandboxes.client.do(ctx, http.MethodGet, path, nil, nil, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func (s *SandboxTerminalsService) Create(ctx context.Context, workloadUID string, cols, rows int) (*TerminalSession, error) {
	workloadUID, err := requireNonEmpty(workloadUID, "workload_uid")
	if err != nil {
		return nil, err
	}
	if cols == 0 {
		cols = 80
	}
	if rows == 0 {
		rows = 24
	}
	if cols < 1 || cols > MaxSandboxTerminalDimension {
		return nil, validation("cols must be between 1 and 1000", "cols", cols)
	}
	if rows < 1 || rows > MaxSandboxTerminalDimension {
		return nil, validation("rows must be between 1 and 1000", "rows", rows)
	}
	path, err := s.sandboxes.path(workloadUID, "terminals")
	if err != nil {
		return nil, err
	}
	var out TerminalSession
	err = s.sandboxes.client.doNoRetry(ctx, http.MethodPost, path, nil, map[string]int{"cols": cols, "rows": rows}, &out)
	return &out, err
}

func (s *SandboxTerminalsService) Delete(ctx context.Context, workloadUID, terminalID string) error {
	workloadUID, err := requireNonEmpty(workloadUID, "workload_uid")
	if err != nil {
		return err
	}
	if err := validateTerminalID(terminalID); err != nil {
		return err
	}
	path, err := s.sandboxes.path(workloadUID, "terminals", terminalID)
	if err != nil {
		return err
	}
	return s.sandboxes.client.doNoRetry(ctx, http.MethodDelete, path, nil, nil, nil)
}

// Connect opens the terminal's raw binary PTY WebSocket. Unless UseBearer is
// set, it mints a fresh single-use access ticket immediately before dialing.
func (s *SandboxTerminalsService) Connect(ctx context.Context, workloadUID, terminalID string, options ConnectTerminalOptions) (*TerminalConnection, error) {
	workloadUID, err := requireNonEmpty(workloadUID, "workload_uid")
	if err != nil {
		return nil, err
	}
	if err := validateTerminalID(terminalID); err != nil {
		return nil, err
	}
	path, err := s.sandboxes.path(workloadUID, "terminals", terminalID, "ws")
	if err != nil {
		return nil, err
	}
	rawURL, err := websocketURL(s.sandboxes.client.url(path, nil))
	if err != nil {
		return nil, err
	}
	headers := http.Header{}
	dialCtx := ctx
	dialClient := s.sandboxes.client.streamHTTP
	// In hotkey-only mode streamHTTP carries btauthTransport and signs the
	// upgrade itself; otherwise a Signed upgrade is signed here explicitly.
	streamSigns := s.sandboxes.client.hotkeyMode
	switch {
	case options.Signed:
		// Experimental: btauth/1 on WebSocket upgrades is unconfirmed by the
		// Targon backend. Sign the exact path+query the upgrade will send.
		if s.sandboxes.client.signer == nil {
			return nil, &ConfigError{
				Message:   "a hotkey signer is required for signed WebSocket upgrades",
				ConfigKey: "hotkey",
			}
		}
		receiver, err := s.sandboxes.client.Gamma.resolveSignerReceiver(ctx)
		if err != nil {
			return nil, err
		}
		if s.sandboxes.client.upgradeHTTP != nil {
			dialClient = s.sandboxes.client.upgradeHTTP
		}
		if streamSigns {
			dialCtx = withBtauthReceiver(ctx, receiver)
		} else {
			u, err := url.Parse(rawURL)
			if err != nil {
				return nil, &ValidationError{Message: "invalid websocket URL", Field: "url"}
			}
			nonce := s.sandboxes.client.nonces.next(s.sandboxes.client.clock().UnixNano())
			signedHeaders, err := SignRequest(s.sandboxes.client.signer, http.MethodGet, u.RequestURI(), nil, nonce, receiver)
			if err != nil {
				return nil, err
			}
			for k, v := range signedHeaders {
				headers.Set(k, v)
			}
		}
	case options.UseBearer && s.sandboxes.client.cfg.APIKey != "":
		headers.Set("Authorization", "Bearer "+s.sandboxes.client.cfg.APIKey)
	default:
		ticket, err := s.sandboxes.MintAccessTicket(ctx, workloadUID, options.TicketTTL)
		if err != nil {
			return nil, err
		}
		if time.Until(ticket.ExpiresAt) < 5*time.Second {
			return nil, &AccessTicketError{APIError: APIError{
				StatusCode:  http.StatusUnauthorized,
				Message:     "newly minted access ticket expires too soon to connect",
				Reason:      "WORKLOAD_ACCESS_TICKET_EXPIRES_TOO_SOON",
				WorkloadUID: workloadUID,
			}}
		}
		rawURL, err = addTicket(rawURL, ticket.Ticket)
		if err != nil {
			return nil, err
		}
		if streamSigns {
			// Hotkey mode: btauthTransport signs the upgrade; validate/adopt
			// the receiver from the service document.
			receiver, err := s.sandboxes.client.Gamma.resolveSignerReceiver(ctx)
			if err != nil {
				return nil, err
			}
			dialCtx = withBtauthReceiver(ctx, receiver)
		}
	}
	conn, response, err := websocket.Dial(dialCtx, rawURL, &websocket.DialOptions{
		HTTPClient: dialClient,
		HTTPHeader: headers,
	})
	if err != nil {
		if response != nil {
			defer response.Body.Close()
			raw, _ := io.ReadAll(response.Body)
			if redirErr := redirectError(response); redirErr != nil {
				return nil, redirErr
			}
			if apiErr := apiErrorFromResponse(response, raw); apiErr != nil {
				if !options.UseBearer && !options.Signed && response.StatusCode == http.StatusUnauthorized {
					var base *APIError
					if errors.As(apiErr, &base) {
						return nil, &AccessTicketError{APIError: *base}
					}
				}
				return nil, apiErr
			}
		}
		return nil, &NetworkError{Message: "terminal websocket dial failed", Cause: err}
	}
	return &TerminalConnection{conn: conn}, nil
}

type TerminalConnection struct {
	conn *websocket.Conn
}

// Read reads one raw binary PTY frame.
func (c *TerminalConnection) Read(ctx context.Context) ([]byte, error) {
	if c == nil || c.conn == nil {
		return nil, &NetworkError{Message: "terminal connection is closed"}
	}
	messageType, data, err := c.conn.Read(ctx)
	if err != nil {
		return nil, err
	}
	if messageType != websocket.MessageBinary {
		return nil, fmt.Errorf("terminal websocket received non-binary message type %d", messageType)
	}
	return data, nil
}

// Write sends one raw binary PTY frame.
func (c *TerminalConnection) Write(ctx context.Context, data []byte) error {
	if c == nil || c.conn == nil {
		return &NetworkError{Message: "terminal connection is closed"}
	}
	return c.conn.Write(ctx, websocket.MessageBinary, data)
}

func (c *TerminalConnection) Close() error {
	if c == nil || c.conn == nil {
		return nil
	}
	err := c.conn.Close(websocket.StatusNormalClosure, "")
	c.conn = nil
	return err
}

func websocketURL(raw string) (string, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return "", err
	}
	switch u.Scheme {
	case "http":
		u.Scheme = "ws"
	case "https":
		u.Scheme = "wss"
	default:
		return "", fmt.Errorf("unsupported websocket base URL scheme %q", u.Scheme)
	}
	return u.String(), nil
}
