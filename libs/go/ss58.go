package targon

import (
	"fmt"
	"strings"

	"github.com/mr-tron/base58"
	"golang.org/x/crypto/blake2b"
)

// SS58Format is the Bittensor / generic Substrate address format.
const SS58Format uint16 = 42

// SS58Error reports an invalid SS58 address. Reason is one of "empty",
// "invalid_base58", "invalid_length", "invalid_checksum", or "wrong_prefix".
type SS58Error struct {
	Reason  string
	Address string
	Prefix  uint16
}

func (e *SS58Error) Error() string {
	if e == nil {
		return ""
	}
	switch e.Reason {
	case "empty":
		return "ss58 address is empty"
	case "invalid_base58":
		return fmt.Sprintf("ss58 address %q is not valid base58", e.Address)
	case "invalid_length":
		return fmt.Sprintf("ss58 address %q has invalid length", e.Address)
	case "invalid_checksum":
		return fmt.Sprintf("ss58 address %q has an invalid checksum", e.Address)
	case "wrong_prefix":
		return fmt.Sprintf("ss58 address %q has prefix %d, want %d", e.Address, e.Prefix, SS58Format)
	default:
		return fmt.Sprintf("invalid ss58 address %q", e.Address)
	}
}

// SS58Account is a decoded SS58 address.
type SS58Account struct {
	Prefix    uint16
	PublicKey [32]byte
}

const base58Alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

// SS58Encode encodes a 32-byte public key with the Bittensor SS58 prefix (42).
func SS58Encode(pubkey []byte) (string, error) {
	return SS58EncodePrefix(SS58Format, pubkey)
}

// SS58EncodePrefix encodes a 32-byte public key with an explicit SS58 prefix.
func SS58EncodePrefix(prefix uint16, pubkey []byte) (string, error) {
	if len(pubkey) != 32 {
		return "", &SS58Error{Reason: "invalid_length"}
	}
	var prefixBytes []byte
	switch {
	case prefix <= 63:
		prefixBytes = []byte{byte(prefix)}
	case prefix <= 16383:
		first := byte((prefix & 0b0000_0000_1111_1100) >> 2)
		second := byte(prefix>>8) | byte(prefix&0b11)<<6
		prefixBytes = []byte{first | 0b0100_0000, second}
	default:
		return "", fmt.Errorf("ss58 prefix %d out of range", prefix)
	}
	body := append(prefixBytes, pubkey...)
	hash := blake2b.Sum512(append([]byte("SS58PRE"), body...))
	payload := append(body, hash[0], hash[1])
	return base58.Encode(payload), nil
}

// SS58Decode decodes an SS58 address, validating base58, length, and checksum.
// It accepts any valid prefix; use ValidateSS58 to require the Bittensor prefix.
func SS58Decode(address string) (SS58Account, error) {
	trimmed := strings.TrimSpace(address)
	if trimmed == "" {
		return SS58Account{}, &SS58Error{Reason: "empty", Address: address}
	}
	for _, r := range trimmed {
		if !strings.ContainsRune(base58Alphabet, r) {
			return SS58Account{}, &SS58Error{Reason: "invalid_base58", Address: address}
		}
	}
	data, err := base58.Decode(trimmed)
	if err != nil || len(data) == 0 {
		return SS58Account{}, &SS58Error{Reason: "invalid_base58", Address: address}
	}
	if len(data) < 2 {
		return SS58Account{}, &SS58Error{Reason: "invalid_length", Address: address}
	}
	var prefixLen int
	var prefix uint16
	switch {
	case data[0] <= 63:
		prefixLen = 1
		prefix = uint16(data[0])
	case data[0] <= 127:
		if len(data) < 2 {
			return SS58Account{}, &SS58Error{Reason: "invalid_length", Address: address}
		}
		lower := (uint16(data[0]&0x3f) << 2) | uint16(data[1]>>6)
		upper := uint16(data[1] & 0b0011_1111)
		prefixLen = 2
		prefix = lower | (upper << 8)
	default:
		return SS58Account{}, &SS58Error{Reason: "invalid_length", Address: address}
	}
	if len(data) != prefixLen+32+2 {
		return SS58Account{}, &SS58Error{Reason: "invalid_length", Address: address}
	}
	body := data[:len(data)-2]
	hash := blake2b.Sum512(append([]byte("SS58PRE"), body...))
	if data[len(data)-2] != hash[0] || data[len(data)-1] != hash[1] {
		return SS58Account{}, &SS58Error{Reason: "invalid_checksum", Address: address}
	}
	var out SS58Account
	out.Prefix = prefix
	copy(out.PublicKey[:], data[prefixLen:len(data)-2])
	return out, nil
}

// ValidateSS58 requires a well-formed SS58 address with the Bittensor prefix (42).
func ValidateSS58(address string) error {
	acct, err := SS58Decode(address)
	if err != nil {
		return err
	}
	if acct.Prefix != SS58Format {
		return &SS58Error{Reason: "wrong_prefix", Address: address, Prefix: acct.Prefix}
	}
	return nil
}
