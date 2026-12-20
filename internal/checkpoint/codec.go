package checkpoint

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"unicode/utf8"
)

func Encode(s State) ([]byte, error) {
	if err := s.validate(); err != nil {
		return nil, err
	}
	b, err := json.Marshal(s)
	if err != nil {
		return nil, err
	}
	if len(b) > MaxBytes {
		return nil, fmt.Errorf("checkpoint exceeds %d encoded bytes", MaxBytes)
	}
	return b, nil
}

func Decode(data []byte) (State, error) {
	if len(data) > MaxBytes {
		return State{}, fmt.Errorf("checkpoint exceeds %d encoded bytes", MaxBytes)
	}
	if err := validateCanonicalJSON(data); err != nil {
		return State{}, err
	}
	var out State
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&out); err != nil {
		return State{}, fmt.Errorf("decode checkpoint: %w", err)
	}
	// A compact input may expand under the canonical encoder (for example
	// literal HTML characters). Every decoded state must remain re-encodable.
	normalizeEmptySlices(&out)
	if err := out.validateStructure(); err != nil {
		return State{}, err
	}
	if _, err := encodeToScratch(&out, MaxBytes, nil); err != nil {
		return State{}, err
	}
	return out, nil
}

// canonicalJSONScanner fuses UTF-8 validation, UTF-16 surrogate escape checking,
// nesting depth bounding, canonical lowercase-ASCII field name enforcement, and
// duplicate-key rejection into a single zero-allocation pass.
type canonicalJSONScanner struct {
	data    []byte
	pos     int
	keysBuf [64][2]int
	keys    [][2]int
}

func validateCanonicalJSON(data []byte) error {
	s := canonicalJSONScanner{data: data}
	s.keys = s.keysBuf[:0]
	if err := s.scanValue(0); err != nil {
		return err
	}
	s.skipWS()
	if s.pos != len(s.data) {
		return fmt.Errorf("trailing checkpoint data")
	}
	return nil
}

func (s *canonicalJSONScanner) skipWS() {
	for s.pos < len(s.data) {
		switch s.data[s.pos] {
		case ' ', '\t', '\n', '\r':
			s.pos++
		default:
			return
		}
	}
}

func (s *canonicalJSONScanner) scanValue(depth int) error {
	if depth > 32 {
		return fmt.Errorf("checkpoint JSON nesting exceeds limit")
	}
	s.skipWS()
	if s.pos >= len(s.data) {
		return io.ErrUnexpectedEOF
	}
	switch s.data[s.pos] {
	case '{':
		return s.scanObject(depth)
	case '[':
		return s.scanArray(depth)
	case '"':
		return s.scanString()
	case 't':
		return s.expectLiteral("true")
	case 'f':
		return s.expectLiteral("false")
	case 'n':
		return s.expectLiteral("null")
	case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		return s.scanNumber()
	default:
		return fmt.Errorf("invalid checkpoint JSON value")
	}
}

func (s *canonicalJSONScanner) scanObject(depth int) error {
	s.pos++ // '{'
	s.skipWS()
	if s.pos < len(s.data) && s.data[s.pos] == '}' {
		s.pos++
		return nil
	}
	base := len(s.keys)
	var largeSeen map[string]struct{}
	for {
		s.skipWS()
		if s.pos >= len(s.data) || s.data[s.pos] != '"' {
			return fmt.Errorf("invalid checkpoint JSON field")
		}
		kStart, kEnd, err := s.scanKey()
		if err != nil {
			return err
		}
		rawKey := s.data[kStart:kEnd]
		if largeSeen != nil {
			if _, dup := largeSeen[string(rawKey)]; dup {
				return fmt.Errorf("duplicate checkpoint JSON field %q", rawKey)
			}
			largeSeen[string(rawKey)] = struct{}{}
		} else {
			for i := base; i < len(s.keys); i++ {
				if bytes.Equal(s.data[s.keys[i][0]:s.keys[i][1]], rawKey) {
					return fmt.Errorf("duplicate checkpoint JSON field %q", rawKey)
				}
			}
			if len(s.keys)-base < 32 {
				s.keys = append(s.keys, [2]int{kStart, kEnd})
			} else {
				largeSeen = make(map[string]struct{}, 40)
				for i := base; i < len(s.keys); i++ {
					largeSeen[string(s.data[s.keys[i][0]:s.keys[i][1]])] = struct{}{}
				}
				largeSeen[string(rawKey)] = struct{}{}
			}
		}
		s.skipWS()
		if s.pos >= len(s.data) || s.data[s.pos] != ':' {
			return fmt.Errorf("invalid checkpoint JSON object separator")
		}
		s.pos++
		if err := s.scanValue(depth + 1); err != nil {
			return err
		}
		s.skipWS()
		if s.pos >= len(s.data) {
			return io.ErrUnexpectedEOF
		}
		if s.data[s.pos] == ',' {
			s.pos++
			continue
		}
		if s.data[s.pos] == '}' {
			s.pos++
			s.keys = s.keys[:base]
			return nil
		}
		return fmt.Errorf("invalid checkpoint JSON delimiter")
	}
}

func (s *canonicalJSONScanner) scanArray(depth int) error {
	s.pos++ // '['
	s.skipWS()
	if s.pos < len(s.data) && s.data[s.pos] == ']' {
		s.pos++
		return nil
	}
	for {
		if err := s.scanValue(depth + 1); err != nil {
			return err
		}
		s.skipWS()
		if s.pos >= len(s.data) {
			return io.ErrUnexpectedEOF
		}
		if s.data[s.pos] == ',' {
			s.pos++
			continue
		}
		if s.data[s.pos] == ']' {
			s.pos++
			return nil
		}
		return fmt.Errorf("invalid checkpoint JSON delimiter")
	}
}

// All version-one field names use raw lowercase ASCII [a-z0-9_]. Rejecting
// escapes, uppercase, and non-ASCII bytes prevents encoding/json's Unicode
// folding or escape aliasing from silently overwriting fields.
func (s *canonicalJSONScanner) scanKey() (int, int, error) {
	s.pos++ // opening '"'
	start := s.pos
	for s.pos < len(s.data) {
		c := s.data[s.pos]
		if c == '"' {
			end := s.pos
			s.pos++
			return start, end, nil
		}
		if !(c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '_') {
			return 0, 0, fmt.Errorf("noncanonical checkpoint JSON field")
		}
		s.pos++
	}
	return 0, 0, io.ErrUnexpectedEOF
}

// scanString validates UTF-8 and rejects invalid or unpaired UTF-16 surrogate
// escapes before encoding/json can silently repair them with U+FFFD.
func (s *canonicalJSONScanner) scanString() error {
	s.pos++ // opening '"'
	data := s.data
	i := s.pos
	for i < len(data) {
		c := data[i]
		if c >= 0x20 && c < utf8.RuneSelf && c != '"' && c != '\\' {
			i++
			continue
		}
		if c == '"' {
			s.pos = i + 1
			return nil
		}
		if c == '\\' {
			i++
			if i >= len(data) {
				return fmt.Errorf("incomplete checkpoint Unicode escape")
			}
			switch data[i] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				i++
			case 'u':
				if i+4 >= len(data) {
					return fmt.Errorf("incomplete checkpoint Unicode escape")
				}
				n, err := parseHex4(data[i+1 : i+5])
				if err != nil {
					return err
				}
				i += 5
				if n >= 0xd800 && n <= 0xdbff {
					if i+5 >= len(data) || data[i] != '\\' || data[i+1] != 'u' {
						return fmt.Errorf("unpaired checkpoint Unicode surrogate")
					}
					low, err := parseHex4(data[i+2 : i+6])
					if err != nil {
						return err
					}
					if low < 0xdc00 || low > 0xdfff {
						return fmt.Errorf("unpaired checkpoint Unicode surrogate")
					}
					i += 6
				} else if n >= 0xdc00 && n <= 0xdfff {
					return fmt.Errorf("unpaired checkpoint Unicode surrogate")
				}
			default:
				return fmt.Errorf("invalid checkpoint JSON escape")
			}
			continue
		}
		if c < 0x20 {
			return fmt.Errorf("invalid checkpoint JSON control character")
		}
		r, size := utf8.DecodeRune(data[i:])
		if r == utf8.RuneError && size == 1 {
			return fmt.Errorf("checkpoint is not valid UTF-8")
		}
		i += size
	}
	return io.ErrUnexpectedEOF
}

func (s *canonicalJSONScanner) expectLiteral(lit string) error {
	if s.pos+len(lit) > len(s.data) || string(s.data[s.pos:s.pos+len(lit)]) != lit {
		return fmt.Errorf("invalid checkpoint JSON literal")
	}
	s.pos += len(lit)
	return nil
}

func (s *canonicalJSONScanner) scanNumber() error {
	data := s.data
	i := s.pos
	if i < len(data) && data[i] == '-' {
		i++
	}
	if i >= len(data) {
		return fmt.Errorf("invalid checkpoint JSON number")
	}
	if data[i] == '0' {
		i++
	} else if data[i] >= '1' && data[i] <= '9' {
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	} else {
		return fmt.Errorf("invalid checkpoint JSON number")
	}
	if i < len(data) && data[i] == '.' {
		i++
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return fmt.Errorf("invalid checkpoint JSON number")
		}
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	}
	if i < len(data) && (data[i] == 'e' || data[i] == 'E') {
		i++
		if i < len(data) && (data[i] == '+' || data[i] == '-') {
			i++
		}
		if i >= len(data) || data[i] < '0' || data[i] > '9' {
			return fmt.Errorf("invalid checkpoint JSON number")
		}
		for i < len(data) && data[i] >= '0' && data[i] <= '9' {
			i++
		}
	}
	s.pos = i
	return nil
}

func parseHex4(p []byte) (uint16, error) {
	var n uint16
	for _, c := range p {
		var digit byte
		switch {
		case c >= '0' && c <= '9':
			digit = c - '0'
		case c >= 'a' && c <= 'f':
			digit = c - 'a' + 10
		case c >= 'A' && c <= 'F':
			digit = c - 'A' + 10
		default:
			return 0, fmt.Errorf("invalid checkpoint Unicode escape")
		}
		n = n*16 + uint16(digit)
	}
	return n, nil
}
