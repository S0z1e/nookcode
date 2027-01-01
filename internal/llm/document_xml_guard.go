package llm

import (
	"fmt"
	"io"
)

// Bounds for OOXML markup shape. The depth cap in document.go stops deep
// nesting, but encoding/xml allocates a StartElement's whole Attr slice
// before the caller sees the token, so a tag carrying millions of duplicate
// attributes (44 KiB compressed) exhausts memory before any depth check
// runs. Likewise, millions of empty elements burn CPU in the token loop
// without producing text, so the collector cap never fires. The guard
// reader below rejects oversized tags before the decoder can allocate for
// them, and the token budget bounds total decoder work per entry and per
// archive.
const (
	// maxDocumentXMLTagBytes bounds one markup construct (start/end tag,
	// processing instruction, DOCTYPE). Legitimate OOXML tags are far
	// smaller; attribute values with embedded data URIs do not occur in
	// the parts extracted here.
	maxDocumentXMLTagBytes = 64 << 10
	// maxDocumentXMLAttrs bounds attributes on one element. Real OOXML
	// elements carry at most a few dozen.
	maxDocumentXMLAttrs = 1024
	// maxDocumentXMLEntryTokens bounds decoder tokens in one archive
	// entry; maxDocumentXMLArchiveTokens bounds the cumulative total
	// across entries (e.g. thousands of slides).
	maxDocumentXMLEntryTokens   = 2_000_000
	maxDocumentXMLArchiveTokens = 8_000_000
)

var errDocumentXMLTagTooLarge = fmt.Errorf("document XML tag exceeds %d bytes or %d attributes", maxDocumentXMLTagBytes, maxDocumentXMLAttrs)
var errDocumentXMLTokenBudget = fmt.Errorf("document XML token budget exceeded")

// documentXMLTokenBudget counts decoder tokens for one entry against both
// the per-entry cap and a shared archive-wide counter.
type documentXMLTokenBudget struct {
	entry int
	total *int
}

func (b *documentXMLTokenBudget) count() error {
	if b == nil {
		return nil
	}
	b.entry++
	if b.total != nil {
		*b.total++
		if *b.total > maxDocumentXMLArchiveTokens {
			return errDocumentXMLTokenBudget
		}
	}
	if b.entry > maxDocumentXMLEntryTokens {
		return errDocumentXMLTokenBudget
	}
	return nil
}

// xmlGuardReader is a streaming, quote-aware pre-scan of XML markup. It
// tracks just enough lexical state (tags, quoted attribute values,
// comments, CDATA, processing instructions, DOCTYPE) to measure tag length
// and attribute count without false positives on '>' or '=' inside quoted
// values, comments, or CDATA. Bytes are delivered to the decoder only after
// scanning; when a limit is crossed mid-chunk, delivery stops before the
// offending byte and the next Read reports the error, so the decoder never
// receives a complete oversized tag to allocate for. Reads are capped at
// 4 KiB so the decoder's own buffering cannot run far past the scan point.
type xmlGuardReader struct {
	r     io.Reader
	state xmlGuardState
	// match tracks progress through a literal opener ("--", "[CDATA[",
	// "DOCTYPE") after "<!".
	match    string
	matchIdx int
	quote    byte // active quote inside a tag/DOCTYPE, 0 when none
	tagBytes int  // bytes in current markup construct
	attrs    int  // '=' outside quotes in current tag
	brackets int  // '[' depth inside DOCTYPE internal subset
	err      error
	eof      bool
}

type xmlGuardState int

const (
	xmlText      xmlGuardState = iota
	xmlLT                      // saw '<'
	xmlBang                    // saw '<!'
	xmlBangMatch               // matching "--", "[CDATA[" or "DOCTYPE"
	xmlComment
	xmlCommentDash  // saw '-' in comment
	xmlCommentDash2 // saw '--' in comment
	xmlCDATA
	xmlCDATABracket  // saw ']' in CDATA
	xmlCDATABracket2 // saw ']]' in CDATA
	xmlPI
	xmlPIQuestion // saw '?' in PI
	xmlDoctype
	xmlTag
)

func newXMLGuardReader(r io.Reader) *xmlGuardReader {
	return &xmlGuardReader{r: r}
}

func (g *xmlGuardReader) Read(p []byte) (int, error) {
	if g.err != nil {
		return 0, g.err
	}
	if g.eof {
		return 0, io.EOF
	}
	if len(p) > 4096 {
		p = p[:4096]
	}
	n, err := g.r.Read(p)
	for i := 0; i < n; i++ {
		if !g.scan(p[i]) {
			g.err = errDocumentXMLTagTooLarge
			if i == 0 {
				return 0, g.err
			}
			return i, nil
		}
	}
	if err == io.EOF {
		g.eof = true
		if n == 0 {
			return 0, io.EOF
		}
		return n, nil
	}
	return n, err
}

// scan consumes one byte and reports whether it may be delivered.
func (g *xmlGuardReader) scan(c byte) bool {
	switch g.state {
	case xmlText:
		if c == '<' {
			g.state = xmlLT
			g.tagBytes = 1
			g.attrs = 0
			g.quote = 0
		}
		return true
	case xmlLT:
		g.tagBytes++
		switch c {
		case '!':
			g.state = xmlBang
		case '?':
			g.state = xmlPI
		default: // element start or '/' end tag
			g.state = xmlTag
			return g.scanTag(c)
		}
		return true
	case xmlBang:
		g.tagBytes++
		switch c {
		case '-':
			g.match, g.matchIdx, g.state = "-", 0, xmlBangMatch
		case '[':
			g.match, g.matchIdx, g.state = "CDATA[", 0, xmlBangMatch
		case 'D':
			g.match, g.matchIdx, g.state = "OCTYPE", 0, xmlBangMatch
		default:
			// Unknown declaration: treat like DOCTYPE (quote/bracket aware).
			g.state = xmlDoctype
			g.brackets = 0
			return g.scanDoctype(c)
		}
		return true
	case xmlBangMatch:
		g.tagBytes++
		if c != g.match[g.matchIdx] {
			// Not the opener it looked like; fall back to declaration scan.
			g.state = xmlDoctype
			g.brackets = 0
			return g.scanDoctype(c)
		}
		g.matchIdx++
		if g.matchIdx < len(g.match) {
			return true
		}
		switch g.match {
		case "-":
			g.state = xmlComment
		case "CDATA[":
			g.state = xmlCDATA
		default: // "OCTYPE"
			g.state = xmlDoctype
			g.brackets = 0
		}
		return true
	case xmlComment:
		if c == '-' {
			g.state = xmlCommentDash
		}
		return true
	case xmlCommentDash:
		if c == '-' {
			g.state = xmlCommentDash2
		} else {
			g.state = xmlComment
		}
		return true
	case xmlCommentDash2:
		switch c {
		case '>':
			g.state = xmlText
		case '-': // stay
		default:
			g.state = xmlComment
		}
		return true
	case xmlCDATA:
		if c == ']' {
			g.state = xmlCDATABracket
		}
		return true
	case xmlCDATABracket:
		if c == ']' {
			g.state = xmlCDATABracket2
		} else {
			g.state = xmlCDATA
		}
		return true
	case xmlCDATABracket2:
		switch c {
		case '>':
			g.state = xmlText
		case ']': // stay
		default:
			g.state = xmlCDATA
		}
		return true
	case xmlPI:
		g.tagBytes++
		if g.tagBytes > maxDocumentXMLTagBytes {
			return false
		}
		if c == '?' {
			g.state = xmlPIQuestion
		}
		return true
	case xmlPIQuestion:
		g.tagBytes++
		if g.tagBytes > maxDocumentXMLTagBytes {
			return false
		}
		switch c {
		case '>':
			g.state = xmlText
		case '?': // stay
		default:
			g.state = xmlPI
		}
		return true
	case xmlDoctype:
		return g.scanDoctype(c)
	case xmlTag:
		return g.scanTag(c)
	}
	return true
}

func (g *xmlGuardReader) scanTag(c byte) bool {
	g.tagBytes++
	if g.tagBytes > maxDocumentXMLTagBytes {
		return false
	}
	if g.quote != 0 {
		if c == g.quote {
			g.quote = 0
		}
		return true
	}
	switch c {
	case '"', '\'':
		g.quote = c
	case '=':
		g.attrs++
		if g.attrs > maxDocumentXMLAttrs {
			return false
		}
	case '>':
		g.state = xmlText
	}
	return true
}

func (g *xmlGuardReader) scanDoctype(c byte) bool {
	g.tagBytes++
	if g.tagBytes > maxDocumentXMLTagBytes {
		return false
	}
	if g.quote != 0 {
		if c == g.quote {
			g.quote = 0
		}
		return true
	}
	switch c {
	case '"', '\'':
		g.quote = c
	case '[':
		g.brackets++
	case ']':
		if g.brackets > 0 {
			g.brackets--
		}
	case '>':
		if g.brackets == 0 {
			g.state = xmlText
		}
	}
	return true
}
