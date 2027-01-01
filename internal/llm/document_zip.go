package llm

import (
	"bytes"
	"encoding/binary"
	"fmt"
)

// Zip end-of-central-directory signatures (APPNOTE 4.3.12/4.3.14/4.3.15).
const (
	zipEOCDSignature       = 0x06054b50
	zip64EOCDSignature     = 0x06064b50
	zip64LocatorSignature  = 0x07064b50
	zipEOCDMinSize         = 22
	zip64LocatorSize       = 20
	zipMaxCommentSize      = 0xffff
	zip64CountSentinel     = 0xffff
	zip64SizeSentinel      = 0xffffffff
	zipEOCDCountOffset     = 10 // total central-directory entries, uint16
	zipEOCDCommentLenOff   = 20
	zip64LocatorRecordOff  = 8  // offset of zip64 EOCD record, uint64
	zip64EOCDCountOffset   = 32 // total central-directory entries, uint64
	zip64EOCDMinRecordSize = 56
)

// checkDocumentArchiveEntryCount rejects archives whose end-of-central-
// directory declares more than maxDocumentArchiveEntries entries, before
// zip.NewReader parses (and allocates for) the whole central directory. A
// crafted archive can declare hundreds of thousands of entries pointing at
// one local header; the post-parse cap in openDocumentArchive would only
// fire after that allocation. Unparseable trailers return nil here and let
// zip.NewReader produce the authoritative error.
func checkDocumentArchiveEntryCount(data []byte) error {
	count, ok := zipDeclaredEntryCount(data)
	if ok && count > maxDocumentArchiveEntries {
		return fmt.Errorf("document archive declares %d entries, exceeds %d", count, maxDocumentArchiveEntries)
	}
	return nil
}

// zipDeclaredEntryCount reads the entry count from the EOCD record, following
// the zip64 locator when the 16-bit count is saturated.
func zipDeclaredEntryCount(data []byte) (uint64, bool) {
	eocd := findZipEOCD(data)
	if eocd < 0 {
		return 0, false
	}
	count := uint64(binary.LittleEndian.Uint16(data[eocd+zipEOCDCountOffset:]))
	if count != zip64CountSentinel {
		return count, true
	}
	// Saturated count: the real count lives in the zip64 EOCD record, found
	// via the locator immediately preceding the classic EOCD.
	locator := eocd - zip64LocatorSize
	if locator < 0 || binary.LittleEndian.Uint32(data[locator:]) != zip64LocatorSignature {
		return 0, false
	}
	record := binary.LittleEndian.Uint64(data[locator+zip64LocatorRecordOff:])
	if record > uint64(len(data)) || uint64(len(data))-record < zip64EOCDMinRecordSize {
		return 0, false
	}
	if binary.LittleEndian.Uint32(data[record:]) != zip64EOCDSignature {
		return 0, false
	}
	return binary.LittleEndian.Uint64(data[record+zip64EOCDCountOffset:]), true
}

// findZipEOCD returns the offset of the end-of-central-directory record whose
// comment length exactly reaches EOF, or -1. Scanning from the tail with the
// comment-length check avoids matching a signature embedded in the comment
// or in file data.
func findZipEOCD(data []byte) int {
	if len(data) < zipEOCDMinSize {
		return -1
	}
	window := len(data)
	if window > zipEOCDMinSize+zipMaxCommentSize {
		window = zipEOCDMinSize + zipMaxCommentSize
	}
	tail := data[len(data)-window:]
	signature := []byte{0x50, 0x4b, 0x05, 0x06}
	for search := len(tail); ; {
		index := bytes.LastIndex(tail[:search], signature)
		if index < 0 {
			return -1
		}
		offset := len(data) - window + index
		if offset+zipEOCDMinSize <= len(data) {
			comment := int(binary.LittleEndian.Uint16(data[offset+zipEOCDCommentLenOff:]))
			if offset+zipEOCDMinSize+comment == len(data) {
				return offset
			}
		}
		search = index
	}
}
