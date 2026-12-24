package session

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"nook/internal/checkpoint"
	"nook/internal/llm"
	"os"
	"path/filepath"
	"time"
)

const artifactRetention = 7 * 24 * time.Hour
const maxRetentionScanBytes = 512 << 20

// Child histories can be the only remaining references to an image. Include
// their transcripts and recovery fragments in the same bounded scan as sessions.
func retentionPaths() ([]string, error) {
	entries, err := artifactEntries()
	if err != nil {
		return nil, err
	}
	var paths []string
	remaining := maxArtifactScan - len(entries)
	for _, entry := range entries {
		path := filepath.Join(Dir(), entry.Name())
		paths = append(paths, path)
		if !entry.IsDir() || ValidateSessionID(entry.Name()) != nil {
			continue
		}
		dir := filepath.Join(path, subtaskDir)
		st, err := os.Lstat(dir)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !st.IsDir() {
			return nil, fmt.Errorf("subtask transcript directory must not be an alias: %s", dir)
		}
		f, err := os.OpenFile(dir, os.O_RDONLY|metadataReadFlags, 0)
		if err != nil {
			return nil, err
		}
		children, err := readArtifactEntries(f, remaining)
		f.Close()
		if err != nil {
			return nil, err
		}
		remaining -= len(children)
		for _, child := range children {
			paths = append(paths, filepath.Join(dir, child.Name()))
		}
	}

	// Include trashed session data so image blobs referenced by recoverable
	// sessions are not pruned while in trash.
	trashDir := TrashDir()
	trashEntries, err := os.ReadDir(trashDir)
	if err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	for _, te := range trashEntries {
		if !te.IsDir() || len(te.Name()) == 0 || te.Name()[0] == '.' {
			continue
		}
		dataDir := filepath.Join(trashDir, te.Name(), "data")
		st, err := os.Lstat(dataDir)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		if !st.IsDir() {
			continue
		}
		f, err := os.OpenFile(dataDir, os.O_RDONLY|metadataReadFlags, 0)
		if err != nil {
			return nil, err
		}
		items, err := readArtifactEntries(f, remaining)
		f.Close()
		if err != nil {
			return nil, err
		}
		remaining -= len(items)
		for _, item := range items {
			itemPath := filepath.Join(dataDir, item.Name())
			paths = append(paths, itemPath)
			if !item.IsDir() || ValidateSessionID(item.Name()) != nil {
				continue
			}
			subDir := filepath.Join(itemPath, subtaskDir)
			sst, err := os.Lstat(subDir)
			if os.IsNotExist(err) {
				continue
			}
			if err != nil {
				return nil, err
			}
			if !sst.IsDir() {
				continue
			}
			sf, err := os.OpenFile(subDir, os.O_RDONLY|metadataReadFlags, 0)
			if err != nil {
				return nil, err
			}
			children, err := readArtifactEntries(sf, remaining)
			sf.Close()
			if err != nil {
				return nil, err
			}
			remaining -= len(children)
			for _, child := range children {
				paths = append(paths, filepath.Join(subDir, child.Name()))
			}
		}
	}

	return paths, nil
}

type PruneReport struct {
	DeletedBlobs      int   `json:"deleted_blobs"`
	ReclaimedBytes    int64 `json:"reclaimed_bytes"`
	DeletedReplayLogs int   `json:"deleted_replay_logs,omitempty"`
	PurgedTrash       int   `json:"purged_trash,omitempty"`
}

// Checkpoints store structured facts in a JSON string. Compaction can
// embed several checkpoint messages in one physical transcript record.
func collectCheckpointImageRefs(line []byte, msg llm.Message, add func(string) error) error {
	messages := []llm.Message{msg}
	if msg.Role == compactMarkerRole {
		var compact struct {
			Messages []llm.Message `json:"messages"`
		}
		if err := json.Unmarshal(line, &compact); err != nil {
			return err
		}
		messages = compact.Messages
	}
	for _, message := range messages {
		if message.Kind != "checkpoint" {
			continue
		}
		state, err := checkpoint.Decode([]byte(message.Content))
		if err != nil {
			return fmt.Errorf("cannot scan checkpoint image references: %w", err)
		}
		for _, artifact := range state.Artifacts {
			if artifact.Kind == "image" && artifact.SHA256 != "" {
				if err := add(artifact.SHA256); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

// PruneArtifacts explicitly reclaims old image blobs only after a complete
// reference scan. Archives, cleared history and recovery records all retain
// their references. Unknown/corrupt/incomplete history disables reclamation.
// Session deletion handles the owned output family; delivered output receipts
// separately govern the seven-day capture retention policy.
func PruneArtifacts(ctx context.Context, now time.Time) (PruneReport, error) {
	var report PruneReport
	unlock, err := lockManagement()
	if err != nil {
		return report, err
	}
	defer unlock()
	if err := ctx.Err(); err != nil {
		return report, err
	}
	if _, err := recoverOperations(); err != nil {
		return report, err
	}
	if dir, err := metadataDirectory(".operations", false); err == nil {
		f, err := os.Open(dir)
		if err != nil {
			return report, err
		}
		entries, err := f.ReadDir(maxSessionArtifacts + 1)
		f.Close()
		if err != nil && err != io.EOF {
			return report, err
		}
		if len(entries) > maxSessionArtifacts {
			return report, fmt.Errorf("too many pending artifact operations")
		}
		for _, entry := range entries {
			if filepath.Ext(entry.Name()) == ".json" {
				return report, fmt.Errorf("artifact operation pending; retry pruning after its writer closes")
			}
		}
	} else if !os.IsNotExist(err) {
		return report, err
	}
	purgedTrash, trashBytes, err := purgeExpiredTrashLocked(now)
	if err != nil {
		return report, err
	}
	report.PurgedTrash = purgedTrash
	report.ReclaimedBytes += trashBytes
	base, err := os.OpenRoot(filepath.Dir(Dir()))
	if err != nil {
		return report, err
	}
	defer base.Close()
	for _, name := range []string{"blobs", filepath.Join("blobs", "sha256")} {
		st, err := base.Lstat(name)
		if os.IsNotExist(err) {
			return report, nil
		}
		if err != nil {
			return report, err
		}
		if !st.IsDir() {
			return report, fmt.Errorf("image blob directory must not be an alias")
		}
	}
	root, err := base.OpenRoot(filepath.Join("blobs", "sha256"))
	if err != nil {
		return report, err
	}
	defer root.Close()
	dir, err := root.Open(".")
	if err != nil {
		return report, err
	}
	defer dir.Close()
	// Enumerate expired candidate blobs BEFORE scanning transcripts: when there
	// are no expired candidates, no transcript scan is needed.
	candidates := map[string]os.FileInfo{}
	count := 0
	for {
		batch, err := dir.ReadDir(256)
		count += len(batch)
		if count > maxArtifactScan {
			return report, fmt.Errorf("too many image blobs")
		}
		for _, entry := range batch {
			if !validImageDigest(entry.Name()) {
				continue
			}
			st, err := entry.Info()
			if err != nil {
				return report, err
			}
			if st.Mode().IsRegular() && !st.ModTime().After(now.Add(-artifactRetention)) {
				candidates[entry.Name()] = st
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return report, err
		}
	}
	if len(candidates) == 0 {
		return report, nil
	}
	paths, err := retentionPaths()
	if err != nil {
		return report, err
	}
	refs := map[string]bool{}
	add := func(digest string) error {
		refs[digest] = true
		if len(refs) > maxArtifactScan {
			return fmt.Errorf("too many image references")
		}
		return nil
	}
	var scanned int64
	for _, path := range paths {
		if err := ctx.Err(); err != nil {
			return report, err
		}
		// Recovery fragments may contain a reference that never reached a complete
		// record. Refuse an uncertain scan rather than guessing what it contained.
		if filepath.Ext(path) != ".jsonl" && filepath.Ext(path) != ".bak" {
			continue
		}
		if err := checkTranscriptPath(path); err != nil {
			return report, err
		}
		f, err := os.OpenFile(path, os.O_RDONLY|metadataReadFlags, 0)
		if err != nil {
			return report, err
		}
		st, err := f.Stat()
		if err != nil {
			f.Close()
			return report, err
		}
		if !st.Mode().IsRegular() || st.Size() > maxRetentionScanBytes-scanned {
			f.Close()
			return report, fmt.Errorf("artifact reference scan exceeds size/type limit")
		}
		remaining := int64(maxRetentionScanBytes) - scanned
		var visitErr error
		end, _, torn, scanErr := scanRecords(io.LimitReader(f, remaining+1), func(line []byte, msg llm.Message) {
			if visitErr != nil {
				return
			}
			if err := ctx.Err(); err != nil {
				visitErr = err
				return
			}
			if err := scanJSONHexDigests(line, add); err != nil {
				visitErr = err
				return
			}
			visitErr = collectCheckpointImageRefs(line, msg, add)
		})
		f.Close()
		scanned += end
		if scanErr != nil {
			return report, scanErr
		}
		if visitErr != nil {
			return report, visitErr
		}
		if torn || scanned > maxRetentionScanBytes {
			return report, fmt.Errorf("artifact reference scan incomplete")
		}
	}
	for name, before := range candidates {
		if refs[name] {
			continue
		}
		if err := ctx.Err(); err != nil {
			return report, err
		}
		st, err := root.Lstat(name)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return report, err
		}
		if !st.Mode().IsRegular() || !os.SameFile(st, before) || st.ModTime() != before.ModTime() {
			continue
		}
		if err := root.Remove(name); err != nil {
			return report, err
		}
		report.DeletedBlobs++
		report.ReclaimedBytes += st.Size()
	}
	if report.DeletedBlobs > 0 {
		if err := syncRecoveryDirectory(imageBlobDir()); err != nil {
			return report, err
		}
	}

	return report, nil
}

// scanJSONHexDigests extracts 64-char lowercase hex SHA-256 JSON string tokens
// directly from raw JSON bytes without allocating boxed json.Token values,
// falling back to json.Decoder if a string contains escape sequences.
func scanJSONHexDigests(line []byte, add func(string) error) error {
	for i := 0; i < len(line); {
		q := bytes.IndexByte(line[i:], '"')
		if q < 0 {
			break
		}
		start := i + q + 1
		end := start
		escaped := false
		for end < len(line) {
			c := line[end]
			if c == '\\' {
				escaped = true
				end += 2
				continue
			}
			if c == '"' {
				break
			}
			end++
		}
		if end >= len(line) {
			return fmt.Errorf("unterminated JSON string")
		}
		if !escaped {
			if end-start == 64 && validImageDigestBytes(line[start:end]) {
				if err := add(string(line[start:end])); err != nil {
					return err
				}
			}
		} else {
			var s string
			if err := json.Unmarshal(line[start-1:end+1], &s); err == nil && validImageDigest(s) {
				if err := add(s); err != nil {
					return err
				}
			}
		}
		i = end + 1
	}
	return nil
}

func validImageDigestBytes(b []byte) bool {
	if len(b) != 64 {
		return false
	}
	for _, c := range b {
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}
