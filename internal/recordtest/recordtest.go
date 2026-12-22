// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// test helpers: RECORD modes, HTTP/WebSocket recording and replay, request matching, failed-test rerun

// Package recordtest replays recorded test exchanges with real local servers.
//
// It records the HTTP and WebSocket exchanges of tests with the real servers
// and replays them offline.
//
// The RECORD environment variable selects the mode:
//   - unset: replay testdata/<test name>.yaml (HTTP) and .ndjson (WebSocket);
//     a missing recording fails the test. Tests start no server.
//   - "failure_only": replay existing recordings and record missing ones. A
//     failed test's recordings are deleted and its test is rerun with
//     RECORD=all.
//   - "all": record every recording again.
//
// Tests call [Recording] to decide whether to download and start a real
// server; otherwise they point the client at [ReplayURL].
package recordtest

// TODO: This is a trimmed copy of github.com/maruel/genai's
// internal/myrecorder/myrecorder.go (Records, orphaned recording detection),
// internal/internaltest/internaltest.go ([Records.Record], RECORD semantics and
// the rerun of failed tests) and internal/internaltest/realtime.go
// (RealtimeRecorder, MaskRealtimeAudio), taken at genai commit 426b9f182
// (v0.12.0-3). matchRequest copies httprecord's matcher of that commit, which
// ignores the random multipart boundary that the released v0.12.0 compares.
// Follow-up: export a RECORD-aware recording package from genai, make genaipy
// import it, and delete this package.

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"mime"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/coder/websocket"
	"github.com/maruel/genai/httprecord"
	"github.com/maruel/genai/websocketrecord"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/cassette"
	"gopkg.in/dnaeon/go-vcr.v4/pkg/recorder"
)

// ReplayURL is the server base URL during replay. The recordings ignore the
// port, and nothing listens on it.
const ReplayURL = "http://127.0.0.1:0"

const (
	recordAll         = "all"
	recordFailureOnly = "failure_only"
)

// Recording reports whether RECORD asks to record, so the test must start a
// real server.
func Recording() bool {
	return os.Getenv("RECORD") != ""
}

// Records tracks the recordings under testdata of one test binary.
type Records struct {
	mu          sync.Mutex
	preexisting map[string]struct{}
	used        map[string]struct{}
	rerecord    map[string]struct{}
}

// New scans testdata for recordings. When t ends, it reports recordings no
// test used and, with RECORD=failure_only, reruns the failed tests to record
// them again.
func New(t *testing.T) *Records {
	if v := os.Getenv("RECORD"); v != "" && v != recordAll && v != recordFailureOnly {
		t.Fatalf("invalid RECORD value %q; expected %q or %q", v, recordAll, recordFailureOnly)
	}
	r := &Records{preexisting: map[string]struct{}{}, used: map[string]struct{}{}, rerecord: map[string]struct{}{}}
	err := filepath.WalkDir("testdata", func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() && (strings.HasSuffix(p, ".yaml") || strings.HasSuffix(p, ".ndjson")) {
			r.preexisting[filepath.ToSlash(p)] = struct{}{}
		}
		return err
	})
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := r.close(); err != nil {
			t.Error(err)
		}
	})
	return r
}

// Record records or replays the HTTP requests t sends through the returned
// transport in testdata/<t.Name()>.yaml. h reaches the real server while
// recording.
//
// It ignores the host port and the multipart boundary.
func (r *Records) Record(t *testing.T, h http.RoundTripper) http.RoundTripper {
	path := r.use(t, ".yaml")
	mode := recorder.ModeReplayOnly
	switch os.Getenv("RECORD") {
	case recordAll:
		mode = recorder.ModeRecordOnly
	case recordFailureOnly:
		mode = recorder.ModeReplayWithNewEpisodes
	}
	rec, err := httprecord.New(strings.TrimSuffix(path, ".yaml"), h, recorder.WithMode(mode), recorder.WithMatcher(matchRequest))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := rec.Stop(); err != nil {
			t.Error(err)
		}
	})
	return rec
}

// RecordWebSocket records or replays the WebSocket sessions t opens through
// the returned HTTP base URL in testdata/<t.Name()>.ndjson. target is the real
// server's base URL while recording. Binary frames, the audio, are recorded as
// a two-byte marker; replay still checks their order and count.
//
// Close every session before t's cleanup stops the proxy.
func (r *Records) RecordWebSocket(t *testing.T, target string) string {
	path := r.use(t, ".ndjson")
	if os.Getenv("RECORD") == recordAll {
		if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
			t.Fatal(err)
		}
	}
	rec, err := websocketrecord.New(strings.TrimSuffix(path, ".ndjson"))
	if err != nil {
		t.Fatal(err)
	}
	rec.Normalize = maskAudio
	if err := rec.Start(target); err != nil {
		t.Fatal(errors.Join(err, rec.Discard()))
	}
	t.Cleanup(func() {
		// A failed live session must not leave a recording to replay.
		var err error
		if t.Failed() && !rec.IsReplay() {
			err = rec.Discard()
		} else {
			err = rec.Close()
		}
		if err != nil {
			t.Error(err)
		}
	})
	return rec.URL()
}

// use claims the recording of t with extension ext, fails a replay without
// it, and arranges its deletion and rerun when t fails with
// RECORD=failure_only.
func (r *Records) use(t *testing.T, ext string) string {
	path := filepath.ToSlash(filepath.Join("testdata", t.Name()+ext))
	r.mu.Lock()
	_, dup := r.used[path]
	r.used[path] = struct{}{}
	r.mu.Unlock()
	if dup {
		t.Fatalf("recording %s is used twice", path)
	}
	if !Recording() {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("missing recording %s; record it with RECORD=failure_only: %v", path, err)
		}
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if os.Getenv("RECORD") != recordFailureOnly || !t.Failed() {
			return
		}
		if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
			t.Error(err)
		}
		r.mu.Lock()
		r.rerecord[t.Name()] = struct{}{}
		r.mu.Unlock()
	})
	return path
}

// close reports orphaned recordings and reruns the tests to record again.
// A -test.run or -test.skip filter disables both.
func (r *Records) close() error {
	filtered := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == "test.run" || f.Name == "test.skip" {
			filtered = true
		}
	})
	if filtered {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.rerecord) != 0 {
		return rerun(slices.Sorted(maps.Keys(r.rerecord)))
	}
	var orphans []string
	for p := range r.preexisting {
		if _, ok := r.used[p]; !ok {
			orphans = append(orphans, p)
		}
	}
	if len(orphans) != 0 {
		slices.Sort(orphans)
		return fmt.Errorf("found orphaned recordings:\n- %s", strings.Join(orphans, "\n- "))
	}
	return nil
}

// rerun runs the test binary again for tests with RECORD=all, which records
// their deleted recordings.
func rerun(tests []string) error {
	escaped := make([]string, len(tests))
	for i, t := range tests {
		escaped[i] = "^" + regexp.QuoteMeta(t) + "$"
	}
	cmd := exec.Command(os.Args[0], "-test.run", strings.Join(escaped, "|"), "-test.count=1") //nolint:noctx // Rerun the test binary to completion during cleanup.
	for _, e := range os.Environ() {
		if !strings.HasPrefix(e, "RECORD=") {
			cmd.Env = append(cmd.Env, e)
		}
	}
	cmd.Env = append(cmd.Env, "RECORD="+recordAll)
	fmt.Fprintf(os.Stderr, "Re-recording %d failed test(s)...\n", len(tests))
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("re-recording failed: %w\n%s", err, out)
	}
	return nil
}

// audioMarker replaces each binary frame in WebSocket recordings.
var audioMarker = []byte{0, 0}

func maskAudio(typ websocket.MessageType, data []byte) []byte {
	if typ == websocket.MessageBinary {
		return audioMarker
	}
	return data
}

// defaultMatcher ignores the headers httprecord removes from recordings.
var defaultMatcher = cassette.NewDefaultMatcher(cassette.WithIgnoreHeaders("Authorization", http.CanonicalHeaderKey("ChatGPT-Account-ID"), "X-Api-Key", "X-Goog-Api-Key", "X-Key", "X-Request-Id"))

// matchRequest matches the request body, ignoring the host port and the
// multipart boundary, then the rest of the request with the default matcher.
func matchRequest(r *http.Request, i cassette.Request) bool { //nolint:gocritic // hugeParam: signature imposed by cassette matcher.
	if r.Body != nil {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			return false
		}
		_ = r.Body.Close()
		r.Body = io.NopCloser(bytes.NewReader(b))
		matchMultipartBoundary(r, &i)
		// Trim trailing whitespace added by YAML literal block scalars.
		if strings.TrimSpace(string(b)) != strings.TrimSpace(i.Body) {
			return false
		}
		i.Body = string(b)
	} else if i.Body != "" {
		return false
	}
	r = r.Clone(r.Context())
	r.URL.Host = strings.Split(r.URL.Host, ":")[0]
	r.Host = strings.Split(r.Host, ":")[0]
	return defaultMatcher(r, i)
}

// matchMultipartBoundary rewrites the recorded multipart boundary to the live
// request's, so a request using multipart.Writer's random boundary matches its
// recording.
func matchMultipartBoundary(r *http.Request, i *cassette.Request) {
	live := multipartBoundary(r.Header.Get("Content-Type"))
	rec := multipartBoundary(i.Headers.Get("Content-Type"))
	if live == "" || rec == "" || live == rec {
		return
	}
	n := strings.Count(i.Body, "--"+rec)
	i.Body = strings.ReplaceAll(i.Body, "--"+rec, "--"+live)
	if i.ContentLength > 0 {
		i.ContentLength += int64(n * (len(live) - len(rec)))
	}
	h := i.Headers.Clone()
	h.Set("Content-Type", strings.Replace(h.Get("Content-Type"), rec, live, 1))
	i.Headers = h
}

func multipartBoundary(contentType string) string {
	t, params, err := mime.ParseMediaType(contentType)
	if err != nil || !strings.HasPrefix(t, "multipart/") {
		return ""
	}
	return params["boundary"]
}
