// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Lifecycle tests with a fake crispasr, and recorded real transcriptions.

package crispasrsrv

import (
	"bytes"
	"log/slog"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genaipy/internal/recordtest"
	"github.com/maruel/genaipy/providers/crispasr"
)

var logger = slog.New(slog.DiscardHandler)

func TestDownload(t *testing.T) {
	t.Parallel()
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		if _, err := Download(t.Context(), logger, "relative"); err == nil {
			t.Error("relative cache accepted")
		}
		if _, err := Download(t.Context(), nil, t.TempDir()); err == nil {
			t.Error("nil logger accepted")
		}
	})
}

func TestDownloadModel(t *testing.T) {
	t.Parallel()
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		// Every listed model is pinned.
		if got := slices.Sorted(maps.Keys(models)); !slices.Equal(got, crispasr.Models) {
			t.Errorf("pinned models = %q, want %q", got, crispasr.Models)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		if _, err := DownloadModel(t.Context(), logger, "relative", crispasr.Nano); err == nil {
			t.Error("relative cache accepted")
		}
		if _, err := DownloadModel(t.Context(), logger, t.TempDir(), "cohere-transcribe-2-f16"); err == nil {
			t.Error("unpinned model accepted")
		}
		if _, err := DownloadModel(t.Context(), nil, t.TempDir(), crispasr.Nano); err == nil {
			t.Error("nil logger accepted")
		}
	})
}

func TestServerEnv(t *testing.T) {
	t.Setenv("CRISPASR_API_KEYS", "for another server")
	t.Setenv("GENAIPY_TEST_KEPT", "1")
	env := serverEnv()
	if slices.ContainsFunc(env, func(kv string) bool { return strings.HasPrefix(kv, "CRISPASR_API_KEYS=") }) {
		t.Errorf("serverEnv kept CRISPASR_API_KEYS: %q", env)
	}
	if !slices.Contains(env, "GENAIPY_TEST_KEPT=1") {
		t.Error("serverEnv dropped an unrelated variable")
	}
}

// TestClient transcribes genai's spoken "orange" with each model, replaying
// recordings unless RECORD starts the real server.
func TestClient(t *testing.T) { //nolint:tparallel // Models run one at a time to bound memory.
	t.Parallel()
	records := recordtest.New(t)
	audio, err := scoreboard.TestdataFiles.ReadFile("testdata/audio.mp3")
	if err != nil {
		t.Fatal(err)
	}
	for _, model := range crispasr.Models { //nolint:paralleltest // Models run one at a time to bound memory.
		t.Run(string(model), func(t *testing.T) {
			remote := recordtest.ReplayURL
			if recordtest.Recording() {
				remote = startServer(t, model)
			}
			c, err := crispasr.New(&http.Client{Transport: records.Record(t, http.DefaultTransport)}, remote)
			if err != nil {
				t.Fatal(err)
			}
			for _, lang := range []string{"", "en"} {
				text, err := c.Transcribe(t.Context(), genai.Doc{Filename: "audio.mp3", Src: bytes.NewReader(audio)}, lang)
				if err != nil {
					t.Fatal(err)
				}
				if !strings.Contains(strings.ToLower(text), "orange") {
					t.Errorf("language %q: got %q, want orange", lang, text)
				}
			}
		})
	}
}

// startServer runs the real CrispASR server with model until t ends.
func startServer(t *testing.T, model crispasr.Model) string {
	logger := slog.New(slog.NewTextHandler(t.Output(), nil))
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	cache = filepath.Join(cache, "genaipy", "crispasr")
	exe, err := Download(t.Context(), logger, cache)
	if err != nil {
		t.Fatal(err)
	}
	gguf, err := DownloadModel(t.Context(), logger, cache, model)
	if err != nil {
		t.Fatal(err)
	}
	s, err := New(t.Context(), logger, exe, gguf)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
	return s.URL()
}
