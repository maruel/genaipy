// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Lifecycle tests with a fake crispasr, and recorded real transcriptions.

package crispasrsrv

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"maps"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genaipy/internal/recordtest"
	"github.com/maruel/genaipy/providers/crispasr"
)

var logger = slog.New(slog.DiscardHandler)

// TestMain turns the test binary into a fake "crispasr --server" when
// CRISPASR_FAKE is set. internal/native tests the process lifecycle.
func TestMain(m *testing.M) {
	if os.Getenv("CRISPASR_FAKE") != "" {
		os.Exit(fakeServe(os.Args[1:]))
	}
	os.Exit(m.Run())
}

func fakeServe(args []string) int {
	fs := flag.NewFlagSet("crispasr", flag.ContinueOnError)
	fs.Bool("server", false, "")
	model := fs.String("m", "", "")
	host := fs.String("host", "", "")
	port := fs.String("port", "", "")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if os.Getenv("CRISPASR_API_KEYS") != "" {
		fmt.Fprintln(os.Stderr, "inherited API keys")
		return 4
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"status": "ok", "backend": "cohere_v2"}`))
	})
	mux.HandleFunc("POST /v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewEncoder(w).Encode(map[string]string{"text": filepath.Base(*model) + " " + r.FormValue("language")}); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
		}
	})
	srv := &http.Server{Addr: *host + ":" + *port, Handler: mux, ReadHeaderTimeout: time.Second}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	go func() {
		<-ctx.Done()
		_ = srv.Shutdown(context.WithoutCancel(ctx))
	}()
	if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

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

func TestServer(t *testing.T) {
	t.Setenv("CRISPASR_FAKE", "serve")
	t.Setenv("CRISPASR_API_KEYS", "for another server")
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	s, err := New(t.Context(), logger, exe, filepath.Join(t.TempDir(), "m.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := crispasr.New(http.DefaultClient, s.URL())
	if err != nil {
		t.Fatal(err)
	}
	// The fake echoes the served model and the request language.
	if text, err := c.Transcribe(t.Context(), genai.Doc{Filename: "a.wav", Src: strings.NewReader("wav")}, ""); err != nil || text != "m.gguf auto" {
		t.Errorf("Transcribe = %q, %v", text, err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close = %v", err)
	}
	if _, err := c.Transcribe(t.Context(), genai.Doc{Filename: "a.wav", Src: strings.NewReader("wav")}, ""); err == nil {
		t.Error("transcribed after Close")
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
