// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Lifecycle tests with a fake nemo-speech, and recorded real transcriptions.

package nemospeechsrv

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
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
	"github.com/maruel/genai/smoke"
	"github.com/maruel/genaipy/internal/recordtest"
	"github.com/maruel/genaipy/providers/nemospeech"
)

var logger = slog.New(slog.DiscardHandler)

// TestMain turns the test binary into a fake "nemo-speech serve" when
// NEMOSPEECH_FAKE is set. internal/native tests the process lifecycle.
func TestMain(m *testing.M) {
	if os.Getenv("NEMOSPEECH_FAKE") != "" {
		os.Exit(fakeServe(os.Args[1:]))
	}
	os.Exit(m.Run())
}

func fakeServe(args []string) int {
	if len(args) == 0 || args[0] != "serve" {
		fmt.Fprintf(os.Stderr, "unexpected arguments %q\n", args)
		return 2
	}
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	model := fs.String("asr-model", "", "")
	host := fs.String("host", "", "")
	port := fs.String("port", "", "")
	fs.Bool("no-ui", false, "")
	if err := fs.Parse(args[1:]); err != nil {
		return 2
	}
	if os.Getenv("NEMO_SPEECH_HTTP_API_KEY") != "" {
		fmt.Fprintln(os.Stderr, "inherited listener setting")
		return 4
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ready", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"capabilities":["asr"],"ready":true}`))
	})
	mux.HandleFunc("POST /v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
		form, err := r.MultipartReader()
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		lang := ""
		for part, err := form.NextPart(); err == nil; part, err = form.NextPart() {
			if part.FormName() == "language" {
				b, _ := io.ReadAll(io.LimitReader(part, 64))
				lang = string(b)
			}
		}
		if err := json.NewEncoder(w).Encode(map[string]string{"text": *model + " " + lang}); err != nil {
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
		if _, err := Download(t.Context(), logger, "relative", ""); err == nil {
			t.Error("relative cache accepted")
		}
		if _, err := Download(t.Context(), logger, t.TempDir(), "tpu"); err == nil {
			t.Error("unknown backend accepted")
		}
		if _, err := Download(t.Context(), nil, t.TempDir(), ""); err == nil {
			t.Error("nil logger accepted")
		}
	})
}

func TestServer(t *testing.T) {
	t.Setenv("NEMOSPEECH_FAKE", "serve")
	t.Setenv("NEMO_SPEECH_HTTP_API_KEY", "for another server")
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	s, err := New(t.Context(), logger, exe, nemospeech.ParakeetTDT)
	if err != nil {
		t.Fatal(err)
	}
	c, err := nemospeech.New(http.DefaultClient, s.URL(), nemospeech.ParakeetTDT)
	if err != nil {
		t.Fatal(err)
	}
	// The fake echoes the served model and the request language, which
	// Parakeet TDT never sends.
	if text, err := c.Transcribe(t.Context(), genai.Doc{Filename: "a.wav", Src: strings.NewReader("RIFF")}, "en"); err != nil || text != "parakeet-tdt" {
		t.Errorf("Transcribe = %q, %v", text, err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close = %v", err)
	}
	if _, err := c.Transcribe(t.Context(), genai.Doc{Filename: "a.wav", Src: strings.NewReader("RIFF")}, ""); err == nil {
		t.Error("transcribed after Close")
	}
}

func TestReleaseURL(t *testing.T) {
	t.Parallel()
	u, err := releaseURL("")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(u, "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v"+Version+"/") {
		t.Errorf("releaseURL = %q", u)
	}
}

// TestClient transcribes genai's spoken "orange" with each model, uploaded
// and, when the model streams, streamed. It replays recordings unless RECORD
// starts the real server.
func TestClient(t *testing.T) { //nolint:tparallel // Models run one at a time to bound memory.
	t.Parallel()
	records := recordtest.New(t)
	audio, err := scoreboard.TestdataFiles.ReadFile("testdata/audio.wav")
	if err != nil {
		t.Fatal(err)
	}
	for _, model := range nemospeech.Models { //nolint:paralleltest // Models run one at a time to bound memory.
		t.Run(string(model), func(t *testing.T) {
			remote := recordtest.ReplayURL
			if recordtest.Recording() {
				remote = startServer(t, model)
			}
			for _, tc := range []struct{ name, lang string }{{"detect", ""}, {"en", "en"}} {
				t.Run(tc.name, func(t *testing.T) {
					c, err := nemospeech.New(&http.Client{Transport: records.Record(t, http.DefaultTransport)}, remote, model)
					if err != nil {
						t.Fatal(err)
					}
					text, err := c.Transcribe(t.Context(), genai.Doc{Filename: "audio.wav", Src: bytes.NewReader(audio)}, tc.lang)
					if err != nil {
						t.Fatal(err)
					}
					if !strings.Contains(strings.ToLower(text), "orange") {
						t.Errorf("Transcribe: got %q, want orange", text)
					}
					if !c.Capabilities().Realtime {
						return
					}
					c, err = nemospeech.New(http.DefaultClient, records.RecordWebSocket(t, remote), model)
					if err != nil {
						t.Fatal(err)
					}
					if text := stream(t, c, audio, tc.lang); !strings.Contains(strings.ToLower(text), "orange") {
						t.Errorf("ConnectRealtime: got %q, want orange", text)
					}
				})
			}
		})
	}
}

// startServer runs the real NeMo-Speech.cpp server with model until t ends.
func startServer(t *testing.T, model nemospeech.Model) string {
	logger := slog.New(slog.NewTextHandler(t.Output(), nil))
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	exe, err := Download(t.Context(), logger, filepath.Join(cache, "genaipy", "nemospeech"), "")
	if err != nil {
		t.Fatal(err)
	}
	s, err := New(t.Context(), logger, exe, model)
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

// stream sends the samples of audio, a mono 16-bit WAV, in 100 ms frames, as
// a microphone delivers them, commits and returns the final transcript. The
// session closes before t's cleanup stops the server: NeMo-Speech.cpp ignores
// SIGINT while a session is open.
func stream(t *testing.T, c *nemospeech.Client, audio []byte, lang string) string {
	pcm, rate, err := smoke.DecodePCM16WAV(audio)
	if err != nil {
		t.Fatal(err)
	}
	rt, err := c.ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: rate}, InputLanguage: lang})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := rt.Close(); err != nil {
			t.Error(err)
		}
	})
	for chunk := range slices.Chunk(pcm, rate/5) {
		if err := rt.Send(t.Context(), genai.RealtimeInputContent{Audio: chunk}); err != nil {
			t.Fatal(err)
		}
	}
	if err := rt.Send(t.Context(), genai.RealtimeInputContent{Commit: true}); err != nil {
		t.Fatal(err)
	}
	for e, err := range rt.Receive(t.Context()) {
		if err != nil {
			t.Fatal(err)
		}
		if e.Kind == genai.RealtimeEventTranscriptInput && e.Content.Final {
			return e.Content.Text
		}
		if e.Kind == genai.RealtimeEventTurnDone {
			break
		}
	}
	return ""
}
