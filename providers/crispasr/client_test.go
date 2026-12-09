// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for CrispASR client configuration, languages and uploads.

package crispasr

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
)

func TestNew(t *testing.T) {
	t.Parallel()
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		if _, err := New(http.DefaultClient, "ftp://x"); err == nil {
			t.Error("non-HTTP URL accepted")
		}
		if _, err := New(nil, "http://127.0.0.1:1"); err == nil {
			t.Error("nil client accepted")
		}
	})
}

func TestClient(t *testing.T) {
	t.Parallel()
	// The fake server echoes the language, the filename and the file.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f, h, err := r.FormFile("file")
		if err != nil {
			t.Error(err)
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		data, _ := io.ReadAll(f)
		_, _ = fmt.Fprintf(w, `{"text": " %s %s %s "}`, r.FormValue("language"), h.Filename, data)
	}))
	t.Cleanup(srv.Close)
	c, err := New(srv.Client(), srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	t.Run("Transcribe", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				lang, want string
			}{
				{"und", "auto a.mp3 mp3"},
				{"pt-BR", "pt a.mp3 mp3"},
				{"zh-Hant", "zh a.mp3 mp3"},
			} {
				if text, err := c.Transcribe(t.Context(), mp3(), tc.lang); err != nil || text != tc.want {
					t.Errorf("%q: got %q, %v; want %q", tc.lang, text, err, tc.want)
				}
			}
		})
		t.Run("Languages", func(t *testing.T) {
			t.Parallel()
			// Each entry is the canonical code the shared language rule returns.
			for _, l := range Languages {
				if text, err := c.Transcribe(t.Context(), mp3(), l); err != nil || text != l+" a.mp3 mp3" {
					t.Errorf("%s: got %q, %v", l, text, err)
				}
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			if _, err := c.Transcribe(t.Context(), mp3(), "ru"); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("unsupported language: %v", err)
			}
			if _, err := c.Transcribe(t.Context(), genai.Doc{URL: "https://example.com/a.mp3"}, ""); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("URL: %v", err)
			}
			if _, err := c.Transcribe(t.Context(), genai.Doc{}, ""); err == nil || errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("empty document: %v", err)
			}
		})
	})
	t.Run("TranscribeRaw", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			var out TranscriptionResponse
			if err := c.TranscribeRaw(t.Context(), &TranscriptionRequest{File: strings.NewReader("wav"), Filename: "a.wav"}, &out); err != nil || out.Text != "  a.wav wav " {
				t.Errorf("got %q, %v", out.Text, err)
			}
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			for _, in := range []*TranscriptionRequest{nil, {Filename: "a.wav"}, {File: strings.NewReader("wav")}} {
				if err := c.TranscribeRaw(t.Context(), in, &TranscriptionResponse{}); err == nil {
					t.Errorf("%+v accepted", in)
				}
			}
		})
	})
}

func mp3() genai.Doc {
	return genai.Doc{Filename: "a.mp3", Src: strings.NewReader("mp3")}
}
