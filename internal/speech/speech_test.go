// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for server URL rules, the language rule and batch transcription requests.

package speech

import (
	"context"
	"errors"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
)

func TestNewServer(t *testing.T) {
	t.Parallel()
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		s, err := NewServer(http.DefaultClient, "https://example.com/prefix/")
		if err != nil || s.URL != "https://example.com/prefix" {
			t.Fatalf("NewServer = %+v, %v", s, err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, remote := range []string{"", "ftp://x", "http://u@x", "http://x?q", "http://x#f", ":"} {
			if _, err := NewServer(http.DefaultClient, remote); err == nil {
				t.Errorf("%q accepted", remote)
			}
		}
		if _, err := NewServer(nil, "http://x"); err == nil {
			t.Error("nil client accepted")
		}
	})
}

func TestLanguage(t *testing.T) {
	t.Parallel()
	bases := []string{"en", "fil", "pt", "zh"}
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		// x/text parses "und" as English with low confidence and canonicalizes
		// Tagalog to fil.
		for in, want := range map[string]string{"": "", "und": "", "en": "en", "pt-BR": "pt", "zh-Hant": "zh", "tl": "fil", "fil-PH": "fil"} {
			if got, err := Language(in, bases); err != nil || got != want {
				t.Errorf("%q: %q, %v; want %q", in, got, err, want)
			}
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, in := range []string{"ru", "not a tag!"} {
			if _, err := Language(in, bases); !errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("%q: %v", in, err)
			}
		}
	})
}

func TestValidateDoc(t *testing.T) {
	t.Parallel()
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		if err := ValidateDoc(&genai.Doc{Filename: "a.wav", Src: strings.NewReader("RIFF")}); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		if err := ValidateDoc(&genai.Doc{URL: "https://example.com/a.wav"}); !errors.As(err, new(*base.ErrNotSupported)) {
			t.Errorf("URL: %v", err)
		}
		for _, d := range []genai.Doc{{}, {Src: strings.NewReader("RIFF")}, {Filename: "a/b.wav", Src: strings.NewReader("RIFF")}} {
			if err := ValidateDoc(&d); err == nil || errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("%+v: %v", d, err)
			}
		}
	})
}

func TestServer(t *testing.T) {
	t.Parallel()
	t.Run("Transcribe", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			t.Run("request", func(t *testing.T) {
				t.Parallel()
				var fields map[string]string
				s := server(t, func(w http.ResponseWriter, r *http.Request) {
					if r.Method != http.MethodPost || r.URL.Path != "/prefix/v1/audio/transcriptions" {
						t.Errorf("request = %s %s", r.Method, r.URL.Path)
					}
					if r.ContentLength <= 0 || len(r.TransferEncoding) != 0 {
						t.Errorf("Content-Length = %d, Transfer-Encoding = %q", r.ContentLength, r.TransferEncoding)
					}
					f, h, err := r.FormFile("file")
					if err != nil {
						t.Error(err)
						return
					}
					data, _ := io.ReadAll(f)
					fields = map[string]string{"file": string(data), "filename": h.Filename, "language": r.FormValue("language"), "response_format": r.FormValue("response_format")}
					_, _ = io.WriteString(w, `{"text":"  turn left  "}`)
				})
				// The upload starts at the file's current offset.
				file := strings.NewReader("xRIFF")
				_, _ = file.Seek(1, io.SeekStart)
				text, err := s.Transcribe(t.Context(), file, "audio.wav", "fr")
				if err != nil || text != "  turn left  " {
					t.Fatalf("Transcribe = %q, %v", text, err)
				}
				want := map[string]string{"file": "RIFF", "filename": "audio.wav", "language": "fr", "response_format": "json"}
				if !maps.Equal(fields, want) {
					t.Errorf("fields = %v, want %v", fields, want)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name   string
				status int
				body   string
				want   string
			}{
				{"malformed", 200, "not JSON", "decode"},
				{"HTTP error", 500, "failed", "HTTP 500 Internal Server Error: failed"},
				{"missing text", 200, `{}`, "no text"},
				{"in-band error", 200, `{"error":{"message":"model failed"}}`, "model failed"},
				{"OpenAI error", 400, `{"error":{"message":"unknown language 'xx'","type":"invalid_request_error"}}`, "HTTP 400 Bad Request: unknown language 'xx'"},
				{"oversized", 200, `{"text":"` + strings.Repeat("x", 1<<20) + `"}`, "exceeds"},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					s := server(t, func(w http.ResponseWriter, _ *http.Request) {
						w.WriteHeader(tc.status)
						_, _ = io.WriteString(w, tc.body)
					})
					if _, err := s.Transcribe(t.Context(), strings.NewReader("x"), "audio.wav", ""); err == nil || !strings.Contains(err.Error(), tc.want) {
						t.Fatalf("error = %v, want %s", err, tc.want)
					}
				})
			}
			t.Run("oversized file", func(t *testing.T) {
				t.Parallel()
				s := server(t, func(http.ResponseWriter, *http.Request) { t.Error("request for oversized file") })
				if _, err := s.Transcribe(t.Context(), &sizedFile{size: MaxFileBytes + 1}, "audio.wav", ""); err == nil || !strings.Contains(err.Error(), "exceeds") {
					t.Fatalf("error = %v", err)
				}
			})
			t.Run("read failure", func(t *testing.T) {
				t.Parallel()
				s := server(t, func(_ http.ResponseWriter, r *http.Request) { _, _ = io.Copy(io.Discard, r.Body) })
				if _, err := s.Transcribe(t.Context(), &sizedFile{size: 10}, "audio.wav", ""); !errors.Is(err, io.ErrUnexpectedEOF) {
					t.Fatalf("error = %v", err)
				}
			})
			t.Run("cancelled", func(t *testing.T) {
				t.Parallel()
				// The server notices the disconnect once it has read the body.
				s := server(t, func(_ http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					<-r.Context().Done()
				})
				ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
				t.Cleanup(cancel)
				if _, err := s.Transcribe(ctx, strings.NewReader("x"), "audio.wav", ""); !errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("error = %v", err)
				}
			})
		})
	})
}

// server returns a Server under /prefix that handler answers.
func server(t *testing.T, handler http.HandlerFunc) *Server {
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	s, err := NewServer(srv.Client(), srv.URL+"/prefix/")
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// sizedFile is a file of size bytes whose reads fail.
type sizedFile struct {
	size, off int64
}

func (f *sizedFile) Read([]byte) (int, error) { return 0, io.ErrUnexpectedEOF }

func (f *sizedFile) Seek(offset int64, whence int) (int64, error) {
	switch whence {
	case io.SeekCurrent:
		offset += f.off
	case io.SeekEnd:
		offset += f.size
	}
	f.off = offset
	return offset, nil
}
