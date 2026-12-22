// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Speech client shared code: server URL rules, language tags, POST /v1/audio/transcriptions upload

// Package speech holds what the speech clients share.
//
// It owns the server URL rules, the spoken-language rule and the batch POST
// /v1/audio/transcriptions request of OpenAI-compatible speech servers.
package speech

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"golang.org/x/text/language"
)

// MaxFileBytes bounds an uploaded audio file. The servers buffer the upload
// in memory; CrispASR documents a 512 MB cap. It holds 10 minutes of 96 kHz
// mono 16-bit WAV.
const MaxFileBytes = 128 << 20

// Server is a speech server or worker reached over HTTP.
//
// Immutable.
type Server struct {
	// Client sends the requests and can supply authentication through its
	// transport.
	Client *http.Client
	// URL is the base URL, including any path prefix, without a trailing
	// slash.
	URL string
}

// NewServer validates client and remote, the server's base URL.
func NewServer(client *http.Client, remote string) (*Server, error) {
	if client == nil {
		return nil, errors.New("HTTP client is required")
	}
	u, err := url.Parse(remote)
	if err != nil {
		return nil, fmt.Errorf("parse server URL: %w", err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return nil, errors.New("server must be an HTTP base URL without credentials, query or fragment")
	}
	return &Server{Client: client, URL: strings.TrimRight(remote, "/")}, nil
}

// Transcribe uploads file, from its current offset to its end and at most
// [MaxFileBytes], to POST /v1/audio/transcriptions as filename and returns
// the server's untrimmed transcript. The request streams file with a known
// length instead of buffering it. lang is the request's language field; empty
// omits it. Malformed responses and server failures return errors.
func (s *Server) Transcribe(ctx context.Context, file io.ReadSeeker, filename, lang string) (string, error) {
	start, err := file.Seek(0, io.SeekCurrent)
	if err != nil {
		return "", fmt.Errorf("seek audio: %w", err)
	}
	end, err := file.Seek(0, io.SeekEnd)
	if err != nil {
		return "", fmt.Errorf("seek audio: %w", err)
	}
	if _, err := file.Seek(start, io.SeekStart); err != nil {
		return "", fmt.Errorf("seek audio: %w", err)
	}
	size := end - start
	if size > MaxFileBytes {
		return "", fmt.Errorf("audio file of %d bytes exceeds %d bytes", size, MaxFileBytes)
	}
	// The multipart framing is small: buffer the parts around the file and
	// stream the file between them, with a known length.
	var buf bytes.Buffer
	form := multipart.NewWriter(&buf)
	if _, err := form.CreateFormFile("file", filename); err != nil {
		return "", err
	}
	head := bytes.Clone(buf.Bytes())
	buf.Reset()
	if lang != "" {
		if err := form.WriteField("language", lang); err != nil {
			return "", err
		}
	}
	if err := form.WriteField("response_format", "json"); err != nil {
		return "", err
	}
	if err := form.Close(); err != nil {
		return "", err
	}
	// The transport can read the body after Do returns, so fence the caller's
	// file off before returning.
	body := &fencedReader{r: io.MultiReader(bytes.NewReader(head), io.LimitReader(file, size), &buf)}
	defer body.fence()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.URL+"/v1/audio/transcriptions", body)
	if err != nil {
		return "", err
	}
	req.ContentLength = int64(len(head)) + size + int64(buf.Len())
	req.Header.Set("Content-Type", form.FormDataContentType())
	resp, err := s.Client.Do(req)
	if err != nil {
		return "", fmt.Errorf("transcribe audio: %w", err)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, (1<<20)+1))
	if err = errors.Join(err, resp.Body.Close()); err != nil {
		return "", fmt.Errorf("read transcription: %w", err)
	}
	if len(data) > 1<<20 {
		return "", errors.New("transcription response exceeds 1 MiB")
	}
	var r response
	// Invalid UTF-8 in a transcript decodes as U+FFFD instead of losing it.
	jsonErr := json.Unmarshal(data, &r, jsontext.AllowInvalidUTF8(true))
	switch {
	case jsonErr == nil && r.Error != nil:
		return "", fmt.Errorf("transcription server HTTP %s: %s", resp.Status, r.Error.Message)
	case resp.StatusCode != http.StatusOK:
		return "", fmt.Errorf("transcription server HTTP %s: %s", resp.Status, strings.TrimSpace(string(data[:min(len(data), 4096)])))
	case jsonErr != nil:
		return "", fmt.Errorf("decode transcription: %w", jsonErr)
	case r.Text == nil:
		return "", errors.New("transcription response has no text")
	}
	return *r.Text, nil
}

// ValidateDoc checks audio, which needs Src: the servers do not fetch URLs,
// so a URL is [base.ErrNotSupported].
func ValidateDoc(audio *genai.Doc) error {
	if err := audio.Validate(); err != nil {
		return fmt.Errorf("audio: %w", err)
	}
	if audio.URL != "" {
		return &base.ErrNotSupported{Options: []string{"audio URL"}}
	}
	if audio.Src == nil {
		return errors.New("audio: field Src is required")
	}
	return nil
}

// Language returns the canonical base language subtag of the BCP 47 tag, such
// as "pt" for "pt-BR" or "fil" for "tl", when bases lists it. bases holds
// canonical subtags as golang.org/x/text/language reports them. An empty or
// undetermined ("und") tag returns "", which requests detection. A malformed
// tag, one whose base language is not exact, or a base outside bases is
// [base.ErrNotSupported].
//
// genai's internal/transcribe.Language follows the same rule.
func Language(tag string, bases []string) (string, error) {
	if tag == "" {
		return "", nil
	}
	t, err := language.Parse(tag)
	if err != nil {
		return "", fmt.Errorf("transcription language %q: %w: %w", tag, err, &base.ErrNotSupported{Options: []string{"language"}})
	}
	// x/text parses "und" as English with low confidence.
	if t == language.Und {
		return "", nil
	}
	if b, c := t.Base(); c == language.Exact && slices.Contains(bases, b.String()) {
		return b.String(), nil
	}
	return "", fmt.Errorf("transcription language %q: %w", tag, &base.ErrNotSupported{Options: []string{"language"}})
}

// response is the OpenAI transcription response in its json format, or an
// OpenAI error.
type response struct {
	Text  *string        `json:"text"`
	Error *responseError `json:"error"`
}

type responseError struct {
	Message string `json:"message"`
}

// fencedReader reads r until fenced.
type fencedReader struct {
	mu     sync.Mutex
	r      io.Reader
	fenced bool
}

func (f *fencedReader) Read(p []byte) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.fenced {
		return 0, errors.New("transcription request ended")
	}
	return f.r.Read(p)
}

// fence stops reads, waiting for one in progress.
func (f *fencedReader) fence() {
	f.mu.Lock()
	f.fenced = true
	f.mu.Unlock()
}
