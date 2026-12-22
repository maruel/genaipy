// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// KittenTTS client: POST /synthesize, default voice, PCM chunk iterator

// Package kittentts synthesizes speech through a KittenTTS worker, such as
// one kittenttssrv runs.
package kittentts

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"mime"
	"net/http"
	"strings"

	"github.com/maruel/genaipy/internal/speech"
)

// DefaultVoice is the voice New selects when none is given.
const DefaultVoice = "Jasper"

// Client sends synthesis requests to a KittenTTS worker. It is safe for
// concurrent use.
type Client struct {
	srv *speech.Server
}

// New configures a KittenTTS worker at remote, its base URL. client is
// required.
func New(client *http.Client, remote string) (*Client, error) {
	srv, err := speech.NewServer(client, remote)
	if err != nil {
		return nil, fmt.Errorf("KittenTTS: %w", err)
	}
	return &Client{srv: srv}, nil
}

// Synthesize streams text spoken by voice as aligned [SampleRate] PCM chunks
// with independent owned storage.
//
// voice.Name must be one of the loaded model's voices; empty means
// DefaultVoice. The worker applies its English text normalization only when
// voice.Language is empty or "en", because the upstream normalizer mangles
// numbers, dates and abbreviations in other languages. Stopping iteration
// closes the response. Empty text yields no audio.
func (c *Client) Synthesize(ctx context.Context, voice Voice, text string) iter.Seq2[[]byte, error] {
	return func(yield func([]byte, error) bool) {
		if text == "" {
			return
		}
		data, err := json.Marshal(request{Text: text, Voice: cmp.Or(voice.Name, DefaultVoice), Language: voice.Language}, jsontext.AllowInvalidUTF8(true))
		if err != nil {
			yield(nil, fmt.Errorf("encode KittenTTS request: %w", err))
			return
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.srv.URL+"/synthesize", bytes.NewReader(data))
		if err != nil {
			yield(nil, fmt.Errorf("create KittenTTS request: %w", err))
			return
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := c.srv.Client.Do(req)
		if err != nil {
			yield(nil, fmt.Errorf("post KittenTTS request: %w", err))
			return
		}
		defer func() { _ = resp.Body.Close() }()
		if resp.StatusCode != http.StatusOK {
			body, err := io.ReadAll(io.LimitReader(resp.Body, 4096))
			yield(nil, errors.Join(fmt.Errorf("KittenTTS HTTP status %s: %s", resp.Status, strings.TrimSpace(string(body))), err))
			return
		}
		contentType, _, err := mime.ParseMediaType(resp.Header.Get("Content-Type"))
		if err != nil || contentType != "audio/pcm" && contentType != "application/octet-stream" {
			yield(nil, fmt.Errorf("KittenTTS returned %q instead of PCM", resp.Header.Get("Content-Type")))
			return
		}
		for pcm, err := range pcmChunks(resp.Body) {
			if !yield(pcm, err) {
				return
			}
		}
	}
}

type request struct {
	Text     string `json:"text"`
	Voice    string `json:"voice"`
	Language string `json:"language,omitzero"`
}
