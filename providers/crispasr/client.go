// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// CrispASR client: Cohere Transcribe 2 models, batch transcription, OpenAI-compatible request/response

// Package crispasr transcribes speech with Cohere Transcribe 2 via CrispASR.
//
// The client uploads one audio file at a time to a CrispASR server, such as
// one [github.com/maruel/genaipy/providers/crispasr/crispasrsrv] runs.
// CrispASR is a ggml runtime for speech models; its server exposes the
// OpenAI-compatible POST /v1/audio/transcriptions endpoint. Transcribe 2
// cannot stream, so the client has no realtime session.
//
// See https://github.com/CrispStrobe/CrispASR/blob/main/docs/server.md and
// https://huggingface.co/CohereLabs/cohere-transcribe-2.0.
package crispasr

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genaipy/internal/speech"
)

// Model names a Cohere Transcribe 2 GGUF build in the cstr Hugging Face
// repositories, without the .gguf extension.
type Model string

const (
	// Nano is Cohere Transcribe 2 Nano (0.45B) at Q8_0, 504 MB, from
	// cstr/cohere-transcribe-2.0-nano-GGUF.
	Nano Model = "cohere-transcribe-2-nano-q8_0"
	// Transcribe2 is Cohere Transcribe 2 (2.15B) at Q5_K, 1.5 GB, from
	// cstr/cohere-transcribe-2.0-GGUF. Its model card measures the reference
	// word error rate at this quantization.
	Transcribe2 Model = "cohere-transcribe-2-q5_k"
)

// Models are the pinned builds, sorted.
//
// Immutable.
var Models = []Model{Nano, Transcribe2}

// Languages are the sorted ISO 639-1 languages of the Cohere Transcribe 2
// model cards. [Client.Transcribe] rejects another language.
//
// Immutable.
var Languages = []string{"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}

// Client transcribes audio files through a CrispASR server.
//
// Immutable.
type Client struct {
	srv *speech.Server
}

// New configures a CrispASR server at remote, its base URL including any path
// prefix. The server transcribes with the Cohere Transcribe 2 build it
// loaded, one of [Models].
//
// client is required and can supply an API key through its transport.
func New(client *http.Client, remote string) (*Client, error) {
	srv, err := speech.NewServer(client, remote)
	if err != nil {
		return nil, fmt.Errorf("CrispASR: %w", err)
	}
	return &Client{srv: srv}, nil
}

// Transcribe returns the trimmed transcript of audio, one complete file of at
// most 128 MiB in audio.Src, uploaded from its current offset under the
// document's filename. A URL is [base.ErrNotSupported]: the server does not fetch URLs.
//
// CrispASR identifies the format from the content and resamples it.
// Measured on CrispASR 0.8.57 (linux/arm64 CPU): WAV at 16 and 48 kHz, MP3,
// FLAC, Ogg Vorbis and Ogg Opus decode natively; M4A (AAC) decodes only when
// ffmpeg is on the server's PATH.
//
// lang is the spoken language as a BCP 47 tag. Empty detects it; a language
// outside [Languages] is [base.ErrNotSupported], reported before any upload.
// Cancelling ctx disconnects, which CrispASR documents stops the
// transcription.
func (c *Client) Transcribe(ctx context.Context, audio genai.Doc, lang string) (string, error) {
	if err := speech.ValidateDoc(&audio); err != nil {
		return "", fmt.Errorf("CrispASR: %w", err)
	}
	code, err := speech.Language(lang, Languages)
	if err != nil {
		return "", fmt.Errorf("CrispASR: %w", err)
	}
	if code == "" {
		code = "auto"
	}
	// CrispASR identifies the format from the content, so any name works.
	in := TranscriptionRequest{File: audio.Src, Filename: audio.GetFilename(), Language: code}
	var out TranscriptionResponse
	if err := c.TranscribeRaw(ctx, &in, &out); err != nil {
		return "", err
	}
	return strings.TrimSpace(out.Text), nil
}

// TranscribeRaw uploads in through POST /v1/audio/transcriptions and stores
// the untrimmed transcript in out. It streams in.File from its current offset.
func (c *Client) TranscribeRaw(ctx context.Context, in *TranscriptionRequest, out *TranscriptionResponse) error {
	if in == nil || out == nil {
		return errors.New("CrispASR transcription request and response are required")
	}
	if err := in.Validate(); err != nil {
		return fmt.Errorf("CrispASR: %w", err)
	}
	text, err := c.srv.Transcribe(ctx, in.File, in.Filename, in.Language)
	if err != nil {
		return fmt.Errorf("CrispASR: %w", err)
	}
	out.Text = text
	return nil
}

// TranscriptionRequest is a CrispASR transcription upload.
type TranscriptionRequest struct {
	// File is the audio file, at most 128 MiB from its current offset.
	File io.ReadSeeker
	// Filename names the upload.
	Filename string
	// Language is an ISO 639-1 code, or "auto" to detect the language; empty
	// uses the server's default.
	Language string
}

// Validate checks the required fields.
func (r *TranscriptionRequest) Validate() error {
	switch {
	case r.File == nil:
		return errors.New("transcription file is required")
	case r.Filename == "":
		return errors.New("transcription filename is required")
	}
	return nil
}

// TranscriptionResponse is the transcript of the server's json response
// format.
type TranscriptionResponse struct {
	Text string
}
