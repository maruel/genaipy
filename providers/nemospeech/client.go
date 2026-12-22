// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// NeMo-Speech.cpp client: Parakeet and Nemotron models, WAV transcription, provider capabilities

// Package nemospeech transcribes speech through an NVIDIA NeMo-Speech.cpp
// server, such as one nemospeechsrv runs.
//
// [Client.Transcribe] uploads a complete WAV file with every model.
// [Client.ConnectRealtime] streams PCM over the server's realtime WebSocket
// with the streaming models: every model but [ParakeetTDT].
//
// See https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/docs/api.md.
package nemospeech

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genai/scoreboard"
	"github.com/maruel/genaipy/internal/speech"
)

// Model names an ASR model in NeMo-Speech.cpp's model index
// (models/index.json in NVIDIA/NeMo-Speech.cpp v0.3.0).
//
// NeMo-Speech.cpp ignores a request language for models without language
// prompts and silently falls back to detection for an unknown locale, so the
// language support of each model is declared here from its model card.
type Model string

// Languages returns the sorted ISO 639 base languages that m transcribes,
// from its model card; [Client] rejects another language. It
// returns nil for a model [New] rejects.
//
// Immutable: callers share the result.
func (m Model) Languages() []string { return modelLanguages[m] }

const (
	// NemotronASR is nvidia/nemotron-3.5-asr-streaming-0.6b. A language selects
	// its closest language-ID prompt among the 32 transcription-ready and
	// broad-coverage locales; the 8 adaptation-ready locales need fine-tuning.
	// Without one, it detects the language.
	//
	// Measured on NeMo-Speech.cpp 0.3.0 (CPU, q8_0): detection identified
	// English, French and German clips; a matching locale left transcripts
	// unchanged, while a mismatched one returned empty or truncated text.
	// English speech forced to fr-FR returned "".
	NemotronASR Model = "nemotron-3.5"
	// NemotronASREnglish is nvidia/nemotron-speech-streaming-en-0.6b, English only.
	NemotronASREnglish Model = "nemotron-en"
	// ParakeetCTC is nvidia/parakeet-ctc-1.1b, English only.
	ParakeetCTC Model = "parakeet-ctc"
	// ParakeetTDT is nvidia/parakeet-tdt-0.6b-v3. It detects 25 European
	// languages and has no language input. It cannot stream: only
	// [Client.Transcribe] serves it. Measured on NeMo-Speech.cpp 0.3.0
	// (CPU, q8_0): English, French and German clips were transcribed in their
	// spoken language.
	ParakeetTDT Model = "parakeet-tdt"
)

// Models are the models [New] accepts, sorted.
//
// Immutable.
var Models = slices.Sorted(maps.Keys(modelLanguages))

// Client transcribes speech through a NeMo-Speech.cpp server. Other
// [genai.Provider] methods return [base.ErrNotSupported].
type Client struct {
	base.NotImplemented

	srv   *speech.Server
	model Model
	lang  languageMapper
}

// New configures a NeMo-Speech.cpp server that loaded model.
//
// client is required and can supply authentication through its transport.
// remote is the server's base URL, including any path prefix. The server
// serves its loaded model; model selects the language mapping and whether
// [Client.ConnectRealtime] is available.
func New(client *http.Client, remote string, model Model) (*Client, error) {
	srv, err := speech.NewServer(client, remote)
	if err != nil {
		return nil, fmt.Errorf("NeMo-Speech: %w", err)
	}
	r := &Client{srv: srv, model: model}
	switch langs := model.Languages(); {
	case langs == nil:
		return nil, fmt.Errorf("unsupported NeMo-Speech model %q", model)
	case model == NemotronASR:
		r.lang = localeLanguages(langs, nemotronLocales...)
	default:
		r.lang = detectedLanguages(langs...)
	}
	return r, nil
}

// Transcribe returns the trimmed transcript of audio, one complete file of at
// most 128 MiB in audio.Src, uploaded from its current offset under the
// document's filename. The engine rejects a format it cannot decode. A URL is
// [base.ErrNotSupported], reported before any upload.
//
// NeMo-Speech.cpp's docs state that the upload is RIFF/WAVE, mono or stereo
// PCM16 or float32 at 8 to 96 kHz. Measured on NeMo-Speech.cpp 0.3.0
// (linux/arm64 CPU): a 10 s 16 kHz English WAV transcribed correctly with
// each of [Models]; the filename does not matter, and with Parakeet TDT an
// MP3 of the same clip transcribed identically, contradicting the WAV-only
// docs.
//
// lang is the spoken language as a BCP 47 tag and goes through the model's
// language mapping. Empty lets the model choose; a language the model does
// not support is [base.ErrNotSupported], reported before any upload.
func (a *Client) Transcribe(ctx context.Context, audio genai.Doc, lang string) (string, error) {
	if err := speech.ValidateDoc(&audio); err != nil {
		return "", fmt.Errorf("NeMo-Speech: %w", err)
	}
	code, err := a.lang(lang)
	if err != nil {
		return "", err
	}
	in := TranscriptionRequest{File: audio.Src, Filename: audio.GetFilename(), Language: code}
	var out TranscriptionResponse
	if err := a.TranscribeRaw(ctx, &in, &out); err != nil {
		return "", err
	}
	return strings.TrimSpace(out.Text), nil
}

// TranscribeRaw uploads in through POST /v1/audio/transcriptions and stores
// the untrimmed transcript in out. It streams in.File from its current offset.
func (a *Client) TranscribeRaw(ctx context.Context, in *TranscriptionRequest, out *TranscriptionResponse) error {
	if in == nil || out == nil {
		return errors.New("NeMo-Speech transcription request and response are required")
	}
	if err := in.Validate(); err != nil {
		return fmt.Errorf("NeMo-Speech: %w", err)
	}
	text, err := a.srv.Transcribe(ctx, in.File, in.Filename, in.Language)
	if err != nil {
		return fmt.Errorf("NeMo-Speech: %w", err)
	}
	out.Text = text
	return nil
}

// ConnectRealtime implements [genai.Provider] for the streaming models; it
// returns [base.ErrNotSupported] for [ParakeetTDT]. It requires
// [genai.RealtimeOptionTranscription] and streams one utterance of 8 to
// 96 kHz PCM over the server's realtime WebSocket, yielding interim and
// segment transcripts as the server decodes; [genai.RealtimeOptionAudio]
// InputFormat defaults to 16 kHz. InputLanguage goes through the model's
// language mapping, and a language the model does not support is
// [base.ErrNotSupported]. With [NemotronASR], a commit first sends 640 ms of
// silence, without which the engine drops the end of speech.
func (a *Client) ConnectRealtime(ctx context.Context, opts ...genai.RealtimeOption) (genai.RealtimeSession, error) {
	if a.model == ParakeetTDT {
		return nil, fmt.Errorf("NeMo-Speech %s cannot stream, use Transcribe: %w", a.model, &base.ErrNotSupported{Options: []string{"realtime"}})
	}
	o, err := parseOptions(opts)
	if err != nil {
		return nil, fmt.Errorf("NeMo-Speech realtime: %w", err)
	}
	code, err := a.lang(o.language)
	if err != nil {
		return nil, err
	}
	padding := 0
	if a.model == NemotronASR {
		padding = 2 * (o.sampleRate * commitPaddingMS / 1000)
	}
	return dialSession(ctx, a.srv, o.sampleRate, code, padding)
}

// Name implements [genai.Provider].
func (a *Client) Name() string { return "nemospeech" }

// ModelID implements [genai.Provider]. It is the model index alias.
func (a *Client) ModelID() string { return string(a.model) }

// OutputModalities implements [genai.Provider].
func (a *Client) OutputModalities() genai.Modalities { return genai.Modalities{genai.ModalityText} }

// Capabilities implements [genai.Provider].
func (a *Client) Capabilities() genai.ProviderCapabilities {
	return genai.ProviderCapabilities{Realtime: a.model != ParakeetTDT}
}

// Scoreboard implements [genai.Provider]. No smoke qualification exists.
func (a *Client) Scoreboard() scoreboard.Score { return scoreboard.Score{} }

// HTTPClient implements [genai.Provider].
func (a *Client) HTTPClient() *http.Client { return a.srv.Client }

// Close implements [genai.Provider]. The client owns no resources.
func (a *Client) Close() error { return nil }

// TranscriptionRequest is a NeMo-Speech.cpp transcription upload.
type TranscriptionRequest struct {
	// File is the RIFF/WAVE audio file, at most 128 MiB from its current
	// offset.
	File io.ReadSeeker
	// Filename names the upload.
	Filename string
	// Language is the request's language code, such as a Nemotron locale;
	// empty uses the model default.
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

var _ genai.Provider = (*Client)(nil)
