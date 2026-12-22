// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// NeMo-Speech.cpp server launcher: pinned release per backend, SHA-256, nemo-speech serve, model cache

// Package nemospeechsrv runs NVIDIA NeMo-Speech.cpp as a managed local ASR
// server for [github.com/maruel/genaipy/providers/nemospeech].
//
// NeMo-Speech.cpp is NVIDIA's native runtime for NeMo speech models, including
// Parakeet and Nemotron ASR. llama.cpp cannot serve these models: its Parakeet
// support is only the audio encoder of Nemotron Omni, without the TDT or CTC
// decoder. [Download] fetches a pinned release build, verified against the
// SHA-256 published beside it, and [New] starts "nemo-speech serve", which
// downloads the model into NeMo-Speech.cpp's own model cache
// ($NEMO_SPEECH_MODEL_DIR, else $XDG_CACHE_HOME/nemo-speech/models, else
// ~/.cache/nemo-speech/models) on first use. No Python is involved.
//
// See https://github.com/NVIDIA/NeMo-Speech.cpp/blob/main/docs/server.md.
package nemospeechsrv

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genaipy/internal/native"
	"github.com/maruel/genaipy/internal/release"
	"github.com/maruel/genaipy/providers/nemospeech"
)

// Version is the pinned NVIDIA/NeMo-Speech.cpp release.
const Version = "0.3.0"

// Backend selects a NeMo-Speech.cpp release build.
//
// Each platform publishes a subset: Linux x86-64 and Windows x86-64 have CPU,
// CUDA and Vulkan; Linux arm64 has CPU, CUDA12, CUDA13 and Vulkan; macOS arm64
// has CPU and Metal; macOS x86-64 has CPU; Windows arm64 has CUDA. [Download] fails
// for a build the release does not publish.
type Backend string

// Release builds.
const (
	CPU    Backend = "cpu"
	CUDA   Backend = "cuda"
	CUDA12 Backend = "cuda12"
	CUDA13 Backend = "cuda13"
	Metal  Backend = "metal"
	Vulkan Backend = "vulkan"
)

var _ genai.Server = (*Server)(nil)

// Server owns a NeMo-Speech.cpp server process.
type Server struct {
	p *native.Process
}

// New starts exe, from [Download], serving model on a free loopback port, and
// waits until the model is loaded.
//
// Startup may download the model; ctx bounds it and owns the process
// lifetime. logger, required, records the server's output. The caller must
// call [Server.Close] on success.
func New(ctx context.Context, logger *slog.Logger, exe string, model nemospeech.Model) (*Server, error) {
	port, err := native.FreePort(ctx)
	if err != nil {
		return nil, err
	}
	// "nemo-speech serve" stops HTTP admission, releases the models and returns
	// 0 on SIGINT. GET /ready answers 503 until an engine is ready.
	p, err := native.Start(ctx, logger, port, "/ready", serverEnv(), exe, "serve", "--asr-model", string(model), "--host", "127.0.0.1", "--port", port, "--no-ui")
	if err != nil {
		return nil, fmt.Errorf("nemospeechsrv: %w", err)
	}
	return &Server{p: p}, nil
}

// URL is the server's base URL for [nemospeech.New].
func (s *Server) URL() string { return s.p.URL() }

// Close stops the server and reports an unexpected exit.
func (s *Server) Close() error { return s.p.Close() }

// Done implements [genai.Server].
func (s *Server) Done() <-chan struct{} { return s.p.Done() }

// Err implements [genai.Server].
func (s *Server) Err() error { return s.p.Err() }

// Download installs the release build for backend into cacheDir unless it is
// already there, and returns its executable. Concurrent callers for one
// cacheDir, in this process or others, wait for a single install. Empty backend
// selects Metal on macOS arm64, CUDA on Windows arm64, and CPU elsewhere.
// logger, required, records the download.
func Download(ctx context.Context, logger *slog.Logger, cacheDir string, backend Backend) (string, error) {
	if !filepath.IsAbs(cacheDir) {
		return "", errors.New("nemospeechsrv: cache directory must be an absolute path")
	}
	u, err := releaseURL(backend)
	if err != nil {
		return "", err
	}
	stem := strings.TrimSuffix(strings.TrimSuffix(path.Base(u), ".tar.gz"), ".zip")
	exe := "bin/nemo-speech"
	if runtime.GOOS == "windows" {
		exe += ".exe"
	}
	exe, err = release.Install(ctx, logger, http.DefaultClient, u, "", stem, filepath.Join(cacheDir, stem), exe)
	if err != nil {
		return "", fmt.Errorf("NeMo-Speech.cpp %s: %w", Version, err)
	}
	return exe, nil
}

// releaseURL returns the archive URL of backend for this platform. An empty
// backend selects Metal on macOS arm64, CUDA on Windows arm64 (its only
// build), and CPU elsewhere.
func releaseURL(backend Backend) (string, error) {
	osName := map[string]string{"darwin": "macos", "linux": "linux", "windows": "windows"}[runtime.GOOS]
	arch := map[string]string{"amd64": "x86_64", "arm64": "aarch64"}[runtime.GOARCH]
	if osName == "" || arch == "" {
		return "", fmt.Errorf("NeMo-Speech.cpp has no build for %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	switch backend {
	case CPU, CUDA, CUDA12, CUDA13, Metal, Vulkan:
	case "":
		switch {
		case runtime.GOOS == "darwin" && runtime.GOARCH == "arm64":
			backend = Metal
		case runtime.GOOS == "windows" && runtime.GOARCH == "arm64":
			backend = CUDA
		default:
			backend = CPU
		}
	default:
		return "", fmt.Errorf("unknown NeMo-Speech.cpp backend %q", backend)
	}
	ext := ".tar.gz"
	if runtime.GOOS == "windows" {
		ext = ".zip"
	}
	return "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v" + Version + "/nemo-speech-" + Version + "-" + osName + "-" + arch + "-" + string(backend) + ext, nil
}

// serverEnv drops NEMO_SPEECH_HTTP_* settings, which would override the
// listener this package owns; an inherited API key would reject its requests.
func serverEnv() []string {
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "NEMO_SPEECH_HTTP_") {
			env = append(env, kv)
		}
	}
	return env
}
