// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// CrispASR server launcher: pinned CPU release, GGUF model download, SHA-256, crispasr --server

// Package crispasrsrv runs CrispASR as a local server for the crispasr client.
//
// [Download] fetches the pinned CPU release build, verified against the SHA-256
// GitHub publishes for the asset, and [DownloadModel] the pinned GGUF of a
// [crispasr.Model], verified against its Hugging Face LFS SHA-256. [New] starts
// "crispasr --server" on a loopback port. No Python is involved.
//
// See https://github.com/CrispStrobe/CrispASR/blob/main/docs/server.md.
package crispasrsrv

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genaipy/internal/native"
	"github.com/maruel/genaipy/internal/release"
	"github.com/maruel/genaipy/providers/crispasr"
)

// Version is the pinned CrispStrobe/CrispASR release.
const Version = "0.8.57"

var _ genai.Server = (*Server)(nil)

// Server owns a CrispASR server process.
type Server struct {
	p *native.Process
}

// New starts exe, from [Download], serving the GGUF at model, from
// [DownloadModel], on a free loopback port, and waits until the model is
// loaded.
//
// ctx bounds startup and owns the process lifetime. logger, required, records
// the server's output. The caller must call [Server.Close] on success.
func New(ctx context.Context, logger *slog.Logger, exe, model string) (*Server, error) {
	port, err := native.FreePort(ctx)
	if err != nil {
		return nil, err
	}
	// CrispASR 0.8.57 installs no SIGINT handler, so the signal terminates it
	// at once. GET /health answers 503 while the model loads.
	p, err := native.Start(ctx, logger, port, "/health", serverEnv(), exe, "--server", "-m", model, "--host", "127.0.0.1", "--port", port)
	if err != nil {
		return nil, fmt.Errorf("crispasrsrv: %w", err)
	}
	return &Server{p: p}, nil
}

// URL is the server's base URL for [crispasr.New].
func (s *Server) URL() string { return s.p.URL() }

// Close stops the server and reports an unexpected exit.
func (s *Server) Close() error { return s.p.Close() }

// Done implements [genai.Server].
func (s *Server) Done() <-chan struct{} { return s.p.Done() }

// Err implements [genai.Server].
func (s *Server) Err() error { return s.p.Err() }

// Download installs the CPU release build for this platform into cacheDir
// unless it is already there, and returns its executable. Concurrent callers
// for one cacheDir, in this process or others, wait for a single install.
// logger, required, records the download.
func Download(ctx context.Context, logger *slog.Logger, cacheDir string) (string, error) {
	if !filepath.IsAbs(cacheDir) {
		return "", errors.New("crispasrsrv: cache directory must be an absolute path")
	}
	a, ok := assets[runtime.GOOS+"/"+runtime.GOARCH]
	if !ok {
		return "", fmt.Errorf("CrispASR %s has no CPU build for %s/%s", Version, runtime.GOOS, runtime.GOARCH)
	}
	stem := strings.TrimSuffix(strings.TrimSuffix(a.name, ".tar.gz"), ".zip")
	exe := "crispasr"
	if runtime.GOOS == "windows" {
		exe += ".exe"
	}
	u := "https://github.com/CrispStrobe/CrispASR/releases/download/v" + Version + "/" + a.name
	exe, err := release.Install(ctx, logger, http.DefaultClient, u, a.digest, stem, filepath.Join(cacheDir, Version, stem), exe)
	if err != nil {
		return "", fmt.Errorf("CrispASR %s: %w", Version, err)
	}
	return exe, nil
}

// DownloadModel downloads the pinned GGUF of model into cacheDir unless it is
// already there, and returns its path. Concurrent callers for one cacheDir, in
// this process or others, wait for a single download. logger, required,
// records the download.
func DownloadModel(ctx context.Context, logger *slog.Logger, cacheDir string, model crispasr.Model) (string, error) {
	if !filepath.IsAbs(cacheDir) {
		return "", errors.New("crispasrsrv: cache directory must be an absolute path")
	}
	g, ok := models[model]
	if !ok {
		return "", fmt.Errorf("crispasrsrv: unsupported model %q", model)
	}
	name := string(model) + ".gguf"
	p := filepath.Join(cacheDir, "models", g.revision, name)
	u := "https://huggingface.co/" + g.repo + "/resolve/" + g.revision + "/" + name
	if err := release.File(ctx, logger, http.DefaultClient, u, g.digest, p); err != nil {
		return "", fmt.Errorf("CrispASR model %s: %w", model, err)
	}
	return p, nil
}

// assets are the SHA-256 of the CPU release archive for each GOOS/GOARCH,
// from the GitHub release API's asset digests. Each archive holds one
// directory named after the archive, with the executable and its shared
// libraries.
var assets = map[string]asset{
	"darwin/amd64":  {"crispasr-macos-x86_64.tar.gz", "28702f6b1f13306506a534049d7ee792fabd0ee6bef3f0e90860af4d9dd28759"},
	"darwin/arm64":  {"crispasr-macos-arm64.tar.gz", "b66466005a270ed7b1a2cb43c98e8815d6de74fbe0e9f4b735dc7a102494e02a"},
	"linux/amd64":   {"crispasr-linux-x86_64.tar.gz", "fbe7f34ce647eb0c76e020bc2295c37d17ae8f166a3a9f009c16877aaec838d4"},
	"linux/arm64":   {"crispasr-linux-arm64.tar.gz", "d4fd9a8e3dc8e3e7901ae8c456fe04681b4c2185f70285692902b7e22c31cb22"},
	"windows/amd64": {"crispasr-windows-x86_64-cpu.zip", "08beddf6eb2fed9e4c099211945e0ddb591c16b8825edee46b664a2b2d04807e"},
}

// asset is a release archive and its SHA-256.
type asset struct {
	name   string
	digest string
}

// models pins each of [crispasr.Models] to a Hugging Face revision and the LFS
// SHA-256 of its GGUF there.
var models = map[crispasr.Model]gguf{
	crispasr.Nano:        {"cstr/cohere-transcribe-2.0-nano-GGUF", "3288e3c84a0c6deb017035da4ff25406c2874f4e", "190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037"},
	crispasr.Transcribe2: {"cstr/cohere-transcribe-2.0-GGUF", "22225efed010d41d55c7b6e188111088fab07be4", "f13ebce25f139a2cff7055b185a54238bc63f47f849ca41cedc5592a9761bb41"},
}

// gguf is a model file at a pinned Hugging Face repository revision.
type gguf struct {
	repo     string
	revision string
	digest   string
}

// serverEnv drops CRISPASR_API_KEYS, which would make the server reject the
// client's unauthenticated loopback requests.
func serverEnv() []string {
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "CRISPASR_API_KEYS=") {
			env = append(env, kv)
		}
	}
	return env
}
