// Copyright 2024 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Python script servers: ImageGen and LLM scripts, uv dependencies, torch/transformers/diffusers bounds

// Package genaipy provides Python backends for genai.
package genaipy

import (
	"context"
	_ "embed"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"strings"

	"github.com/maruel/genai"
	"github.com/maruel/genaipy/internal/uv"
	"github.com/maruel/genaipy/internal/worker"
)

// Script is a Python runtime that [NewServer] runs.
type Script string

const (
	// ImageGen generates an image per POST /api/generate request.
	ImageGen Script = "image_gen.py"
	// LLM serves an OpenAI-compatible POST /v1/chat/completions.
	LLM Script = "llm.py"
)

// runtime returns the script's source and direct dependencies.
func (s Script) runtime() (string, []string, error) {
	switch s {
	case ImageGen:
		return imageGenPy, []string{accelerate, diffusers, huggingfaceHub, peft, torch, transformers}, nil
	case LLM:
		return llmPy, []string{accelerate, huggingfaceHub, protobuf, sentencepiece, torch, transformers}, nil
	default:
		return "", nil, fmt.Errorf("unknown script %q", s)
	}
}

// Direct dependencies of the scripts. The version bounds are owner-managed.
//
// PyPI's torch wheels bundle CUDA on Linux, and run on the CPU, or MPS on
// Apple silicon, on macOS and Windows. Select another accelerator's wheels through uv's index settings,
// as https://docs.astral.sh/uv/guides/integration/pytorch/ describes; the
// worker inherits the environment, such as UV_INDEX.
const (
	// accelerate places the model on devices: transformers requires it for
	// device_map, and diffusers uses it for low memory loading.
	accelerate     = "accelerate>=1.0"
	diffusers      = "diffusers>=0.32"
	huggingfaceHub = "huggingface-hub>=0.27"
	// peft backs diffusers' load_lora_weights.
	peft = "peft>=0.14"
	// protobuf and sentencepiece let transformers load a model whose
	// repository has a SentencePiece tokenizer.model but no tokenizer.json.
	protobuf      = "protobuf>=5.29"
	sentencepiece = "sentencepiece>=0.2"
	torch         = "torch>=2.6"
	// transformers also provides the text encoders of diffusers pipelines.
	transformers  = "transformers>=4.56"
	pythonVersion = "3.12"
)

var (
	//go:embed image_gen.py
	imageGenPy string
	//go:embed llm.py
	llmPy string
)

var _ genai.Server = (*Server)(nil)

// Server owns a Python backend process.
type Server struct {
	p   *worker.Process
	url string
}

// NewServer starts script on a free loopback port, installing the pinned uv,
// Python and the script's dependencies when needed. It may download models.
// ctx owns the server lifetime; logger, required, records installs and server
// output. args are passed to the script, e.g. llm.py's --model; the server owns
// --host and --port, and image_gen.py's one-shot --prompt is rejected. Call
// [Server.Close] when finished.
func NewServer(ctx context.Context, logger *slog.Logger, script Script, args []string) (*Server, error) {
	src, pkgs, err := script.runtime()
	if err != nil {
		return nil, err
	}
	for _, a := range args {
		for _, f := range []string{"--host", "--port", "--prompt"} {
			if a == f || strings.HasPrefix(a, f+"=") {
				return nil, fmt.Errorf("NewServer owns %s", f)
			}
		}
	}
	uvExe, err := uv.Install(ctx, logger)
	if err != nil {
		return nil, err
	}
	return start(ctx, logger, script, func(ctx context.Context) *exec.Cmd { return command(ctx, uvExe, src, pkgs, args) })
}

// URL is the server's base URL.
func (s *Server) URL() string { return s.url }

// Close stops the server and reports an unexpected exit. It is idempotent.
func (s *Server) Close() error { return s.p.Close() }

// Done implements [genai.Server].
func (s *Server) Done() <-chan struct{} { return s.p.Done() }

// Err implements [genai.Server].
func (s *Server) Err() error { return s.p.Err() }

func start(ctx context.Context, logger *slog.Logger, script Script, newCmd func(context.Context) *exec.Cmd) (*Server, error) {
	p, u, err := worker.Start(ctx, logger, string(script), newCmd, func([]byte) error { return nil })
	if err != nil {
		return nil, err
	}
	return &Server{p: p, url: u}, nil
}

func command(ctx context.Context, uvExe, src string, pkgs, args []string) *exec.Cmd {
	a := make([]string, 0, 9+2*len(pkgs)+len(args))
	a = append(a, "run", "--isolated", "--no-project", "--python", pythonVersion)
	for _, p := range pkgs {
		a = append(a, "--with", p)
	}
	a = append(a, "python", "-u", "-c", src)
	a = append(a, args...)
	cmd := exec.CommandContext(ctx, uvExe, a...)
	// Keep model download progress out of logs without hiding warnings or
	// errors. UTF-8 mode makes open() and stdio default to UTF-8 instead of the
	// Windows ANSI code page.
	cmd.Env = append(os.Environ(), "HF_HUB_DISABLE_PROGRESS_BARS=1", "PYTHONUTF8=1")
	return cmd
}
