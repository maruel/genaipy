// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Script tests through a fake uv with stubbed model libraries, and a recorded llm.py reply.

package genaipy

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/maruel/genai"
	"github.com/maruel/genai/providers/openaicompatible"
	"github.com/maruel/genaipy/internal/recordtest"
)

// stubs replace the model libraries the scripts import.
var stubs = map[string]string{
	"diffusers.py": `class _Image:
    def save(self, out, format):
        out.write(b"png")

class _Result:
    images = [_Image()]

class _Scheduler:
    config = {}

class DiffusionPipeline:
    scheduler = _Scheduler()

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        return cls()

    def load_lora_weights(self, name):
        pass

    def to(self, device, dtype):
        return self

    def __call__(self, **kwargs):
        return _Result()

class LCMScheduler:
    @staticmethod
    def from_config(config):
        return _Scheduler()
`,
	"huggingface_hub.py": "",
	"torch.py": `class cuda:
    @staticmethod
    def is_available():
        return False

class backends:
    class mps:
        @staticmethod
        def is_available():
            return False

float16 = "float16"
float32 = "float32"

class Generator:
    def manual_seed(self, seed):
        return self
`,
	"transformers.py": `class _Pipeline:
    def __call__(self, messages, **kwargs):
        return [{"generated_text": "Hello"}]

def pipeline(task, model, dtype, device_map):
    assert model == "test/model", model
    return _Pipeline()
`,
}

// TestMain also acts as a fake uv that runs the script with python3 as a
// grandchild, as uv does, and the stubbed model libraries.
func TestMain(m *testing.M) {
	if os.Getenv("GENAIPY_FAKE_UV") == "" {
		os.Exit(m.Run())
	}
	args := os.Args[1:]
	i := slices.Index(args, "python")
	if i < 5 || !slices.Equal(args[:5], []string{"run", "--isolated", "--no-project", "--python", pythonVersion}) {
		os.Exit(2)
	}
	cmd := exec.CommandContext(context.Background(), "python3", args[i+1:]...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	if err := cmd.Run(); err != nil {
		os.Exit(1)
	}
	os.Exit(0)
}

func fakeUV(t *testing.T, script Script, args []string) func(context.Context) *exec.Cmd {
	dir := t.TempDir()
	for name, src := range stubs {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(src), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	src, pkgs, err := script.runtime()
	if err != nil {
		t.Fatal(err)
	}
	return func(ctx context.Context) *exec.Cmd {
		cmd := command(ctx, os.Args[0], src, pkgs, args)
		cmd.Env = append(cmd.Env, "GENAIPY_FAKE_UV=1", "PYTHONPATH="+dir)
		return cmd
	}
}

func TestServer(t *testing.T) {
	t.Parallel()
	t.Run("LLM", func(t *testing.T) {
		t.Parallel()
		srv, err := start(t.Context(), slog.New(slog.DiscardHandler), LLM, fakeUV(t, LLM, []string{"--model", "test/model"}))
		if err != nil {
			t.Fatal(err)
		}
		c, err := openaicompatible.New(t.Context(), genai.ProviderOptionRemote(srv.URL()+"/v1/chat/completions"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := c.Close(); err != nil {
				t.Error(err)
			}
		})
		res, err := c.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("Say hello")})
		if err != nil {
			t.Fatal(err)
		}
		if res.String() != "Hello" {
			t.Errorf("got %q", res.String())
		}
		// The fake uv is killed; Close returns once the script exits on stdin EOF.
		if err := srv.Close(); err != nil {
			t.Fatal(err)
		}
	})
	t.Run("ImageGen", func(t *testing.T) {
		t.Parallel()
		srv, err := start(t.Context(), slog.New(slog.DiscardHandler), ImageGen, fakeUV(t, ImageGen, nil))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := srv.Close(); err != nil {
				t.Error(err)
			}
		})
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL()+"/api/generate", strings.NewReader(`{"message":"cat","steps":1,"seed":1}`))
		if err != nil {
			t.Fatal(err)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = resp.Body.Close() })
		var got struct {
			Image []byte `json:"image"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&got); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Image, []byte("png")) {
			t.Errorf("image = %q", got.Image)
		}
	})
	t.Run("exit", func(t *testing.T) {
		t.Parallel()
		// argparse rejects the argument before the readiness line.
		if _, err := start(t.Context(), slog.New(slog.DiscardHandler), LLM, fakeUV(t, LLM, []string{"--unknown"})); err == nil {
			t.Fatal("startup succeeded")
		}
	})
}

func TestNewServer(t *testing.T) {
	t.Parallel()
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, args := range [][]string{{"--host=0.0.0.0"}, {"--port", "80"}, {"--prompt=cat"}} {
			if _, err := NewServer(t.Context(), slog.New(slog.DiscardHandler), LLM, args); err == nil {
				t.Errorf("accepted %q", args)
			}
		}
		if _, err := NewServer(t.Context(), slog.New(slog.DiscardHandler), "other.py", nil); err == nil {
			t.Error("accepted other.py")
		}
	})
}

// TestLLM asks llm.py with SmolLM2 for a reply through genai's
// OpenAI-compatible client. It replays recordings unless RECORD installs the
// Python dependencies, downloads the model and starts the real server.
func TestLLM(t *testing.T) {
	t.Parallel()
	records := recordtest.New(t)
	remote := recordtest.ReplayURL
	if recordtest.Recording() {
		srv, err := NewServer(t.Context(), slog.New(slog.NewTextHandler(t.Output(), nil)), LLM, []string{"--model", "HuggingFaceTB/SmolLM2-135M-Instruct"})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := srv.Close(); err != nil {
				t.Error(err)
			}
		})
		remote = srv.URL()
	}
	wrap := genai.ProviderOptionTransportWrapper(func(h http.RoundTripper) http.RoundTripper { return records.Record(t, h) })
	client, err := openaicompatible.New(t.Context(), genai.ProviderOptionRemote(remote+"/v1/chat/completions"), wrap)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := client.Close(); err != nil {
			t.Error(err)
		}
	})
	res, err := client.GenSync(t.Context(), genai.Messages{genai.NewTextMessage("Say hello. Reply with only one word.")})
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(res.String()) == "" {
		t.Fatal("empty model response")
	}
}
