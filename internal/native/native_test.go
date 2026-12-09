// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for native server readiness, startup failures and process ownership.

package native

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestMain turns the test binary into a fake server on the port in its only
// argument when NATIVE_FAKE selects a behavior.
func TestMain(m *testing.M) {
	if mode := os.Getenv("NATIVE_FAKE"); mode != "" {
		os.Exit(fakeServe(mode, os.Args[1]))
	}
	os.Exit(m.Run())
}

func fakeServe(mode, port string) int {
	if mode == "fail" {
		fmt.Fprintln(os.Stderr, "error: cannot load model")
		return 3
	}
	// Output keeps flowing while the logger discards it; a closed pipe would
	// kill the process with SIGPIPE.
	fmt.Println("loading model")
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ready", func(w http.ResponseWriter, _ *http.Request) {
		fmt.Println("ready probe")
		fmt.Fprintln(os.Stderr, "ready probe")
		if mode == "never-ready" {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		if mode == "crash" {
			_ = http.NewResponseController(w).Flush()
			os.Exit(5)
		}
	})
	srv := &http.Server{Addr: "127.0.0.1:" + port, Handler: mux, ReadHeaderTimeout: time.Second}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	go func() {
		<-ctx.Done()
		_ = srv.Shutdown(context.WithoutCancel(ctx))
	}()
	if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

func TestStart(t *testing.T) {
	t.Parallel()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	logger := slog.New(slog.DiscardHandler)
	start := func(ctx context.Context, t *testing.T, mode string) (*Process, error) {
		port, err := FreePort(ctx)
		if err != nil {
			t.Fatal(err)
		}
		return Start(ctx, logger, port, "/ready", append(os.Environ(), "NATIVE_FAKE="+mode), exe, port)
	}
	t.Run("valid", func(t *testing.T) {
		t.Parallel()
		p, err := start(t.Context(), t, "serve")
		if err != nil {
			t.Fatal(err)
		}
		if err := get(t, p.URL()+"/ready"); err != nil {
			t.Fatal(err)
		}
		if err := p.Close(); err != nil {
			t.Fatalf("Close = %v", err)
		}
		<-p.Done()
		if err := p.Err(); err != nil {
			t.Errorf("Err after Close = %v", err)
		}
		if err := get(t, p.URL()+"/ready"); err == nil {
			t.Error("server answers after Close")
		}
	})
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		t.Run("exit after ready", func(t *testing.T) {
			t.Parallel()
			p, err := start(t.Context(), t, "crash")
			if err != nil {
				t.Fatal(err)
			}
			<-p.Done()
			if err := p.Err(); err == nil || !strings.Contains(err.Error(), "exit status 5") {
				t.Errorf("Err = %v", err)
			}
			if err := p.Close(); err == nil {
				t.Error("Close did not report the unexpected exit")
			}
		})
		t.Run("exit", func(t *testing.T) {
			t.Parallel()
			if _, err := start(t.Context(), t, "fail"); err == nil || !strings.Contains(err.Error(), "exited during startup") {
				t.Fatalf("error = %v", err)
			}
		})
		t.Run("cancelled before ready", func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
			t.Cleanup(cancel)
			if _, err := start(ctx, t, "never-ready"); !errors.Is(err, context.DeadlineExceeded) {
				t.Fatalf("error = %v", err)
			}
		})
		t.Run("missing executable", func(t *testing.T) {
			t.Parallel()
			if _, err := Start(t.Context(), logger, "1", "/ready", nil, filepath.Join(t.TempDir(), "server")); err == nil {
				t.Fatal("missing executable accepted")
			}
		})
		t.Run("nil logger", func(t *testing.T) {
			t.Parallel()
			if _, err := Start(t.Context(), nil, "1", "/ready", nil, exe); err == nil {
				t.Fatal("nil logger accepted")
			}
		})
	})
}

// get requests u and discards the response.
func get(t *testing.T, u string) error {
	req, err := http.NewRequestWithContext(t.Context(), http.MethodGet, u, http.NoBody)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	return resp.Body.Close()
}
