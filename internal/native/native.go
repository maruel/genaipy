// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Native server process: free loopback port, readiness polling, log forwarding, shutdown

// Package native runs a native HTTP server executable on a loopback port.
package native

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/maruel/genai/base"
	"github.com/maruel/genaipy/internal/worker"
)

// Process owns a started server process.
type Process struct {
	url    string
	cancel context.CancelFunc
	done   chan struct{}
	err    error // Written before done closes.
}

// URL is the server's base URL.
func (p *Process) URL() string { return p.url }

// Close stops the server and reports an unexpected exit.
func (p *Process) Close() error {
	p.cancel()
	<-p.done
	return p.err
}

// Done is closed when the server exits, as [genai.Server] specifies.
func (p *Process) Done() <-chan struct{} { return p.done }

// Err is the exit result once [Process.Done] is closed, as [genai.Server]
// specifies.
func (p *Process) Err() error {
	select {
	case <-p.done:
		return p.err
	default:
		return nil
	}
}

// FreePort returns a loopback TCP port that was free when probed. Another
// process can take it before the server binds it, which fails the server's
// startup with a bind error.
func FreePort(ctx context.Context) (string, error) {
	l, err := (&net.ListenConfig{}).Listen(ctx, "tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	port := strconv.Itoa(l.Addr().(*net.TCPAddr).Port) //nolint:forcetypeassert // TCP listeners use TCP addresses.
	return port, l.Close()
}

// Start runs exe with args and env, a server that listens on
// http://127.0.0.1:port, and waits until GET readyPath answers 200 OK. The
// server must answer another status, or refuse connections, until it is ready.
// Its stdout and stderr are logged at info level.
//
// ctx bounds startup and owns the process lifetime. Stopping sends SIGINT,
// or kills the process on Windows, which has no console signal for a child
// without a console; a process that outlives the signal by 10 seconds is
// killed. Exiting from SIGINT, or with status 0, is a requested stop.
func Start(ctx context.Context, logger *slog.Logger, port, readyPath string, env []string, exe string, args ...string) (*Process, error) {
	if logger == nil {
		return nil, errors.New("logger is required")
	}
	u := "http://127.0.0.1:" + port
	client := &http.Client{Transport: &http.Transport{Proxy: nil}}
	procCtx, cancel := context.WithCancel(ctx)
	cmd := exec.CommandContext(procCtx, exe, args...) // #nosec G204 -- Callers run a verified release executable; arguments use no shell.
	worker.HideConsole(cmd)
	cmd.Env = env
	logs := &logWriter{ctx: procCtx, logger: logger}
	cmd.Stdout = logs
	cmd.Stderr = logs
	cmd.Cancel = func() error {
		if runtime.GOOS == "windows" {
			return cmd.Process.Kill()
		}
		return cmd.Process.Signal(os.Interrupt)
	}
	cmd.WaitDelay = 10 * time.Second
	if err := cmd.Start(); err != nil {
		cancel()
		return nil, fmt.Errorf("start: %w", err)
	}
	p := &Process{url: u, cancel: cancel, done: make(chan struct{})}
	go func() {
		p.err = base.ServerExit(cmd.Wait(), cmd.ProcessState, procCtx.Err() != nil, os.Interrupt)
		client.CloseIdleConnections()
		close(p.done)
	}()
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-p.done:
			cancel()
			return nil, errors.Join(errors.New("server exited during startup"), p.err)
		case <-ctx.Done():
			return nil, errors.Join(ctx.Err(), p.Close())
		case <-ticker.C:
			if ready(procCtx, client, u+readyPath) {
				return p, nil
			}
		}
	}
}

// ready reports whether GET u answers 200 OK.
func ready(ctx context.Context, client *http.Client, u string) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, http.NoBody)
	if err != nil {
		return false
	}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	_ = resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// logWriter logs the process output at Info level.
type logWriter struct {
	ctx    context.Context //nolint:containedctx // The process context owns the output.
	logger *slog.Logger
}

// Write implements [io.Writer]. It consumes p even when the logger drops it:
// slog's log.Logger writer reports 0 bytes written for a disabled level,
// which makes os/exec close the pipe and kills the process with SIGPIPE on
// its next write.
func (w *logWriter) Write(p []byte) (int, error) {
	w.logger.InfoContext(w.ctx, strings.TrimRight(string(p), "\n"))
	return len(p), nil
}
