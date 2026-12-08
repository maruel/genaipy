// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// Tests for NeMo-Speech.cpp transcription requests, realtime sessions and language support.

package nemospeech

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"iter"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"golang.org/x/text/language"
)

func TestClient(t *testing.T) {
	t.Parallel()
	t.Run("language", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			model      Model
			lang, want string
		}{
			{ParakeetTDT, "fr", ""},
			{ParakeetCTC, "en-US", ""},
			{NemotronASR, "und", ""},
			{NemotronASR, "fr-CA", "fr-CA"},
			{NemotronASR, "en-AU", "en-GB"},
			{NemotronASR, "no", "nb-NO"},
		} {
			a, err := New(http.DefaultClient, "http://127.0.0.1:1", tc.model)
			if err != nil {
				t.Fatal(err)
			}
			if got, err := a.lang(language.MustParse(tc.lang)); err != nil || got != tc.want {
				t.Errorf("%s %s = %q, %v; want %q", tc.model, tc.lang, got, err, tc.want)
			}
		}
		for _, tc := range []struct {
			model Model
			lang  string
		}{
			{ParakeetTDT, "th"},
			{ParakeetCTC, "fr"},
			{NemotronASREnglish, "de"},
			// Adaptation-ready locales need fine-tuning.
			{NemotronASR, "el"},
			// Traditional Chinese matches zh-CN below language.High.
			{NemotronASR, "zh-TW"},
		} {
			a, err := New(http.DefaultClient, "http://127.0.0.1:1", tc.model)
			if err != nil {
				t.Fatal(err)
			}
			_, err = a.ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{InputLanguage: tc.lang})
			if !errors.As(err, new(*base.ErrNotSupported)) {
				t.Errorf("%s %s: error = %v", tc.model, tc.lang, err)
			}
		}
	})
	t.Run("Parakeet TDT", func(t *testing.T) {
		t.Parallel()
		t.Run("request", func(t *testing.T) {
			t.Parallel()
			var got map[string]string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/v1/audio/transcriptions" || r.Method != http.MethodPost {
					t.Errorf("request = %s %s", r.Method, r.URL.Path)
				}
				got = readForm(t, w, r)
				_, _ = io.WriteString(w, `{"text":"  turn left  "}`)
			}))
			t.Cleanup(srv.Close)
			text, err := transcribeTDT(t, srv, []byte{1, 0, 2, 0}, &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 22050}, InputLanguage: "fr"})
			if err != nil || text != "turn left" {
				t.Fatalf("transcribe = %q, %v", text, err)
			}
			if wav := got["file"]; len(wav) < 44 || wav[:4] != "RIFF" || binary.LittleEndian.Uint32([]byte(wav)[24:]) != 22050 {
				t.Errorf("WAV = %q", wav)
			}
			delete(got, "file")
			if !maps.Equal(got, map[string]string{"response_format": "json"}) {
				t.Errorf("fields = %v", got)
			}
		})
		t.Run("empty", func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { t.Error("request for empty audio") }))
			t.Cleanup(srv.Close)
			if text, err := transcribeTDT(t, srv, nil); err != nil || text != "" {
				t.Fatalf("empty = %q, %v", text, err)
			}
		})
		for _, tc := range []struct {
			name   string
			status int
			body   string
			want   string
		}{
			{"malformed", 200, "not JSON", "decode"},
			{"HTTP error", 500, "failed", "HTTP 500"},
			{"missing text", 200, `{}`, "no text"},
			{"in-band error", 200, `{"error":{"message":"model failed"}}`, "model failed"},
			{"oversized", 200, `{"text":"` + strings.Repeat("x", 1<<20) + `"}`, "exceeds"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					w.WriteHeader(tc.status)
					_, _ = io.WriteString(w, tc.body)
				}))
				t.Cleanup(srv.Close)
				if _, err := transcribeTDT(t, srv, []byte{0, 0}); err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("error = %v, want %s", err, tc.want)
				}
			})
		}
	})
	t.Run("ConnectRealtime", func(t *testing.T) {
		t.Parallel()
		t.Run("valid", func(t *testing.T) {
			t.Parallel()
			t.Run("segments", func(t *testing.T) {
				t.Parallel()
				f := &realtimeServer{
					script: [][]string{
						{delta("hello")},
						{delta(" world"), completed("Hello world.")},
						{delta("how")},
					},
					commit: []string{completed("How?"), committed},
				}
				s := connect(t, realtimeRecognizer(t, f.start(t), NemotronASR))
				if update := <-f.update; update["type"] != "session.update" || len(sessionOf(t, update)) != 1 {
					t.Errorf("update = %v", update)
				}
				want := genai.RealtimeSessionInfo{InputFormat: genai.AudioFormat{SampleRate: 16000}, InputModalities: []genai.Modality{genai.ModalityAudio}, TurnDetection: genai.RealtimeTurnManual, Capabilities: genai.RealtimeCapabilities{AudioCommit: true}}
				if info := s.Info(); !reflect.DeepEqual(info, want) {
					t.Errorf("info = %+v", info)
				}
				// Each event is read by a new Receive call, which resumes where the
				// previous one stopped, mid-frame included.
				next := func() (genai.RealtimeEvent, error) {
					n, stop := iter.Pull2(s.Receive(t.Context()))
					defer stop()
					e, err, _ := n()
					return e, err
				}
				// Each frame's events arrive before the next frame.
				for _, events := range [][]genai.RealtimeEvent{
					{interim("hello")},
					{interim("hello world"), transcript("Hello world.")},
					{interim(" how")},
				} {
					send(t, s, genai.RealtimeInputContent{Audio: make([]byte, 320)})
					if n := <-f.frames; n != 320 {
						t.Errorf("frame = %d bytes, want 320", n)
					}
					for _, w := range events {
						if e, err := next(); err != nil || !reflect.DeepEqual(e, w) {
							t.Fatalf("event = %+v, %v, want %+v", e, err, w)
						}
					}
				}
				send(t, s, genai.RealtimeInputContent{Commit: true})
				if err := s.Send(t.Context(), genai.RealtimeInputContent{Audio: make([]byte, 2)}); err == nil {
					t.Error("audio after commit accepted")
				}
				for _, w := range []genai.RealtimeEvent{
					transcript(" How?"),
					{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: "Hello world. How?", Final: true}},
					{Kind: genai.RealtimeEventTurnDone},
				} {
					if e, err := next(); err != nil || !reflect.DeepEqual(e, w) {
						t.Fatalf("event = %+v, %v, want %+v", e, err, w)
					}
				}
			})
			t.Run("language", func(t *testing.T) {
				t.Parallel()
				f := &realtimeServer{commit: []string{completed(""), committed}}
				s := connect(t, realtimeRecognizer(t, f.start(t), NemotronASR), &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 48000}, InputLanguage: "fr-CA"})
				session := sessionOf(t, <-f.update)
				if session["sample_rate"] != 48000.0 || session["language"] != "fr-CA" {
					t.Errorf("session = %v", session)
				}
				send(t, s, genai.RealtimeInputContent{Commit: true})
				if events := <-collect(t, s); !reflect.DeepEqual(events, []genai.RealtimeEvent{{Kind: genai.RealtimeEventTurnDone}}) {
					t.Errorf("events = %+v", events)
				}
			})
		})
		t.Run("error", func(t *testing.T) {
			t.Parallel()
			t.Run("streaming unsupported", func(t *testing.T) {
				t.Parallel()
				f := &realtimeServer{created: json.RawMessage(`{"type":"error","error":{"message":"complete audio only","code":"streaming_unsupported"}}`)}
				_, err := realtimeRecognizer(t, f.start(t), ParakeetCTC).ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{})
				if err == nil || !strings.Contains(err.Error(), "streaming_unsupported") {
					t.Fatalf("error = %v", err)
				}
			})
			t.Run("server error", func(t *testing.T) {
				t.Parallel()
				f := &realtimeServer{script: [][]string{{`{"type":"error","error":{"message":"too long","code":"invalid_argument"}}`}}}
				s := connect(t, realtimeRecognizer(t, f.start(t), NemotronASREnglish), &genai.RealtimeOptionAudio{InputLanguage: "en"})
				send(t, s, genai.RealtimeInputContent{Audio: make([]byte, 32)})
				for _, err := range s.Receive(t.Context()) {
					if err == nil || !strings.Contains(err.Error(), "too long") {
						t.Errorf("error = %v", err)
					}
					break
				}
			})
			t.Run("cancelled", func(t *testing.T) {
				t.Parallel()
				f := &realtimeServer{}
				s := connect(t, realtimeRecognizer(t, f.start(t), NemotronASR))
				ctx, cancel := context.WithCancel(t.Context())
				cancel()
				for _, err := range s.Receive(ctx) {
					if !errors.Is(err, context.Canceled) {
						t.Errorf("error = %v", err)
					}
					break
				}
			})
			t.Run("rejected", func(t *testing.T) {
				t.Parallel()
				for _, tc := range []struct {
					name  string
					model Model
					opts  []genai.RealtimeOption
				}{
					{"conversation", NemotronASR, nil},
					{"sample rate", NemotronASR, []genai.RealtimeOption{genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{InputFormat: genai.AudioFormat{SampleRate: 4000}}}},
					{"instructions", NemotronASR, []genai.RealtimeOption{genai.RealtimeOptionTranscription{}, genai.RealtimeOptionInstructions("x")}},
				} {
					if _, err := realtimeRecognizer(t, "http://127.0.0.1:1", tc.model).ConnectRealtime(t.Context(), tc.opts...); !errors.As(err, new(*base.ErrNotSupported)) {
						t.Errorf("%s: error = %v", tc.name, err)
					}
				}
				_, err := realtimeRecognizer(t, "http://127.0.0.1:1", ParakeetCTC).ConnectRealtime(t.Context(), genai.RealtimeOptionTranscription{}, &genai.RealtimeOptionAudio{InputLanguage: "fr"})
				if !errors.As(err, new(*base.ErrNotSupported)) {
					t.Errorf("unsupported language: error = %v", err)
				}
			})
			t.Run("input", func(t *testing.T) {
				t.Parallel()
				s := connect(t, realtimeRecognizer(t, (&realtimeServer{}).start(t), NemotronASR))
				for _, in := range []genai.RealtimeInput{genai.RealtimeCancel{}, genai.RealtimeInputContent{Text: "x"}, genai.RealtimeInputContent{Audio: make([]byte, 2), Generate: true}} {
					if err := s.Send(t.Context(), in); !errors.As(err, new(*base.ErrNotSupported)) {
						t.Errorf("%+v: error = %v", in, err)
					}
				}
			})
		})
	})
}

func TestModel(t *testing.T) {
	t.Parallel()
	t.Run("Languages", func(t *testing.T) {
		t.Parallel()
		if !slices.Contains(Models, ParakeetTDT) {
			t.Fatalf("Models %q lack %s", Models, ParakeetTDT)
		}
		for _, m := range Models {
			a, err := New(http.DefaultClient, "http://127.0.0.1:1", m)
			if err != nil {
				t.Fatal(err)
			}
			langs := m.Languages()
			if len(langs) == 0 || !slices.IsSorted(langs) {
				t.Errorf("%s languages %q, want a sorted nonempty list", m, langs)
			}
			// Each declared language is one the session accepts.
			for _, l := range langs {
				if _, err := a.lang(language.MustParse(l)); err != nil {
					t.Errorf("%s %s: %v", m, l, err)
				}
			}
		}
		if langs := Model("nemotron-x").Languages(); langs != nil {
			t.Errorf("unknown model languages %q, want nil", langs)
		}
	})
}

func TestNew(t *testing.T) {
	t.Parallel()
	t.Run("error", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name, remote string
			model        Model
			client       *http.Client
		}{
			{"nil client", "http://localhost", ParakeetTDT, nil},
			{"invalid URL", "ftp://localhost", ParakeetTDT, http.DefaultClient},
			{"query", "http://localhost?q=1", ParakeetTDT, http.DefaultClient},
			{"credentials", "http://user:pass@localhost", ParakeetTDT, http.DefaultClient},
			{"no model", "http://localhost", "", http.DefaultClient},
			{"unknown model", "http://localhost", "nemotron-x", http.DefaultClient},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				if _, err := New(tc.client, tc.remote, tc.model); err == nil {
					t.Fatal("expected configuration error")
				}
			})
		}
	})
}

func TestJoinSegments(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		segments []string
		want     string
	}{
		{[]string{"Hello world.", " how"}, "Hello world. how"},
		{[]string{"", "Hi.", "  "}, "Hi."},
		{[]string{"今天", "很好"}, "今天很好"}, //nolint:gosmopolitan // Han script joins without spaces.
		{nil, ""},
	} {
		if got := joinSegments(tc.segments...); got != tc.want {
			t.Errorf("joinSegments(%q) = %q, want %q", tc.segments, got, tc.want)
		}
	}
}

// realtimeServer fakes NeMo-Speech.cpp's realtime endpoint. It records the
// session.update, then answers each binary frame with the next events of
// script and the commit with the events of commit.
type realtimeServer struct {
	created json.RawMessage
	script  [][]string
	commit  []string

	update chan map[string]any
	frames chan int
}

func (f *realtimeServer) start(t *testing.T) string {
	f.update = make(chan map[string]any, 1)
	f.frames = make(chan int, 100)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/audio/transcriptions/realtime" {
			t.Errorf("path = %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer func() { _ = conn.CloseNow() }()
		f.serve(r.Context(), conn)
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func (f *realtimeServer) serve(ctx context.Context, conn *websocket.Conn) {
	created := f.created
	if created == nil {
		created = json.RawMessage(`{"type":"session.created","session":{"sample_rate":16000}}`)
	}
	if conn.Write(ctx, websocket.MessageText, created) != nil || !strings.Contains(string(created), "session.created") {
		return
	}
	var update map[string]any
	if wsjson.Read(ctx, conn, &update) != nil {
		return
	}
	f.update <- update
	if conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`)) != nil {
		return
	}
	for i := 0; ; {
		typ, data, err := conn.Read(ctx)
		if err != nil {
			return
		}
		events := f.commit
		if typ == websocket.MessageBinary {
			f.frames <- len(data)
			if i >= len(f.script) {
				continue
			}
			events = f.script[i]
			i++
		}
		for _, ev := range events {
			if conn.Write(ctx, websocket.MessageText, []byte(ev)) != nil {
				return
			}
		}
	}
}

func realtimeRecognizer(t *testing.T, remote string, model Model) *Client {
	r, err := New(http.DefaultClient, remote, model)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func sessionOf(t *testing.T, update map[string]any) map[string]any {
	session, ok := update["session"].(map[string]any)
	if !ok {
		t.Fatalf("update = %v", update)
	}
	return session
}

func delta(s string) string {
	return `{"type":"conversation.item.input_audio_transcription.delta","delta":"` + s + `"}`
}

func completed(s string) string {
	return `{"type":"conversation.item.input_audio_transcription.completed","transcript":"` + s + `"}`
}

const committed = `{"type":"input_audio_buffer.committed"}`

// connect opens a transcription session closed at cleanup.
func connect(t *testing.T, c *Client, opts ...genai.RealtimeOption) genai.RealtimeSession {
	s, err := c.ConnectRealtime(t.Context(), append([]genai.RealtimeOption{genai.RealtimeOptionTranscription{}}, opts...)...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := s.Close(); err != nil {
			t.Error(err)
		}
	})
	return s
}

func send(t *testing.T, s genai.RealtimeSession, in genai.RealtimeInput) {
	if err := s.Send(t.Context(), in); err != nil {
		t.Fatal(err)
	}
}

// collect receives events on another goroutine until TurnDone.
func collect(t *testing.T, s genai.RealtimeSession) <-chan []genai.RealtimeEvent {
	out := make(chan []genai.RealtimeEvent, 1)
	go func() {
		var events []genai.RealtimeEvent
		for e, err := range s.Receive(t.Context()) {
			if err != nil {
				t.Error(err)
				break
			}
			events = append(events, e)
			if e.Kind == genai.RealtimeEventTurnDone {
				break
			}
		}
		out <- events
	}()
	return out
}

func interim(s string) genai.RealtimeEvent {
	return genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptInputInterim, Content: genai.RealtimeContent{Text: s}}
}

func transcript(s string) genai.RealtimeEvent {
	return genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: s}}
}

// transcribeTDT transcribes pcm in a Parakeet TDT session against srv.
func transcribeTDT(t *testing.T, srv *httptest.Server, pcm []byte, opts ...genai.RealtimeOption) (string, error) {
	a, err := New(srv.Client(), srv.URL, ParakeetTDT)
	if err != nil {
		t.Fatal(err)
	}
	s := connect(t, a, opts...)
	send(t, s, genai.RealtimeInputContent{Audio: pcm, Commit: true})
	text := ""
	for e, err := range s.Receive(t.Context()) {
		if err != nil {
			return text, err
		}
		if e.Content.Final {
			text = e.Content.Text
		}
		if e.Kind == genai.RealtimeEventTurnDone {
			break
		}
	}
	return text, nil
}

// readForm returns the multipart fields of a transcription request.
func readForm(t *testing.T, w http.ResponseWriter, r *http.Request) map[string]string {
	r.Body = http.MaxBytesReader(w, r.Body, 1<<20)
	form, err := r.MultipartReader()
	if err != nil {
		t.Error(err)
		return nil
	}
	fields := map[string]string{}
	for {
		part, err := form.NextPart()
		if errors.Is(err, io.EOF) {
			return fields
		}
		if err != nil {
			t.Error(err)
			return nil
		}
		data, err := io.ReadAll(part)
		if err != nil {
			t.Error(err)
			return nil
		}
		fields[part.FormName()] = string(data)
	}
}
