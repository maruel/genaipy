// Copyright 2026 Marc-Antoine Ruel. All rights reserved.
// Use of this source code is governed under the Apache License, Version 2.0
// that can be found in the LICENSE file.

// NeMo-Speech.cpp realtime transcription as a genai.RealtimeSession.

package nemospeech

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"iter"
	"net"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/coder/websocket"
	"github.com/maruel/genai"
	"github.com/maruel/genai/base"
	"github.com/maruel/genaipy/internal/speech"
)

// realtimeOptions are the transcription session settings of realtime
// options.
type realtimeOptions struct {
	// sampleRate is the input rate, 16 kHz unless set.
	sampleRate int
	// language is the spoken language as a BCP 47 tag, empty unless set.
	language string
}

// parseOptions validates opts for a transcription session. It requires
// [genai.RealtimeOptionTranscription] and accepts [genai.RealtimeOptionAudio]
// input settings from 8 to 96 kHz and client turn detection; anything else is
// [base.ErrNotSupported].
func parseOptions(opts []genai.RealtimeOption) (realtimeOptions, error) {
	o := realtimeOptions{sampleRate: 16000}
	isTranscription := false
	var unsupported []string
	for _, opt := range opts {
		if opt == nil {
			return realtimeOptions{}, errors.New("realtime option must not be nil")
		}
		if err := opt.Validate(); err != nil {
			return realtimeOptions{}, fmt.Errorf("realtime option %T: %w", opt, err)
		}
		switch v := opt.(type) {
		case genai.RealtimeOptionTranscription:
			isTranscription = true
		case *genai.RealtimeOptionAudio:
			if v.Voice != "" {
				unsupported = append(unsupported, "voice")
			}
			if v.OutputTranscription {
				unsupported = append(unsupported, "output transcription")
			}
			if v.InputFormat.SampleRate != 0 {
				o.sampleRate = v.InputFormat.SampleRate
			}
			o.language = v.InputLanguage
		case genai.RealtimeTurnDetection:
			if v == genai.RealtimeTurnServer {
				unsupported = append(unsupported, "server turn detection")
			}
		default:
			unsupported = append(unsupported, fmt.Sprintf("%T", opt))
		}
	}
	if !isTranscription {
		unsupported = append(unsupported, "conversation")
	}
	if o.sampleRate < 8000 || o.sampleRate > 96000 {
		unsupported = append(unsupported, fmt.Sprintf("input sample rate %d Hz", o.sampleRate))
	}
	if len(unsupported) != 0 {
		return realtimeOptions{}, &base.ErrNotSupported{Options: unsupported}
	}
	return o, nil
}

// realtimeEvent is a server event of NeMo-Speech.cpp's
// /v1/audio/transcriptions/realtime protocol (docs/api.md, and the realtime
// handler in server/http/http_server.cpp, in NVIDIA/NeMo-Speech.cpp v0.3.0).
type realtimeEvent struct {
	Type       string         `json:"type"`
	Delta      string         `json:"delta"`
	Transcript string         `json:"transcript"`
	Error      *realtimeError `json:"error"`
}

func (ev *realtimeEvent) err() error {
	return fmt.Errorf("realtime transcription error %s: %s", ev.Error.Code, ev.Error.Message)
}

// realtimeError is the error of a realtime server event.
type realtimeError struct {
	Message string `json:"message"`
	Code    string `json:"code"`
}

// session transcribes one utterance over NeMo-Speech.cpp's realtime
// WebSocket. The server decodes each audio frame before reading the next, so
// Send waits for recognition to catch up.
//
// The server emits a final transcript per segment whenever its endpointer
// detects the end of speech, then partials of the next segment. Segment finals
// become input transcript deltas and the current partial an interim
// transcript, each prefixed with the space that joins it to the text before.
type session struct {
	conn *websocket.Conn
	info genai.RealtimeSessionInfo
	// padding is the bytes of silence Send writes before the commit.
	padding int
	// dec decodes every server message; only the receiver uses it.
	dec jsontext.Decoder
	// enc encodes every client message, under mu once the session is shared.
	enc jsontext.Encoder

	// Receiver-owned, so a consumer that stops early and receives again loses
	// nothing: text is the completed segments, partial the current segment's
	// draft, and pending the untaken events of one server message.
	text, partial string
	pending       []genai.RealtimeEvent

	mu        sync.Mutex
	committed bool
}

// Info implements genai.RealtimeSession.
func (s *session) Info() genai.RealtimeSessionInfo { return s.info }

// Close implements genai.RealtimeSession.
func (s *session) Close() error {
	if err := s.conn.CloseNow(); err != nil && !errors.Is(err, net.ErrClosed) {
		return err
	}
	return nil
}

// Send implements genai.RealtimeSession. It accepts audio until Commit.
func (s *session) Send(ctx context.Context, in genai.RealtimeInput) error {
	if in == nil {
		return errors.New("realtime input is nil")
	}
	if err := in.Validate(); err != nil {
		return err
	}
	v, ok := in.(genai.RealtimeInputContent)
	if !ok || v.Audio == nil && !v.Commit || v.Generate {
		return fmt.Errorf("NeMo-Speech transcription accepts only audio and commits: %w", &base.ErrNotSupported{Options: []string{fmt.Sprintf("%T", in)}})
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.committed {
		return errors.New("NeMo-Speech transcription already committed its utterance")
	}
	if len(v.Audio) != 0 {
		if err := s.conn.Write(ctx, websocket.MessageBinary, v.Audio); err != nil {
			return fmt.Errorf("send realtime audio: %w", err)
		}
	}
	if v.Commit {
		if s.padding != 0 {
			if err := s.conn.Write(ctx, websocket.MessageBinary, make([]byte, s.padding)); err != nil {
				return fmt.Errorf("send realtime audio: %w", err)
			}
		}
		if err := s.write(ctx, map[string]string{"type": "input_audio_buffer.commit"}); err != nil {
			return fmt.Errorf("commit realtime audio: %w", err)
		}
		s.committed = true
	}
	return nil
}

// Receive implements genai.RealtimeSession. The final transcript and TurnDone
// follow the server's acknowledgement of the commit. A server error ends the
// session.
func (s *session) Receive(ctx context.Context) iter.Seq2[genai.RealtimeEvent, error] {
	return func(yield func(genai.RealtimeEvent, error) bool) {
		for {
			if len(s.pending) != 0 {
				e := s.pending[0]
				s.pending[0] = genai.RealtimeEvent{}
				s.pending = s.pending[1:]
				if !yield(e, nil) {
					return
				}
				continue
			}
			var ev realtimeEvent
			if err := read(ctx, s.conn, &s.dec, &ev); err != nil {
				yield(genai.RealtimeEvent{}, fmt.Errorf("read realtime transcription: %w", err))
				return
			}
			switch ev.Type {
			case "conversation.item.input_audio_transcription.delta":
				// TODO: The server sends the whole partial instead of its
				// extension when the new partial does not extend the previous
				// one (emit in server/http/http_server.cpp, v0.3.0), and the
				// event does not say which it is. Partials are detokenized from
				// an append-only greedy token list, so a revision is not
				// expected for the supported models; none was observed. A
				// replaced partial shows as repeated text until the segment's
				// final. Fix upstream by flagging replacements, then honor it.
				s.partial += ev.Delta
				s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptInputInterim, Content: genai.RealtimeContent{Text: joinSegments(s.text, s.partial)[len(s.text):]}})
			case "conversation.item.input_audio_transcription.completed":
				joined := joinSegments(s.text, ev.Transcript)
				if d := joined[len(s.text):]; d != "" {
					s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: d}})
				}
				s.text, s.partial = joined, ""
			case "input_audio_buffer.committed":
				if s.text != "" {
					s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventTranscriptInput, Content: genai.RealtimeContent{Text: s.text, Final: true}})
				}
				s.pending = append(s.pending, genai.RealtimeEvent{Kind: genai.RealtimeEventTurnDone})
			case "error":
				if ev.Error == nil {
					yield(genai.RealtimeEvent{}, errors.New("realtime transcription error without details"))
				} else {
					yield(genai.RealtimeEvent{}, ev.err())
				}
				return
			default:
			}
		}
	}
}

// commitPaddingMS is the silence, in milliseconds, that a [NemotronASR]
// session sends before committing.
//
// NeMo-Speech.cpp 0.3.0 with nemotron-3.5 (streaming rnnt, left=56 center=1
// right=1 encoder frames, step=160ms, per its log) drops the end of speech at
// commit; the server calls stream->finish() (server/http/http_server.cpp).
// Measured on linux/arm64 CPU with genai's 0.74 s spoken "orange"
// (scoreboard testdata/audio.wav) in 100 ms frames, padding sent as one frame
// before the commit: without it the transcript is "Ora". Shifting the clip by
// 0 to 140 ms of leading silence in 20 ms steps, the shortest padding giving
// "Orange" ranged from at most 100 ms to 300 ms; 280 ms still gave "Orang" at
// 80 and 100 ms shifts, while 320 ms through 1000 ms gave "Orange" at every
// shift. 640 ms is twice that worst case. The clip upsampled to 48 and
// 96 kHz also gave "Orange" with 640 ms in one frame, 122880 bytes at 96 kHz.
//
// Only nemotron-3.5 pads: nemotron-en transcribed "Orange" unchanged with 0 to
// 1000 ms of padding, while parakeet-ctc's "orange" became "p" or "pant" with
// 80 ms or more.
const commitPaddingMS = 640

// dialSession opens a session on srv for PCM at rate in language code; an
// empty code lets the model choose. padding is the bytes of silence sent
// before the commit.
func dialSession(ctx context.Context, srv *speech.Server, rate int, code string, padding int) (*session, error) {
	conn, _, err := websocket.Dial(ctx, srv.URL+"/v1/audio/transcriptions/realtime", &websocket.DialOptions{HTTPClient: srv.Client}) //nolint:bodyclose // coder/websocket owns the response body.
	if err != nil {
		return nil, fmt.Errorf("open realtime transcription: %w", err)
	}
	// Each event carries at most a segment's transcript.
	conn.SetReadLimit(1 << 20)
	s := &session{conn: conn, padding: padding, info: genai.RealtimeSessionInfo{
		InputFormat:     genai.AudioFormat{SampleRate: rate},
		InputModalities: []genai.Modality{genai.ModalityAudio},
		TurnDetection:   genai.RealtimeTurnManual,
		Capabilities:    genai.RealtimeCapabilities{AudioCommit: true},
	}}
	if err := s.start(ctx, rate, code); err != nil {
		_ = conn.CloseNow()
		return nil, err
	}
	return s, nil
}

// start configures the session before audio, which the server requires.
func (s *session) start(ctx context.Context, sampleRate int, code string) error {
	if err := s.expectEvent(ctx, "session.created"); err != nil {
		return err
	}
	update := sessionUpdate{Type: "session.update", Session: sessionConfig{SampleRate: sampleRate, Language: code}}
	if err := s.write(ctx, update); err != nil {
		return fmt.Errorf("configure realtime transcription: %w", err)
	}
	return s.expectEvent(ctx, "session.updated")
}

func (s *session) expectEvent(ctx context.Context, want string) error {
	var ev realtimeEvent
	if err := read(ctx, s.conn, &s.dec, &ev); err != nil {
		return fmt.Errorf("read realtime transcription: %w", err)
	}
	if ev.Error != nil {
		return ev.err()
	}
	if ev.Type != want {
		return fmt.Errorf("realtime transcription sent %q instead of %q", ev.Type, want)
	}
	return nil
}

// sessionUpdate is the client event that configures a realtime session.
type sessionUpdate struct {
	Type    string        `json:"type"`
	Session sessionConfig `json:"session"`
}

// sessionConfig is the audio input of a realtime session.
type sessionConfig struct {
	SampleRate int    `json:"sample_rate"`
	Language   string `json:"language,omitempty"`
}

// read decodes the next message into v with dec, reused across messages.
// Invalid UTF-8 in a string decodes as U+FFFD, so a stray byte in a transcript
// does not end the session. A message that does not hold exactly one JSON value
// closes the connection with StatusInvalidFramePayloadData.
func read(ctx context.Context, conn *websocket.Conn, dec *jsontext.Decoder, v any) error {
	_, r, err := conn.Reader(ctx)
	if err != nil {
		return err
	}
	dec.Reset(r, jsontext.AllowInvalidUTF8(true))
	if err = json.UnmarshalDecode(dec, v); err == nil {
		// Reading to the end also drains the message, which the connection
		// requires before the next one.
		if _, err = dec.ReadToken(); errors.Is(err, io.EOF) {
			return nil
		} else if err == nil {
			err = errors.New("trailing data after the JSON value")
		}
	}
	_ = conn.Close(websocket.StatusInvalidFramePayloadData, "failed to decode JSON")
	return fmt.Errorf("decode JSON message: %w", err)
}

// write sends v as one text message, encoded with s.enc.
func (s *session) write(ctx context.Context, v any) error {
	w, err := s.conn.Writer(ctx, websocket.MessageText)
	if err != nil {
		return err
	}
	s.enc.Reset(w)
	if err := json.MarshalEncode(&s.enc, v); err != nil {
		_ = w.Close()
		return fmt.Errorf("encode JSON message: %w", err)
	}
	return w.Close()
}

// joinSegments joins transcript segments with a space, except next to a
// script written without spaces.
func joinSegments(segments ...string) string {
	var b strings.Builder
	for _, seg := range segments {
		if seg = strings.TrimSpace(seg); seg == "" {
			continue
		}
		if b.Len() > 0 {
			prev, _ := utf8.DecodeLastRuneInString(b.String())
			next, _ := utf8.DecodeRuneInString(seg)
			if !unspaced(prev) && !unspaced(next) {
				b.WriteByte(' ')
			}
		}
		b.WriteString(seg)
	}
	return b.String()
}

func unspaced(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Thai, unicode.Lao, unicode.Khmer, unicode.Myanmar)
}

var _ genai.RealtimeSession = (*session)(nil)
