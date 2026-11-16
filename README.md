# genaipy

Local backend python implementations for [github.com/maruel/genai](https://github.com/maruel/genai).


## Python servers

`NewServer(ctx, logger, script, args)` runs `genaipy.LLM` (`llm.py`, an
OpenAI-compatible `/v1/chat/completions`) or `genaipy.ImageGen`
(`image_gen.py`, `/api/generate`) with the pinned `uv` and Python 3.12, which
install the script's dependencies listed in `py.go`. It may download models.
`args` go to the script, such as `--model` for `llm.py`. Pass a context for
cancellation and call `Close` when done. PyPI's `torch` bundles CUDA on Linux;
select another accelerator's wheels through uv's
[index settings](https://docs.astral.sh/uv/guides/integration/pytorch/).

The scripts also run stand alone, e.g. to serve image generation from a
separate machine. Pass the packages `py.go` lists for the script with `--with`:

```
uv run --no-project --python 3.12 --with 'torch>=2.6' --with ... llm.py --host 0.0.0.0 --port 8031
```

The server prints its URL as a JSON line and exits when its stdin closes.
`image_gen.py --prompt PROMPT` writes one image to the current directory
instead of serving.


## Speech

Batch recognizers transcribe one complete audio file per call:
`Transcribe(ctx, audio genai.Doc, language)` returns the trimmed transcript,
and `TranscribeRaw` sends the engine's own request type. `crispasr` and
`nemospeech` share this shape. The document's `Src`, such as an `*os.File`,
is streamed from its current offset under the document's filename, up to
128 MiB; the servers do not fetch a `URL`, which fails with
`base.ErrNotSupported`. Streaming recognizers are `genai.Provider`s
whose `ConnectRealtime`, with `genai.RealtimeOptionTranscription`, streams
signed 16-bit little-endian mono PCM: send audio, then `Commit`; the session
yields drafts, the final transcript and `TurnDone`. In both, the spoken
language is a BCP 47 tag, empty for detection; a language the model does not
support fails with `base.ErrNotSupported` before any audio is sent.

Each engine pairs a client package with a server package that runs the
engine locally; pass the server's `URL` to the client's `New`. The client
reaches a remote server the same way.

`providers/nemospeech` transcribes through an NVIDIA
[NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) server running
Parakeet or Nemotron ASR. `Transcribe` uploads a WAV file (mono or stereo
PCM16 or float32, 8 to 96 kHz, the format NeMo-Speech.cpp documents) with
every model. Nemotron and Parakeet CTC
also stream through `ConnectRealtime` over the server's realtime WebSocket,
yielding interim and segment transcripts as the server decodes; Parakeet TDT
cannot stream. `nemospeechsrv.Download` fetches a pinned
native release, verified against its published SHA-256, and `nemospeechsrv.New`
runs it on a loopback port; pass its `URL` to `nemospeech.New`. The server
downloads the model into NeMo-Speech.cpp's own model cache on first use. No
Python or `uv` is required.

`providers/crispasr` transcribes audio files with Cohere Transcribe 2 through a
[CrispASR](https://github.com/CrispStrobe/CrispASR) server, which identifies
the format from the content whatever the filename: WAV, MP3, FLAC, Ogg Vorbis
and Ogg Opus at any rate, and M4A when `ffmpeg` is on the server's `PATH`. It accepts the 14
languages in `crispasr.Languages`. `crispasr.Models` lists the pinned GGUF
builds: `crispasr.Nano`, Transcribe 2 Nano at Q8_0 (504 MB), and
`crispasr.Transcribe2`, the 2B model at Q5_K (1.5 GB).
`crispasrsrv.Download` fetches the pinned CrispASR CPU release and
`crispasrsrv.DownloadModel` the GGUF from Hugging Face, each verified against
its published SHA-256; pass an absolute cache directory such as the user's
`genaipy/crispasr` cache directory. `crispasrsrv.New` runs the server on a
loopback port. The server transcribes one request at a time. No Python or `uv`
is required.

`providers/kyutai` streams 24 kHz audio to Kyutai STT 1B (English and French)
or 2.6B (English) over moshi-server's `/api/asr-streaming` WebSocket and yields
each word as a draft. `kyutaisrv.New` runs the models through `uv` with
`moshi`, or `moshi-mlx` on Apple silicon. The client also reaches a stock
`moshi-server`, sending the API key given to `kyutai.New`.

`providers/vosk` streams 16 kHz or faster audio to a [Vosk](https://alphacephei.com/vosk/)
server over the [vosk-server](https://github.com/alphacep/vosk-server)
WebSocket protocol, yielding interim drafts and a phrase transcript at each
detected pause. Each `vosk.Models` entry recognizes one language;
`vosk.English` is the 1.8 GB US English server model, using about 7 GB of
memory.
`vosksrv.New(ctx, logger, model)` downloads the model archive, verified against a
pinned SHA-256, into the user's `genaipy/vosk` cache directory and runs the
worker with the pinned `uv`, Python 3.12 and `vosk` package. The client also
reaches a remote vosk-server, such as the `alphacep/kaldi-en` container.

`providers/kittentts` streams speech from a KittenTTS worker: `Synthesize`
yields owned mono S16LE PCM chunks at `kittentts.SampleRate`, 24 kHz, in the
voice given to `kittentts.New`, Jasper by default. `kittenttssrv.New(ctx,
logger, kittenttssrv.Config{})` runs the worker with the pinned `uv` and Python 3.12,
pinning the `kittenml` package and using its streaming API on CPU. The default
model is `KittenML/kitten-tts-2` (1.7B); `kittentts.Models` also lists the
`kitten-tts-2-mini` (82M), `-nano` (17M per language) and `-pico` (7M per
language) ONNX models. Each model loads at a pinned Hugging Face revision,
cached under the user's `genaipy/kittentts` cache directory. The worker reports inference failures as HTTP errors or
truncated streams.

The Python workers download a pinned `uv` release, verified against its
published SHA-256, into the user's `genaipy/uv` cache directory on first use; a
`uv` on `PATH` is not required.

Each server's constructor and download function requires a `*slog.Logger`,
which records downloads and server output. The constructor context owns the
server's lifetime; cancelling a request leaves the server available. A Python
worker exits when its stdin lifeline closes. Startup installs the pinned
package and downloads uncached models; no model installation occurs in default
tests.

## Development

Run `make fix`, `make verify`, `make build`, `go vet ./...`, `make test`, and
`make test-race`. `make tools` installs pinned Go formatting/lint tools and Ruff
(requires uv); ShellCheck must be installed separately. `make git-hooks` enables
the repository's pre-commit static gate.

Default tests run offline. They use fake processes and stubbed model
libraries, and replay the HTTP and WebSocket recordings under each package's
`testdata`: `llm.py` replying with the small ungated SmolLM2 model, and each
CrispASR, NeMo-Speech.cpp and Vosk model transcribing genai's embedded spoken
"orange" clip. `RECORD=failure_only go test -p 1 ./...` records the missing
recordings and those of failing tests; `RECORD=all` records every one again.
Both download the engines, models and Python dependencies and run the real
servers; `-p 1` runs one package's models at a time to bound memory. A working
model requires sufficient memory and appropriate accelerator packages.

`llm.py --model MODEL_ID` selects a Hugging Face text model. The default Llama
model requires Hugging Face authentication; an ungated model such as
`HuggingFaceTB/SmolLM2-135M-Instruct` is suitable for a small CPU test.
