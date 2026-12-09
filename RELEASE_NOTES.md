# Pending genaipy release notes

- New `providers/crispasr` and `providers/crispasr/crispasrsrv` transcribe
  audio files (WAV, MP3, FLAC, Ogg) with Cohere Transcribe 2 Nano or 2B
  through a managed CrispASR 0.8.57 CPU server, or a remote CrispASR server.
  No Python is required.
- Breaking: `providers/whistle` and `providers/whistle/whistlesrv` are
  removed. cactus-needle no longer publishes the native engine wheels its
  worker downloads at startup: 3.1.0 and 3.2.10 both fail with a 404 on
  Hugging Face `Cactus-Compute/needle3/python/`, on every platform. Switch to
  another recognizer, such as `crispasr` or `nemospeech`.
- Breaking: Parakeet TDT no longer pretends to stream. `nemospeech.Client`
  transcribes one complete WAV file per call with
  `Transcribe(ctx, audio genai.Doc, language string) (string, error)`, the
  shape `crispasr.Client` shares; `TranscribeRaw` sends the engine's own
  request type. The document's `Src` is streamed from its current offset
  under its filename; a `URL` is `base.ErrNotSupported`. `language` is a
  BCP 47 tag, empty or `und` for detection; a malformed or unsupported one is
  `base.ErrNotSupported`.
  - `nemospeech.Client.ConnectRealtime` returns `base.ErrNotSupported` for
    `nemospeech.ParakeetTDT` and `Capabilities().Realtime` is false for it.
    Pass a WAV file to `Transcribe`, which every NeMo-Speech model accepts.
    Nemotron and Parakeet CTC keep streaming through `ConnectRealtime`.
- `nemospeech.NemotronASR` realtime sessions send 640 ms of silence before a
  commit. NeMo-Speech.cpp 0.3.0 otherwise dropped the end of speech: a
  streamed spoken "orange" was transcribed as "Ora".
- Contributors: `make smoke` and `GENAIPY_MODEL_SMOKE` are replaced by
  recordings. `go test` replays the recorded llm.py reply and every CrispASR,
  NeMo-Speech.cpp and Vosk model transcribing genai's spoken "orange" clip,
  offline. `RECORD=failure_only` records missing or failing recordings and
  `RECORD=all` records them all again; both download the engines and models
  and run the real servers. `GENAIPY_MODEL_CACHE`,
  `GENAIPY_NEMOSPEECH_SMOKE_PCM`, `GENAIPY_NEMOSPEECH_SMOKE_MODEL` and
  `GENAIPY_VOSK_SMOKE_PCM` are removed.
- Managed NeMo-Speech.cpp servers no longer die of SIGPIPE when the logger
  discards Info records: the server's output is now always drained.
- Servers and downloads take an explicit `*slog.Logger` instead of logging to
  `slog.Default`; a nil logger is an error. Pass your logger, or
  `slog.Default()` to keep the previous output:
  - `kittenttssrv.New(ctx, cfg)` becomes `kittenttssrv.New(ctx, logger, cfg)`.
  - `nemospeechsrv.Download(ctx, cacheDir, backend)` becomes
    `nemospeechsrv.Download(ctx, logger, cacheDir, backend)`.
  - `nemospeechsrv.New(ctx, exe, model)` becomes
    `nemospeechsrv.New(ctx, logger, exe, model)`.
  - `vosksrv.New(ctx, model)` becomes `vosksrv.New(ctx, logger, model)`.
- Breaking: `NewServer` runs `llm.py` and `image_gen.py` with the pinned `uv`
  and Python 3.12 instead of a virtualenv from the system `python3 -m venv` and
  pip, so the system Python and its venv module are no longer needed. Each
  script installs only its own dependencies.
  - `NewServer(ctx, script, cacheDir, logName, extraArgs)` becomes
    `NewServer(ctx, logger, script, args)`. `script` is `genaipy.LLM` or
    `genaipy.ImageGen`. The required `*slog.Logger` replaces the log file;
    `cacheDir` is gone, as the venv it held is replaced by uv's cache. Delete
    the old cache directory.
  - The scripts listen on a free loopback port by default and exit when their
    stdin closes. `GET /health` is removed; `image_gen.py` no longer saves
    served images to its working directory, only `--prompt` writes a file.
  - `setup.sh`, `setup.bat` and `requirements.txt` are removed. Run a script
    stand alone with `uv run` and the packages `py.go` lists, as the README
    shows.
