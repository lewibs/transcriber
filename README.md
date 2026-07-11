# Transcriber 🎙️📝

Turn audio recordings into speaker-labeled notes in Obsidian — **fully on-device**. No API keys, no subscription, no audio leaving your machine.

Pick an audio file, and Transcriber:

1. **Imports it into your vault** (converting to MP3 if Obsidian can't play the original format, e.g. `.aac`/`.m4a`)
2. **Creates a note** with the audio embedded at the top so you can listen back
3. **Transcribes it locally** with [NVIDIA Parakeet TDT 0.6B](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) — the model at the top of the open ASR leaderboards — showing live progress and partial text in the note as it works
4. **Detects who is speaking** (up to 4 speakers) with [NVIDIA Sortformer](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2) and formats the transcript as `Speaker 1 / Speaker 2` turns

## Usage

Click the **file-audio ribbon icon** (or run the "Transcribe audio file" command), select an audio file, name the note, hit **Transcribe**. The note shows a live status callout (model download, transcription progress, speaker detection) and fills in the transcript as it goes.

First use downloads the models from Hugging Face (~650 MB for transcription, ~470 MB for speaker detection). They're cached locally and never downloaded again.

## Settings

- **Model** — Parakeet v3 (multilingual, 25 languages) or v2 (English-only)
- **Backend** — CPU (WASM, works everywhere) or GPU (WebGPU, faster where supported; falls back to CPU)
- **Speaker labels** — toggle speaker detection (roughly doubles processing time)
- **Delete old file** — delete the original file after importing it into the vault
- **Audio folder / Notes folder** — where imported audio and transcript notes go

## How it works

Everything runs inside Obsidian via [ONNX Runtime Web](https://onnxruntime.ai/) (WASM). Transcription uses [parakeet.js](https://github.com/ysdede/parakeet.js); speaker diarization is a TypeScript port of the streaming Sortformer pipeline from [parakeet-rs](https://github.com/altunenes/parakeet-rs), including NVIDIA's official post-processing. Word-level timestamps from the ASR are merged with speaker segments to produce the labeled transcript.

## Notes & limitations

- Speaker detection supports up to 4 speakers (model limit)
- Processing is roughly 0.4× realtime on CPU — a 30-minute recording takes ~12 minutes to transcribe, plus about the same again for speaker detection
- Audio format conversion and "delete old file" require desktop (ffmpeg on PATH for conversion)
- On mobile the plugin loads, but running 600 MB+ models in a webview is at your own risk

## Credits

- Started from [nikdanilov/whisper-obsidian-plugin](https://github.com/nikdanilov/whisper-obsidian-plugin) (MIT), since fully rewritten — the OpenAI Whisper API integration was replaced with the local pipeline
- [parakeet.js](https://github.com/ysdede/parakeet.js) by ysdede (MIT)
- [parakeet-rs](https://github.com/altunenes/parakeet-rs) by altunenes (MIT) — reference for the Sortformer port
- Models by NVIDIA (CC-BY-4.0), ONNX exports by [istupakov](https://huggingface.co/istupakov), [ysdede](https://huggingface.co/ysdede), and [altunenes](https://huggingface.co/altunenes)
