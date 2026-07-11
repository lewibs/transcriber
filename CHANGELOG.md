# Changelog

## 2.0.0 (2026-07-11)

Complete rewrite as **Transcriber** — fully on-device transcription:

- Replaced the OpenAI Whisper API integration with local NVIDIA Parakeet TDT (via parakeet.js / ONNX Runtime WASM)
- Added speaker diarization (NVIDIA streaming Sortformer v2.1, TypeScript port of the parakeet-rs pipeline) with `Speaker 1 / Speaker 2` transcript formatting
- New flow: select audio file → import into vault (auto-converting unplayable formats to MP3) → note with embedded audio → live transcription progress and partial transcript in the note
- Removed in-app recording and all API settings; minimal settings surface
- Obsidian-specific fixes: single-threaded WASM (no cross-origin isolation in Electron), MP3 conversion (Electron lacks AAC codecs), main-thread yields for live note updates
