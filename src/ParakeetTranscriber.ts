import Transcriber from "main";
import type { ParakeetModel } from "parakeet.js";
import {
	SortformerDiarizer,
	SpeakerSegment,
} from "./SortformerDiarizer";
import { configureOrt } from "./ortEnv";

export type StatusCallback = (message: string) => void;
export type PartialCallback = (partialText: string) => void;

const DIARIZATION_REPO = "altunenes/parakeet-rs";
const DIARIZATION_FILE = "diar_streaming_sortformer_4spk-v2.1.onnx";

interface TimedWord {
	text: string;
	start_time?: number;
	end_time?: number;
}

// Assigns each transcribed word to a diarization segment (by word midpoint)
// and renders "Speaker N:" turns. Returns null when inputs are unusable so
// the caller can fall back to the plain transcript.
export function renderSpeakerTranscript(
	words: TimedWord[] | undefined,
	segments: SpeakerSegment[]
): string | null {
	if (!words || words.length === 0 || segments.length === 0) {
		return null;
	}

	const speakerOrder: number[] = [];
	const speakerLabel = (id: number): number => {
		let idx = speakerOrder.indexOf(id);
		if (idx === -1) {
			speakerOrder.push(id);
			idx = speakerOrder.length - 1;
		}
		return idx + 1;
	};

	const turns: Array<{ label: number; words: string[] }> = [];
	let currentSpeaker: number | null = null;

	for (const w of words) {
		const text = (w.text || "").trim();
		if (!text) {
			continue;
		}
		// Punctuation-only tokens stay with the current speaker instead of
		// opening a new turn ("Speaker 1: ." artifacts)
		if (!/[\p{L}\p{N}]/u.test(text)) {
			if (turns.length > 0) {
				turns[turns.length - 1].words.push(text);
			}
			continue;
		}
		const mid =
			w.start_time !== undefined && w.end_time !== undefined
				? (w.start_time + w.end_time) / 2
				: w.start_time;
		let speaker: number | null = currentSpeaker;
		if (mid !== undefined) {
			const hit = segments.find(
				(s) => mid >= s.start && mid <= s.end
			);
			if (hit) {
				speaker = hit.speaker;
			} else {
				// No active segment (padding gaps) — nearest segment start
				let best: SpeakerSegment | null = null;
				let bestDist = 2.0; // only adopt segments within 2s
				for (const s of segments) {
					const dist =
						mid < s.start ? s.start - mid : mid - s.end;
					if (dist < bestDist) {
						bestDist = dist;
						best = s;
					}
				}
				if (best) {
					speaker = best.speaker;
				}
			}
		}
		if (speaker === null) {
			speaker = segments[0].speaker;
		}
		if (speaker !== currentSpeaker || turns.length === 0) {
			currentSpeaker = speaker;
			turns.push({ label: speakerLabel(speaker), words: [] });
		}
		turns[turns.length - 1].words.push(text);
	}

	if (turns.length === 0) {
		return null;
	}
	return turns
		.map((t) => `**Speaker ${t.label}:** ${t.words.join(" ")}`)
		.join("\n\n");
}

function formatMb(bytes: number): string {
	return (bytes / (1024 * 1024)).toFixed(0);
}

function formatTime(totalSeconds: number): string {
	const minutes = Math.floor(totalSeconds / 60);
	const seconds = Math.round(totalSeconds % 60);
	return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

// Runs NVIDIA Parakeet TDT fully locally via parakeet.js (ONNX Runtime WASM/WebGPU).
// Model weights are downloaded from Hugging Face on first use and cached in
// IndexedDB by parakeet.js, so no audio or text ever leaves the machine.
export class ParakeetTranscriber {
	private plugin: Transcriber;
	private modelPromise: Promise<ParakeetModel> | null = null;
	private loadedKey: string | null = null;
	private diarizerPromise: Promise<SortformerDiarizer> | null = null;

	constructor(plugin: Transcriber) {
		this.plugin = plugin;
	}

	private getDiarizer(
		onStatus?: StatusCallback
	): Promise<SortformerDiarizer> {
		if (!this.diarizerPromise) {
			this.diarizerPromise = this.loadDiarizer(onStatus).catch(
				(err) => {
					this.diarizerPromise = null;
					throw err;
				}
			);
		}
		return this.diarizerPromise;
	}

	private async loadDiarizer(
		onStatus?: StatusCallback
	): Promise<SortformerDiarizer> {
		const { getModelFile } = await import("parakeet.js");
		onStatus?.("Loading speaker model — checking local cache…");
		const url = await getModelFile(DIARIZATION_REPO, DIARIZATION_FILE, {
			progress: ({ loaded, total }) => {
				const pct =
					total > 0 ? Math.round((loaded / total) * 100) : 0;
				onStatus?.(
					`Downloading speaker model — ${formatMb(
						loaded
					)}/${formatMb(total)} MB (${pct}%)`
				);
			},
		});
		onStatus?.("Initializing speaker model…");
		const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
		const diarizer = await SortformerDiarizer.create(bytes);
		console.log("[Transcriber] sortformer diarizer ready");
		return diarizer;
	}

	private settingsKey(): string {
		const { localModel, localBackend } = this.plugin.settings;
		return `${localModel}|${localBackend}`;
	}

	private getModel(onStatus?: StatusCallback): Promise<ParakeetModel> {
		if (!this.modelPromise || this.loadedKey !== this.settingsKey()) {
			this.loadedKey = this.settingsKey();
			this.modelPromise = this.loadModel(onStatus).catch((err) => {
				// Clear the cached promise so the next attempt retries the load
				this.modelPromise = null;
				throw err;
			});
		}
		return this.modelPromise;
	}

	private async loadModel(onStatus?: StatusCallback): Promise<ParakeetModel> {
		console.log("[Transcriber] loading parakeet.js module…");
		const { fromHub } = await import("parakeet.js");
		const { localModel, localBackend } = this.plugin.settings;
		console.log(
			`[Transcriber] parakeet.js loaded; calling fromHub(${localModel}, ${localBackend})`
		);

		const progress = ({
			loaded,
			total,
			file,
		}: {
			loaded: number;
			total: number;
			file: string;
		}) => {
			const pct = total > 0 ? Math.round((loaded / total) * 100) : 0;
			console.log(
				`[Transcriber] download progress: ${file} ${formatMb(
					loaded
				)}/${formatMb(total)} MB`
			);
			onStatus?.(
				`Downloading model file \`${file}\` — ${formatMb(
					loaded
				)}/${formatMb(total)} MB (${pct}%)`
			);
		};

		// Configure ORT for this environment before parakeet.js initializes
		// its own session.
		const cpuThreads = await configureOrt();

		// GPU is the default, but only attempt it when a WebGPU adapter is
		// actually present — otherwise go straight to CPU without errors or
		// a pointless multi-GB encoder download.
		let backend = localBackend;
		if (backend === "webgpu") {
			const gpu = (
				navigator as Navigator & {
					gpu?: { requestAdapter(): Promise<unknown> };
				}
			).gpu;
			const adapter = gpu
				? await gpu.requestAdapter().catch(() => null)
				: null;
			if (!adapter) {
				console.log(
					"[Transcriber] no WebGPU adapter — using CPU (WASM)"
				);
				onStatus?.("No GPU available — using CPU.");
				backend = "wasm";
			}
		}

		try {
			onStatus?.(
				`Loading ${localModel} (${backend}) — checking local cache…`
			);
			const model = await fromHub(localModel, {
				backend,
				// WebGPU cannot run the int8 encoder; fp16 halves the download
				// vs fp32. WASM runs best fully int8.
				encoderQuant: backend === "wasm" ? "int8" : "fp16",
				decoderQuant: "int8",
				cpuThreads,
				progress,
			});
			console.log("[Transcriber] fromHub resolved; model ready");
			onStatus?.("Model loaded.");
			return model;
		} catch (err) {
			if (backend !== "wasm") {
				console.error(
					"Parakeet WebGPU load failed, falling back to WASM:",
					err
				);
				onStatus?.("WebGPU unavailable, falling back to WASM…");
				const model = await fromHub(localModel, {
					backend: "wasm",
					encoderQuant: "int8",
					decoderQuant: "int8",
					cpuThreads,
					progress,
				});
				onStatus?.("Model loaded.");
				return model;
			}
			throw err;
		}
	}

	// Decodes any browser-supported audio container and resamples it to the
	// mono 16 kHz PCM the model expects.
	private async decodeToMono16k(data: ArrayBuffer): Promise<Float32Array> {
		const audioContext = new AudioContext({ sampleRate: 16000 });
		try {
			const decoded = await audioContext.decodeAudioData(data);
			if (decoded.numberOfChannels === 1) {
				return decoded.getChannelData(0);
			}
			const mono = new Float32Array(decoded.length);
			for (
				let channel = 0;
				channel < decoded.numberOfChannels;
				channel++
			) {
				const samples = decoded.getChannelData(channel);
				for (let i = 0; i < samples.length; i++) {
					mono[i] += samples[i];
				}
			}
			for (let i = 0; i < mono.length; i++) {
				mono[i] /= decoded.numberOfChannels;
			}
			return mono;
		} finally {
			await audioContext.close();
		}
	}

	async transcribe(
		data: ArrayBuffer,
		onStatus?: StatusCallback,
		onPartial?: PartialCallback
	): Promise<string> {
		const model = await this.getModel(onStatus);

		onStatus?.("Decoding audio…");
		// decodeAudioData detaches the buffer it is given, so pass a copy
		const pcm = await this.decodeToMono16k(data.slice(0));
		const totalSeconds = pcm.length / 16000;

		const { text, words } = await this.runAsr(
			model,
			pcm,
			totalSeconds,
			onStatus,
			onPartial
		);

		if (this.plugin.settings.speakerLabels) {
			try {
				const diarizer = await this.getDiarizer(onStatus);
				const segments = await diarizer.diarize(pcm, (fraction) =>
					onStatus?.(
						`Detecting speakers — ${Math.round(fraction * 100)}%`
					)
				);
				console.log(
					`[Transcriber] diarization found ${segments.length} segments`
				);
				const labeled = renderSpeakerTranscript(words, segments);
				if (labeled) {
					return labeled;
				}
				onStatus?.(
					"No speaker segments found — using plain transcript."
				);
			} catch (err) {
				console.error("Speaker diarization failed:", err);
				onStatus?.(
					"Speaker detection failed — using plain transcript."
				);
			}
		}
		return text;
	}

	private async runAsr(
		model: ParakeetModel,
		pcm: Float32Array,
		totalSeconds: number,
		onStatus?: StatusCallback,
		onPartial?: PartialCallback
	): Promise<{ text: string; words?: TimedWord[] }> {
		// Short clips: single pass
		if (totalSeconds <= 75) {
			onStatus?.(`Transcribing ${formatTime(totalSeconds)} of audio…`);
			const result = await model.transcribe(pcm, 16000, {
				returnTimestamps: true,
			});
			return {
				text: result.utterance_text.trim(),
				words: result.words,
			};
		}

		// Long recordings: feed the streaming transcriber in 15 s chunks so
		// progress and partial text can be reported between chunks
		try {
			const streamer = model.createStreamingTranscriber({
				sampleRate: 16000,
				returnTimestamps: true,
			});
			const chunkSamples = 15 * 16000;
			let text = "";
			for (
				let offset = 0;
				offset < pcm.length;
				offset += chunkSamples
			) {
				const chunk = pcm.subarray(
					offset,
					Math.min(offset + chunkSamples, pcm.length)
				);
				const result = await streamer.processChunk(chunk);
				text = result.text;
				const doneSeconds = Math.min(
					(offset + chunkSamples) / 16000,
					totalSeconds
				);
				const pct = Math.round((doneSeconds / totalSeconds) * 100);
				onStatus?.(
					`Transcribing — ${formatTime(doneSeconds)} of ${formatTime(
						totalSeconds
					)} (${pct}%)`
				);
				onPartial?.(text);
				// Yield so throttled note writes and notices can flush;
				// WASM inference otherwise monopolizes the main thread
				await new Promise((resolve) => setTimeout(resolve, 0));
			}
			const finalResult = streamer.finalize();
			return {
				text: (finalResult.text || text).trim(),
				words: finalResult.words,
			};
		} catch (err) {
			// Streaming path failed — fall back to the built-in long-form API
			console.error(
				"Streaming transcription failed, falling back to transcribeLongAudio:",
				err
			);
			onStatus?.(
				`Transcribing ${formatTime(
					totalSeconds
				)} of audio in one pass (no incremental progress available)…`
			);
			const result = await model.transcribeLongAudio(pcm, 16000, {
				returnTimestamps: "word",
			});
			return { text: result.text.trim(), words: result.words };
		}
	}
}
