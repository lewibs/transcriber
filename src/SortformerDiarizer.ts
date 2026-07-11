// TypeScript port of NVIDIA Streaming Sortformer v2 speaker diarization,
// following parakeet-rs (MIT, https://github.com/altunenes/parakeet-rs
// src/sortformer.rs) which mirrors NeMo's streaming_sortformer recipe.
//
// Model: altunenes/parakeet-rs / diar_streaming_sortformer_4spk-v2.1.onnx
// ONNX io: inputs  chunk(1,T,128) chunk_lengths spkcache(1,L,512)
//                  spkcache_lengths fifo(1,F,512) fifo_lengths
//          outputs spkcache_fifo_chunk_preds(1,L+F+T',4) chunk_pre_encode_embs(1,T',512)

import type * as OrtTypes from "onnxruntime-web";

// Feature extraction constants (NeMo defaults, matches librosa center=True)
const N_FFT = 512;
const WIN_LENGTH = 400;
const HOP_LENGTH = 160;
const N_MELS = 128;
const PREEMPH = 0.97;
const LOG_ZERO_GUARD = 5.960_464_5e-8; // 2^-24
const SAMPLE_RATE = 16000;

// Streaming constants (from the ONNX export)
const CHUNK_LEN = 124; // model frames per chunk (~10s at 80ms)
const FIFO_LEN = 124;
const SPKCACHE_LEN = 188;
const RIGHT_CONTEXT = 1;
const SUBSAMPLING = 8; // mel frames -> model frames
const EMB_DIM = 512;
export const NUM_SPEAKERS = 4;
const FRAME_DURATION = 0.08; // seconds per model frame

// Speaker-cache compression params (from NeMo)
const SPKCACHE_SIL_FRAMES_PER_SPK = 3;
const PRED_SCORE_THRESHOLD = 0.25;
const STRONG_BOOST_RATE = 0.75;
const WEAK_BOOST_RATE = 1.5;
const MIN_POS_SCORES_RATE = 0.5;
const SIL_THRESHOLD = 0.2;
const MAX_INDEX = 99999;
const LN_HALF = Math.log(0.5);

// CallHome post-processing config (NVIDIA official v2 yaml)
const CONFIG = {
	onset: 0.641,
	offset: 0.561,
	padOnset: 0.229,
	padOffset: 0.079,
	minDurationOn: 0.511,
	minDurationOff: 0.296,
	medianWindow: 11,
};

export interface SpeakerSegment {
	start: number; // seconds
	end: number; // seconds
	speaker: number; // 0..3
}

// ---------------------------------------------------------------------------
// Mel feature extraction (librosa-compatible, Slaney filterbank, NO
// normalization — Sortformer uses normalize='NA' unlike the ASR preprocessor)
// ---------------------------------------------------------------------------

const F_SP = 200.0 / 3.0;
const MIN_LOG_HZ = 1000.0;
const MIN_LOG_MEL = MIN_LOG_HZ / F_SP;
const LOG_STEP = 0.06875177742094912;

function hzToMelSlaney(hz: number): number {
	return hz < MIN_LOG_HZ
		? hz / F_SP
		: MIN_LOG_MEL + Math.log(hz / MIN_LOG_HZ) / LOG_STEP;
}

function melToHzSlaney(mel: number): number {
	return mel < MIN_LOG_MEL
		? mel * F_SP
		: MIN_LOG_HZ * Math.exp((mel - MIN_LOG_MEL) * LOG_STEP);
}

function createMelFilterbank(): Float32Array {
	const freqBins = N_FFT / 2 + 1;
	const filterbank = new Float32Array(N_MELS * freqBins);
	const fmax = SAMPLE_RATE / 2;
	const melMin = hzToMelSlaney(0);
	const melMax = hzToMelSlaney(fmax);

	const melPoints: number[] = [];
	for (let i = 0; i <= N_MELS + 1; i++) {
		melPoints.push(
			melToHzSlaney(melMin + ((melMax - melMin) * i) / (N_MELS + 1))
		);
	}
	const fdiff: number[] = [];
	for (let i = 0; i < melPoints.length - 1; i++) {
		fdiff.push(melPoints[i + 1] - melPoints[i]);
	}

	for (let m = 0; m < N_MELS; m++) {
		const enorm = 2.0 / (melPoints[m + 2] - melPoints[m]);
		for (let k = 0; k < freqBins; k++) {
			const freq = (k * SAMPLE_RATE) / N_FFT;
			const lower = (freq - melPoints[m]) / fdiff[m];
			const upper = (melPoints[m + 2] - freq) / fdiff[m + 1];
			filterbank[m * freqBins + k] =
				Math.max(0, Math.min(lower, upper)) * enorm;
		}
	}
	return filterbank;
}

// Iterative in-place radix-2 complex FFT (N must be a power of two)
function fftInPlace(re: Float64Array, im: Float64Array): void {
	const n = re.length;
	for (let i = 1, j = 0; i < n; i++) {
		let bit = n >> 1;
		for (; j & bit; bit >>= 1) {
			j ^= bit;
		}
		j ^= bit;
		if (i < j) {
			[re[i], re[j]] = [re[j], re[i]];
			[im[i], im[j]] = [im[j], im[i]];
		}
	}
	for (let len = 2; len <= n; len <<= 1) {
		const ang = (-2 * Math.PI) / len;
		const wRe = Math.cos(ang);
		const wIm = Math.sin(ang);
		for (let i = 0; i < n; i += len) {
			let curRe = 1;
			let curIm = 0;
			for (let k = 0; k < len / 2; k++) {
				const uRe = re[i + k];
				const uIm = im[i + k];
				const vRe =
					re[i + k + len / 2] * curRe - im[i + k + len / 2] * curIm;
				const vIm =
					re[i + k + len / 2] * curIm + im[i + k + len / 2] * curRe;
				re[i + k] = uRe + vRe;
				im[i + k] = uIm + vIm;
				re[i + k + len / 2] = uRe - vRe;
				im[i + k + len / 2] = uIm - vIm;
				const nextRe = curRe * wRe - curIm * wIm;
				curIm = curRe * wIm + curIm * wRe;
				curRe = nextRe;
			}
		}
	}
}

function hannWindow(length: number): Float32Array {
	// Periodic window (librosa fftbins=True): divide by N, not N-1
	const w = new Float32Array(length);
	for (let i = 0; i < length; i++) {
		w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / length);
	}
	return w;
}

// Returns log-mel features shape (nFrames, N_MELS) row-major
function extractMelFeatures(
	audio: Float32Array,
	melBasis: Float32Array
): { data: Float32Array; nFrames: number } {
	// Preemphasis
	const pre = new Float32Array(audio.length);
	if (audio.length > 0) {
		pre[0] = audio[0];
		for (let i = 1; i < audio.length; i++) {
			pre[i] = audio[i] - PREEMPH * audio[i - 1];
		}
	}

	// STFT with center=True zero padding
	const padAmount = N_FFT / 2;
	const paddedLen = pre.length + 2 * padAmount;
	const nFrames = Math.floor((paddedLen - N_FFT) / HOP_LENGTH) + 1;
	const freqBins = N_FFT / 2 + 1;

	const hann = hannWindow(WIN_LENGTH);
	const winOffset = (N_FFT - WIN_LENGTH) / 2;
	const fftWindow = new Float32Array(N_FFT);
	fftWindow.set(hann, winOffset);

	const power = new Float32Array(freqBins * nFrames); // (bin, frame)
	const re = new Float64Array(N_FFT);
	const im = new Float64Array(N_FFT);

	for (let frame = 0; frame < nFrames; frame++) {
		const start = frame * HOP_LENGTH;
		for (let i = 0; i < N_FFT; i++) {
			const srcIdx = start + i - padAmount;
			const sample =
				srcIdx >= 0 && srcIdx < pre.length ? pre[srcIdx] : 0;
			re[i] = sample * fftWindow[i];
			im[i] = 0;
		}
		fftInPlace(re, im);
		for (let k = 0; k < freqBins; k++) {
			power[k * nFrames + frame] = re[k] * re[k] + im[k] * im[k];
		}
	}

	// Mel filterbank + log; output (frame, mel) row-major
	const out = new Float32Array(nFrames * N_MELS);
	for (let m = 0; m < N_MELS; m++) {
		const fbRow = m * freqBins;
		for (let frame = 0; frame < nFrames; frame++) {
			let sum = 0;
			for (let k = 0; k < freqBins; k++) {
				const fb = melBasis[fbRow + k];
				if (fb !== 0) {
					sum += fb * power[k * nFrames + frame];
				}
			}
			out[frame * N_MELS + m] = Math.log(sum + LOG_ZERO_GUARD);
		}
	}
	return { data: out, nFrames };
}

// ---------------------------------------------------------------------------
// Streaming Sortformer engine
// ---------------------------------------------------------------------------

// (rows, cols) row-major float matrix
class Mat {
	data: Float32Array;
	rows: number;
	cols: number;
	constructor(rows: number, cols: number, data?: Float32Array) {
		this.rows = rows;
		this.cols = cols;
		this.data = data ?? new Float32Array(rows * cols);
	}
	get(r: number, c: number): number {
		return this.data[r * this.cols + c];
	}
	set(r: number, c: number, v: number): void {
		this.data[r * this.cols + c] = v;
	}
	row(r: number): Float32Array {
		return this.data.subarray(r * this.cols, (r + 1) * this.cols);
	}
	slice(rStart: number, rEnd: number): Mat {
		return new Mat(
			rEnd - rStart,
			this.cols,
			this.data.slice(rStart * this.cols, rEnd * this.cols)
		);
	}
	static concat(a: Mat, b: Mat): Mat {
		if (a.rows === 0) return b;
		if (b.rows === 0) return a;
		const out = new Mat(a.rows + b.rows, a.cols);
		out.data.set(a.data, 0);
		out.data.set(b.data, a.rows * a.cols);
		return out;
	}
}

export type DiarizeProgress = (fraction: number) => void;

export class SortformerDiarizer {
	private session: OrtTypes.InferenceSession;
	private ort: typeof OrtTypes;
	private melBasis: Float32Array;

	// Streaming state
	private spkcache = new Mat(0, EMB_DIM);
	private spkcachePreds: Mat | null = null;
	private fifo = new Mat(0, EMB_DIM);
	private fifoPreds = new Mat(0, NUM_SPEAKERS);
	private meanSilEmb = new Float32Array(EMB_DIM);
	private nSilFrames = 0;

	private constructor(
		ort: typeof OrtTypes,
		session: OrtTypes.InferenceSession
	) {
		this.ort = ort;
		this.session = session;
		this.melBasis = createMelFilterbank();
	}

	static async create(
		modelBytes: Uint8Array,
		ortModule?: typeof OrtTypes
	): Promise<SortformerDiarizer> {
		const ort = ortModule ?? (await import("onnxruntime-web"));
		if (ort.env?.wasm) {
			if (!ort.env.wasm.wasmPaths) {
				const ver = ort.env.versions?.web || "1.24.1";
				ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ver}/dist/`;
			}
			// Obsidian is not crossOriginIsolated: multithreaded WASM hangs
			ort.env.wasm.numThreads = 1;
			ort.env.wasm.proxy = false;
		}
		const session = await ort.InferenceSession.create(modelBytes, {
			executionProviders: ortModule ? ["cpu"] : ["wasm"],
		});
		return new SortformerDiarizer(ort, session);
	}

	private resetState(): void {
		this.spkcache = new Mat(0, EMB_DIM);
		this.spkcachePreds = null;
		this.fifo = new Mat(0, EMB_DIM);
		this.fifoPreds = new Mat(0, NUM_SPEAKERS);
		this.meanSilEmb = new Float32Array(EMB_DIM);
		this.nSilFrames = 0;
	}

	/** Diarize a full 16 kHz mono recording into speaker segments. */
	async diarize(
		audio: Float32Array,
		onProgress?: DiarizeProgress
	): Promise<SpeakerSegment[]> {
		this.resetState();
		const { data: features, nFrames } = extractMelFeatures(
			audio,
			this.melBasis
		);

		const chunkStride = CHUNK_LEN * SUBSAMPLING;
		const feedSize = (CHUNK_LEN + RIGHT_CONTEXT) * SUBSAMPLING;
		const numChunks = Math.ceil(nFrames / chunkStride);

		const allPreds: Mat[] = [];
		for (let chunkIdx = 0; chunkIdx < numChunks; chunkIdx++) {
			const start = chunkIdx * chunkStride;
			const end = Math.min(start + feedSize, nFrames);
			const currentLen = end - start;

			// Copy (and zero-pad) the mel window into (1, feedSize, N_MELS)
			const chunkFeat = new Float32Array(feedSize * N_MELS);
			chunkFeat.set(
				features.subarray(start * N_MELS, end * N_MELS),
				0
			);

			const preds = await this.streamingUpdate(chunkFeat, currentLen);
			allPreds.push(preds);
			onProgress?.((chunkIdx + 1) / numChunks);
			// Yield so UI updates (note writes, notices) can flush
			await new Promise((resolve) => setTimeout(resolve, 0));
		}

		let full = allPreds.reduce(
			(acc, m) => Mat.concat(acc, m),
			new Mat(0, NUM_SPEAKERS)
		);
		full = medianFilter(full, CONFIG.medianWindow);
		const audioSeconds = audio.length / SAMPLE_RATE;
		return binarize(full, audioSeconds);
	}

	/** One NeMo streaming_update step. chunkFeat is (feedSize, N_MELS). */
	private async streamingUpdate(
		chunkFeat: Float32Array,
		currentLen: number
	): Promise<Mat> {
		const feedSize = (CHUNK_LEN + RIGHT_CONTEXT) * SUBSAMPLING;
		const spkcacheLen = this.spkcache.rows;
		const fifoLen = this.fifo.rows;
		const ort = this.ort;

		const feeds: Record<string, OrtTypes.Tensor> = {
			chunk: new ort.Tensor("float32", chunkFeat, [
				1,
				feedSize,
				N_MELS,
			]),
			chunk_lengths: new ort.Tensor(
				"int64",
				BigInt64Array.from([BigInt(currentLen)]),
				[1]
			),
			spkcache: new ort.Tensor(
				"float32",
				this.spkcache.data.slice(),
				[1, spkcacheLen, EMB_DIM]
			),
			spkcache_lengths: new ort.Tensor(
				"int64",
				BigInt64Array.from([BigInt(spkcacheLen)]),
				[1]
			),
			fifo: new ort.Tensor("float32", this.fifo.data.slice(), [
				1,
				fifoLen,
				EMB_DIM,
			]),
			fifo_lengths: new ort.Tensor(
				"int64",
				BigInt64Array.from([BigInt(fifoLen)]),
				[1]
			),
		};

		const outputs = await this.session.run(feeds);
		const predsTensor = outputs["spkcache_fifo_chunk_preds"];
		const embsTensor = outputs["chunk_pre_encode_embs"];
		const predsData = predsTensor.data as Float32Array;
		const embsData = embsTensor.data as Float32Array;
		const predsRows = Number(predsTensor.dims[1]);
		const embsCols = Number(embsTensor.dims[2]);

		const preds = new Mat(
			predsRows,
			NUM_SPEAKERS,
			Float32Array.from(predsData)
		);
		const validFrames = Math.ceil(currentLen / SUBSAMPLING);

		// Split predictions into cache / fifo / chunk parts
		const fifoPredsNew =
			fifoLen > 0
				? preds.slice(spkcacheLen, spkcacheLen + fifoLen)
				: new Mat(0, NUM_SPEAKERS);

		const keep = Math.min(CHUNK_LEN, validFrames);
		const chunkPreds = preds.slice(
			spkcacheLen + fifoLen,
			spkcacheLen + fifoLen + keep
		);
		const chunkEmbs = new Mat(
			keep,
			EMB_DIM,
			embsData.slice(0, keep * embsCols)
		);

		// Append chunk embeddings to FIFO
		this.fifo = Mat.concat(this.fifo, chunkEmbs);
		this.fifoPreds =
			fifoLen > 0
				? Mat.concat(fifoPredsNew, chunkPreds)
				: new Mat(
						chunkPreds.rows,
						NUM_SPEAKERS,
						chunkPreds.data.slice()
				  );

		// Move oldest FIFO frames into the speaker cache when FIFO overflows
		const fifoLenAfter = this.fifo.rows;
		if (fifoLenAfter > FIFO_LEN) {
			let popOutLen = CHUNK_LEN;
			popOutLen = Math.max(
				popOutLen,
				Math.max(0, validFrames - FIFO_LEN) + fifoLen
			);
			popOutLen = Math.min(popOutLen, fifoLenAfter);

			const popOutEmbs = this.fifo.slice(0, popOutLen);
			const popOutPreds = this.fifoPreds.slice(0, popOutLen);

			this.updateSilenceProfile(popOutEmbs, popOutPreds);

			this.fifo = this.fifo.slice(popOutLen, this.fifo.rows);
			this.fifoPreds = this.fifoPreds.slice(
				popOutLen,
				this.fifoPreds.rows
			);

			this.spkcache = Mat.concat(this.spkcache, popOutEmbs);
			if (this.spkcachePreds) {
				this.spkcachePreds = Mat.concat(
					this.spkcachePreds,
					popOutPreds
				);
			}

			if (this.spkcache.rows > SPKCACHE_LEN) {
				if (!this.spkcachePreds) {
					const initialCachePreds = preds.slice(0, spkcacheLen);
					this.spkcachePreds = Mat.concat(
						initialCachePreds,
						popOutPreds
					);
				}
				this.compressSpkcache();
			}
		}

		return chunkPreds;
	}

	private updateSilenceProfile(embs: Mat, preds: Mat): void {
		for (let t = 0; t < preds.rows; t++) {
			let sum = 0;
			for (let s = 0; s < NUM_SPEAKERS; s++) {
				sum += preds.get(t, s);
			}
			if (sum < SIL_THRESHOLD) {
				const emb = embs.row(t);
				const n = this.nSilFrames;
				for (let i = 0; i < EMB_DIM; i++) {
					this.meanSilEmb[i] =
						(this.meanSilEmb[i] * n + emb[i]) / (n + 1);
				}
				this.nSilFrames = n + 1;
			}
		}
	}

	private compressSpkcache(): void {
		if (!this.spkcachePreds) {
			return;
		}
		const cachePreds = this.spkcachePreds;
		const nFrames = this.spkcache.rows;
		const perSpk = Math.floor(SPKCACHE_LEN / NUM_SPEAKERS);
		if (perSpk <= SPKCACHE_SIL_FRAMES_PER_SPK) {
			this.spkcache = this.spkcache.slice(0, SPKCACHE_LEN);
			this.spkcachePreds = cachePreds.slice(0, SPKCACHE_LEN);
			return;
		}
		const lenPerSpk = perSpk - SPKCACHE_SIL_FRAMES_PER_SPK;
		const strongBoostPerSpk = Math.floor(lenPerSpk * STRONG_BOOST_RATE);
		const weakBoostPerSpk = Math.floor(lenPerSpk * WEAK_BOOST_RATE);
		const minPosScoresPerSpk = Math.floor(lenPerSpk * MIN_POS_SCORES_RATE);

		let scores = this.getLogPredScores(cachePreds);
		scores = this.disableLowScores(cachePreds, scores, minPosScoresPerSpk);
		scores = boostTopkScores(scores, strongBoostPerSpk, 2.0);
		scores = boostTopkScores(scores, weakBoostPerSpk, 1.0);

		// Silence placeholder rows scored +inf so they are always kept
		if (SPKCACHE_SIL_FRAMES_PER_SPK > 0) {
			const padded = new Mat(
				nFrames + SPKCACHE_SIL_FRAMES_PER_SPK,
				NUM_SPEAKERS
			);
			padded.data.fill(Number.NEGATIVE_INFINITY);
			padded.data.set(scores.data, 0);
			for (let i = nFrames; i < padded.rows; i++) {
				for (let j = 0; j < NUM_SPEAKERS; j++) {
					padded.set(i, j, Number.POSITIVE_INFINITY);
				}
			}
			scores = padded;
		}

		const { indices, isDisabled } = getTopkIndices(scores, nFrames);

		const newEmbs = new Mat(SPKCACHE_LEN, EMB_DIM);
		const newPreds = new Mat(SPKCACHE_LEN, NUM_SPEAKERS);
		for (let i = 0; i < SPKCACHE_LEN; i++) {
			if (isDisabled[i]) {
				newEmbs.row(i).set(this.meanSilEmb);
			} else if (indices[i] < this.spkcache.rows) {
				newEmbs.row(i).set(this.spkcache.row(indices[i]));
				newPreds.row(i).set(cachePreds.row(indices[i]));
			}
		}
		this.spkcache = newEmbs;
		this.spkcachePreds = newPreds;
	}

	private getLogPredScores(preds: Mat): Mat {
		const scores = new Mat(preds.rows, NUM_SPEAKERS);
		for (let t = 0; t < preds.rows; t++) {
			let log1ProbsSum = 0;
			for (let s = 0; s < NUM_SPEAKERS; s++) {
				const p = Math.max(preds.get(t, s), PRED_SCORE_THRESHOLD);
				log1ProbsSum += Math.log(
					Math.max(1 - p, PRED_SCORE_THRESHOLD)
				);
			}
			for (let s = 0; s < NUM_SPEAKERS; s++) {
				const p = Math.max(preds.get(t, s), PRED_SCORE_THRESHOLD);
				const logP = Math.log(p);
				const log1P = Math.log(Math.max(1 - p, PRED_SCORE_THRESHOLD));
				scores.set(t, s, logP - log1P + log1ProbsSum - LN_HALF);
			}
		}
		return scores;
	}

	private disableLowScores(
		preds: Mat,
		scores: Mat,
		minPosScoresPerSpk: number
	): Mat {
		const posCount = new Array(NUM_SPEAKERS).fill(0);
		for (let t = 0; t < scores.rows; t++) {
			for (let s = 0; s < NUM_SPEAKERS; s++) {
				if (scores.get(t, s) > 0) {
					posCount[s]++;
				}
			}
		}
		for (let t = 0; t < preds.rows; t++) {
			for (let s = 0; s < NUM_SPEAKERS; s++) {
				const isSpeech = preds.get(t, s) > 0.5;
				if (!isSpeech) {
					scores.set(t, s, Number.NEGATIVE_INFINITY);
				} else {
					const isPos = scores.get(t, s) > 0;
					if (!isPos && posCount[s] >= minPosScoresPerSpk) {
						scores.set(t, s, Number.NEGATIVE_INFINITY);
					}
				}
			}
		}
		return scores;
	}
}

function boostTopkScores(
	scores: Mat,
	nBoostPerSpk: number,
	scaleFactor: number
): Mat {
	for (let s = 0; s < NUM_SPEAKERS; s++) {
		const col: Array<[number, number]> = [];
		for (let t = 0; t < scores.rows; t++) {
			col.push([t, scores.get(t, s)]);
		}
		col.sort((a, b) => b[1] - a[1]);
		const n = Math.min(nBoostPerSpk, col.length);
		for (let i = 0; i < n; i++) {
			const t = col[i][0];
			if (scores.get(t, s) !== Number.NEGATIVE_INFINITY) {
				scores.set(t, s, scores.get(t, s) - scaleFactor * LN_HALF);
			}
		}
	}
	return scores;
}

function getTopkIndices(
	scores: Mat,
	nFramesNoSil: number
): { indices: number[]; isDisabled: boolean[] } {
	const nFrames = scores.rows;
	// Flatten as (speaker, time): flat = s * nFrames + t
	const flat: Array<[number, number]> = [];
	for (let s = 0; s < NUM_SPEAKERS; s++) {
		for (let t = 0; t < nFrames; t++) {
			flat.push([s * nFrames + t, scores.get(t, s)]);
		}
	}
	flat.sort((a, b) => b[1] - a[1]);

	const topkFlat = flat
		.slice(0, SPKCACHE_LEN)
		.map(([idx, score]) =>
			score === Number.NEGATIVE_INFINITY ? MAX_INDEX : idx
		);
	topkFlat.sort((a, b) => a - b);

	const isDisabled = new Array(SPKCACHE_LEN).fill(false);
	const indices = new Array(SPKCACHE_LEN).fill(0);
	for (let i = 0; i < topkFlat.length; i++) {
		const flatIdx = topkFlat[i];
		if (flatIdx === MAX_INDEX) {
			isDisabled[i] = true;
		} else {
			const frameIdx = flatIdx % nFrames;
			if (frameIdx >= nFramesNoSil) {
				isDisabled[i] = true;
			} else {
				indices[i] = frameIdx;
			}
		}
	}
	return { indices, isDisabled };
}

function medianFilter(preds: Mat, window: number): Mat {
	if (window <= 1) {
		return preds;
	}
	const half = Math.floor(window / 2);
	const out = new Mat(preds.rows, NUM_SPEAKERS, preds.data.slice());
	for (let s = 0; s < NUM_SPEAKERS; s++) {
		for (let t = 0; t < preds.rows; t++) {
			const start = Math.max(0, t - half);
			const end = Math.min(preds.rows, t + half + 1);
			const values: number[] = [];
			for (let i = start; i < end; i++) {
				values.push(preds.get(i, s));
			}
			values.sort((a, b) => a - b);
			out.set(t, s, values[Math.floor(values.length / 2)]);
		}
	}
	return out;
}

function binarize(preds: Mat, audioSeconds: number): SpeakerSegment[] {
	const segments: SpeakerSegment[] = [];
	const numFrames = preds.rows;

	for (let spk = 0; spk < NUM_SPEAKERS; spk++) {
		let inSeg = false;
		let segStart = 0;
		const temp: SpeakerSegment[] = [];

		const pushSegment = (startFrame: number, endFrame: number) => {
			const start = Math.max(
				0,
				startFrame * FRAME_DURATION - CONFIG.padOnset
			);
			const end = endFrame * FRAME_DURATION + CONFIG.padOffset;
			if (end - start >= CONFIG.minDurationOn) {
				temp.push({ start, end, speaker: spk });
			}
		};

		for (let t = 0; t < numFrames; t++) {
			const p = preds.get(t, spk);
			if (p >= CONFIG.onset && !inSeg) {
				inSeg = true;
				segStart = t;
			} else if (p < CONFIG.offset && inSeg) {
				inSeg = false;
				pushSegment(segStart, t);
			}
		}
		if (inSeg) {
			pushSegment(segStart, numFrames);
		}

		// Merge segments separated by gaps shorter than minDurationOff
		const merged: SpeakerSegment[] = [];
		for (const seg of temp) {
			const last = merged[merged.length - 1];
			if (last && seg.start - last.end < CONFIG.minDurationOff) {
				last.end = Math.max(last.end, seg.end);
			} else {
				merged.push(seg);
			}
		}
		for (const seg of merged) {
			seg.end = Math.min(seg.end, audioSeconds);
		}
		segments.push(...merged.filter((s) => s.end > s.start));
	}

	segments.sort((a, b) => a.start - b.start);
	return segments;
}
