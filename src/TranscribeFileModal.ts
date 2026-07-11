import Transcriber from "main";
import { Modal, Notice, Setting, TFile, normalizePath } from "obsidian";
import { getBaseFileName } from "./utils";

// Obsidian disallows these characters in file names / wiki links
function sanitizeFileName(name: string): string {
	return name.replace(/[\\/:*?"<>|#^[\]]/g, "-").trim();
}

async function ensureFolder(plugin: Transcriber, folder: string): Promise<void> {
	if (!folder) {
		return;
	}
	if (!(await plugin.app.vault.adapter.exists(folder))) {
		await plugin.app.vault.adapter.mkdir(folder);
	}
}

async function uniquePath(
	plugin: Transcriber,
	folder: string,
	baseName: string,
	extension: string
): Promise<string> {
	for (let attempt = 0; ; attempt++) {
		const suffix = attempt === 0 ? "" : ` ${attempt}`;
		const candidate = normalizePath(
			`${folder ? folder + "/" : ""}${baseName}${suffix}.${extension}`
		);
		if (!(await plugin.app.vault.adapter.exists(candidate))) {
			return candidate;
		}
	}
}

// Formats Obsidian's Electron can actually decode and play. Notably absent:
// m4a/aac — Electron ships without licensed codecs, so AAC files neither play
// in notes nor decode for transcription, even though Obsidian shows them.
const SAFE_AUDIO_EXTENSIONS = new Set([
	"mp3",
	"wav",
	"ogg",
	"oga",
	"opus",
	"flac",
	"webm",
]);

// Re-encodes audio to MP3, which plays everywhere (desktop Electron, iOS,
// Android). Desktop only; requires ffmpeg on the PATH.
async function convertToMp3(
	data: ArrayBuffer,
	extension: string
): Promise<ArrayBuffer> {
	// eslint-disable-next-line @typescript-eslint/no-var-requires
	const { execFile } = require("child_process");
	// eslint-disable-next-line @typescript-eslint/no-var-requires
	const fs = require("fs");
	// eslint-disable-next-line @typescript-eslint/no-var-requires
	const os = require("os");
	// eslint-disable-next-line @typescript-eslint/no-var-requires
	const nodePath = require("path");

	const tmpDir = os.tmpdir();
	const stamp = Date.now();
	const inputPath = nodePath.join(tmpDir, `transcriber-in-${stamp}.${extension}`);
	const outputPath = nodePath.join(tmpDir, `transcriber-out-${stamp}.mp3`);

	const runFfmpeg = (args: string[]) =>
		new Promise<void>((resolve, reject) => {
			execFile("ffmpeg", args, (err: Error | null) =>
				err ? reject(err) : resolve()
			);
		});

	try {
		fs.writeFileSync(inputPath, Buffer.from(data));
		await runFfmpeg([
			"-y",
			"-i",
			inputPath,
			"-c:a",
			"libmp3lame",
			"-q:a",
			"4",
			outputPath,
		]);
		const output = fs.readFileSync(outputPath);
		return output.buffer.slice(
			output.byteOffset,
			output.byteOffset + output.byteLength
		);
	} finally {
		try {
			fs.unlinkSync(inputPath);
		} catch {
			// already gone
		}
		try {
			fs.unlinkSync(outputPath);
		} catch {
			// never created
		}
	}
}

// Resolves the on-disk path of a picked File and deletes it. Only possible on
// desktop (Electron); returns false on mobile or when the path is unavailable.
function tryDeleteOriginal(file: File): boolean {
	try {
		// eslint-disable-next-line @typescript-eslint/no-var-requires
		const electron = require("electron");
		const filePath: string | undefined =
			electron?.webUtils?.getPathForFile?.(file) ??
			(file as unknown as { path?: string }).path;
		if (!filePath) {
			return false;
		}
		// eslint-disable-next-line @typescript-eslint/no-var-requires
		require("fs").unlinkSync(filePath);
		return true;
	} catch (err) {
		console.warn("Could not delete original audio file:", err);
		return false;
	}
}

// Copies the picked file into the vault (recordings folder) and, if enabled,
// deletes the original so the selection behaves like a move.
async function importAudioFile(
	plugin: Transcriber,
	file: File
): Promise<{ path: string; data: ArrayBuffer; moved: boolean }> {
	let data = await file.arrayBuffer();
	const folder = normalizePath(plugin.settings.audioFolder || "");
	const cleanFolder = folder === "/" ? "" : folder;
	let extension = (
		file.name.includes(".")
			? file.name.substring(file.name.lastIndexOf(".") + 1)
			: "webm"
	).toLowerCase();
	const baseName =
		sanitizeFileName(getBaseFileName(file.name)) || "recording";

	if (!SAFE_AUDIO_EXTENSIONS.has(extension)) {
		try {
			data = await convertToMp3(data, extension);
			extension = "mp3";
		} catch (err) {
			console.warn(
				"Could not convert audio to mp3, importing as-is:",
				err
			);
			new Notice(
				`Obsidian cannot play .${extension} files and ffmpeg conversion failed — importing as-is. Playback and transcription may not work.`,
				8000
			);
		}
	}

	await ensureFolder(plugin, cleanFolder);
	const audioPath = await uniquePath(
		plugin,
		cleanFolder,
		baseName,
		extension
	);
	await plugin.app.vault.createBinary(audioPath, data);

	const moved = plugin.settings.deleteOldFile
		? tryDeleteOriginal(file)
		: false;
	return { path: audioPath, data, moved };
}

export class TranscribeFileModal extends Modal {
	private plugin: Transcriber;
	private imported: { path: string; data: ArrayBuffer } | null = null;
	private noteName = "";
	private noteNameInputEl: HTMLInputElement | null = null;
	private fileLabelEl: HTMLElement | null = null;

	constructor(plugin: Transcriber) {
		super(plugin.app);
		this.plugin = plugin;
	}

	onOpen(): void {
		const { contentEl } = this;
		contentEl.empty();
		contentEl.createEl("h2", { text: "Transcribe audio file" });

		const fileInput = contentEl.createEl("input", {
			type: "file",
			attr: { accept: "audio/*,video/*" },
		});
		fileInput.addClass("transcriber-hidden-file-input");
		fileInput.onchange = async () => {
			const files = fileInput.files;
			if (!files || files.length === 0) {
				return;
			}
			const file = files[0];
			this.fileLabelEl?.setText(`Importing ${file.name}…`);
			try {
				const result = await importAudioFile(this.plugin, file);
				this.imported = result;
				this.fileLabelEl?.setText(
					result.moved
						? `Copied into vault (original deleted): ${result.path}`
						: `Copied into vault: ${result.path}`
				);
				if (!this.noteName) {
					this.noteName = sanitizeFileName(
						getBaseFileName(file.name)
					);
					if (this.noteNameInputEl) {
						this.noteNameInputEl.value = this.noteName;
					}
				}
			} catch (err) {
				console.error("Audio import failed:", err);
				const message =
					err instanceof Error ? err.message : String(err);
				this.fileLabelEl?.setText(`Import failed: ${message}`);
				new Notice(`Could not import audio: ${message}`, 8000);
			}
		};

		const fileSetting = new Setting(contentEl)
			.setName("Audio file")
			.setDesc(
				"Pick an audio file — it is imported into your vault right away"
			)
			.addButton((button) =>
				button
					.setButtonText("Select file")
					.onClick(() => fileInput.click())
			);
		this.fileLabelEl = fileSetting.descEl.createDiv({
			cls: "transcriber-selected-file",
			text: "No file selected",
		});

		new Setting(contentEl)
			.setName("Note name")
			.setDesc("Name of the note that will hold the transcription")
			.addText((text) => {
				this.noteNameInputEl = text.inputEl;
				text.setPlaceholder("My voice memo").onChange((value) => {
					this.noteName = value;
				});
			});

		new Setting(contentEl).addButton((button) =>
			button
				.setButtonText("Transcribe")
				.setCta()
				.onClick(() => this.submit())
		);
	}

	onClose(): void {
		this.contentEl.empty();
	}

	private async submit(): Promise<void> {
		if (!this.imported) {
			new Notice("Please select an audio file first.");
			return;
		}
		const noteName = sanitizeFileName(
			this.noteName || getBaseFileName(this.imported.path)
		);
		if (!noteName) {
			new Notice("Please enter a note name.");
			return;
		}
		this.close();
		await runTranscriptionFlow(
			this.plugin,
			this.imported.path,
			this.imported.data,
			noteName
		);
	}
}

export async function runTranscriptionFlow(
	plugin: Transcriber,
	audioPath: string,
	audioData: ArrayBuffer,
	noteName: string
): Promise<void> {
	const { vault, workspace } = plugin.app;
	const settings = plugin.settings;

	// Create the note with the audio link at the top, then open it
	const noteFolder = normalizePath(settings.notesFolder || "");
	const cleanNoteFolder = noteFolder === "/" ? "" : noteFolder;
	await ensureFolder(plugin, cleanNoteFolder);
	const notePath = await uniquePath(plugin, cleanNoteFolder, noteName, "md");
	const note = await vault.create(
		notePath,
		`![[${audioPath}]]\n\n> [!info] Parakeet\n> Starting…\n`
	);
	await workspace.openLinkText(note.path, "", true);

	// The note is the live status display while transcription runs: a status
	// callout plus the partial transcript, rewritten (throttled) on every
	// update and replaced with just the transcript at the end.
	let statusLine = "Starting…";
	let partialText = "";
	let finished = false;
	const startedAt = Date.now();
	let statusChangedAt = Date.now();

	const render = (): string => {
		const header = `![[${audioPath}]]\n\n`;
		if (finished) {
			return `${header}${partialText}\n`;
		}
		const now = new Date().toLocaleTimeString();
		const elapsed = Math.round((Date.now() - startedAt) / 1000);
		const sinceChange = Math.round((Date.now() - statusChangedAt) / 1000);
		const stalled =
			sinceChange > 90
				? `\n> ⚠️ No progress for ${sinceChange}s — possibly stalled. Open the console (Ctrl+Shift+I) and look for errors or the last \`[Transcriber]\` log line.`
				: "";
		const status = `> [!info] Parakeet — ${now} (running ${elapsed}s)\n> ${statusLine}${stalled}\n`;
		const body = partialText ? `\n${partialText}\n` : "";
		return `${header}${status}${body}`;
	};

	const writeNote = async () => {
		const current = vault.getAbstractFileByPath(note.path);
		if (current instanceof TFile) {
			await vault.process(current, () => render());
		}
	};

	// Throttle disk writes: at most one per second, but never drop the
	// latest state — a trailing write picks it up.
	let lastWrite = 0;
	let pending: number | null = null;
	const scheduleWrite = () => {
		const now = Date.now();
		if (now - lastWrite >= 1000) {
			lastWrite = now;
			void writeNote();
		} else if (pending === null) {
			pending = window.setTimeout(() => {
				pending = null;
				lastWrite = Date.now();
				void writeNote();
			}, 1000 - (now - lastWrite));
		}
	};

	// Stall watchdog: normal note updates happen on real progress events;
	// this only writes when progress has been silent long enough to warrant
	// the stall warning. Anything more frequent restarts the embedded audio
	// player for no benefit.
	const heartbeat = window.setInterval(() => {
		if (!finished && Date.now() - statusChangedAt > 90000) {
			void writeNote();
		}
	}, 30000);

	const notice = new Notice("Parakeet: preparing…", 0);
	try {
		const text = await plugin.parakeet.transcribe(
			audioData,
			(message) => {
				statusLine = message;
				statusChangedAt = Date.now();
				notice.setMessage(`Parakeet: ${message}`);
				scheduleWrite();
			},
			(partial) => {
				partialText = partial;
				scheduleWrite();
			}
		);
		finished = true;
		partialText = text || "*No speech detected.*";
		if (pending !== null) {
			window.clearTimeout(pending);
			pending = null;
		}
		await writeNote();
		notice.setMessage("Parakeet: transcription complete.");
		window.setTimeout(() => notice.hide(), 3000);
	} catch (err) {
		console.error("Parakeet transcription failed:", err);
		const message = err instanceof Error ? err.message : String(err);
		finished = true;
		partialText = `${
			partialText ? partialText + "\n\n" : ""
		}> [!error] Transcription failed\n> ${message}`;
		if (pending !== null) {
			window.clearTimeout(pending);
			pending = null;
		}
		await writeNote();
		notice.hide();
		new Notice(`Transcription failed: ${message}`, 8000);
	} finally {
		window.clearInterval(heartbeat);
	}
}
