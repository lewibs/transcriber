import { Plugin } from "obsidian";
import { SettingsTab } from "src/SettingsTab";
import { SettingsManager, TranscriberSettings } from "src/SettingsManager";
import { ParakeetTranscriber } from "src/ParakeetTranscriber";
import { TranscribeFileModal } from "src/TranscribeFileModal";

export default class Transcriber extends Plugin {
	settings: TranscriberSettings;
	settingsManager: SettingsManager;
	parakeet: ParakeetTranscriber;

	async onload() {
		this.settingsManager = new SettingsManager(this);
		this.settings = await this.settingsManager.loadSettings();

		this.addRibbonIcon("file-audio", "Transcribe audio file", () => {
			new TranscribeFileModal(this).open();
		});

		this.addSettingTab(new SettingsTab(this.app, this));

		this.parakeet = new ParakeetTranscriber(this);

		this.addCommand({
			id: "transcribe-audio-file",
			name: "Transcribe audio file (local Parakeet)",
			callback: () => {
				new TranscribeFileModal(this).open();
			},
		});
	}

	onunload() {}
}
