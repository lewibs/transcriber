import Transcriber from "main";
import { App, PluginSettingTab, Setting } from "obsidian";
import { SettingsManager } from "./SettingsManager";

export class SettingsTab extends PluginSettingTab {
	private plugin: Transcriber;
	private settingsManager: SettingsManager;

	constructor(app: App, plugin: Transcriber) {
		super(app, plugin);
		this.plugin = plugin;
		this.settingsManager = plugin.settingsManager;
	}

	display(): void {
		const { containerEl } = this;
		containerEl.empty();

		containerEl.createEl("p", {
			text: "Transcription runs NVIDIA Parakeet fully on this device — no API key, no cost, audio never leaves your machine. The model (~700 MB) downloads once on first use and is cached.",
			cls: "setting-item-description",
		});

		new Setting(containerEl)
			.setName("Model")
			.setDesc("v3 is multilingual (25 languages), v2 is English-only.")
			.addDropdown((dropdown) =>
				dropdown
					.addOption("parakeet-tdt-0.6b-v3", "Parakeet TDT 0.6B v3")
					.addOption("parakeet-tdt-0.6b-v2", "Parakeet TDT 0.6B v2")
					.setValue(this.plugin.settings.localModel)
					.onChange(async (value) => {
						this.plugin.settings.localModel = value;
						await this.settingsManager.saveSettings(
							this.plugin.settings
						);
					})
			);

		new Setting(containerEl)
			.setName("Backend")
			.setDesc(
				"GPU (default) uses your graphics card when one is available and silently falls back to CPU when not. Set CPU to never attempt the GPU."
			)
			.addDropdown((dropdown) =>
				dropdown
					.addOption("webgpu", "GPU if available (WebGPU)")
					.addOption("wasm", "CPU only (WASM)")
					.setValue(this.plugin.settings.localBackend)
					.onChange(async (value) => {
						this.plugin.settings.localBackend =
							value === "webgpu" ? "webgpu" : "wasm";
						await this.settingsManager.saveSettings(
							this.plugin.settings
						);
					})
			);

		new Setting(containerEl)
			.setName("Speaker labels")
			.setDesc(
				"Detect who is speaking (up to 4 speakers) and format the transcript as 'Speaker 1 / Speaker 2' turns. Uses a second on-device model (~470 MB, downloaded once) and roughly doubles processing time."
			)
			.addToggle((toggle) =>
				toggle
					.setValue(this.plugin.settings.speakerLabels)
					.onChange(async (value) => {
						this.plugin.settings.speakerLabels = value;
						await this.settingsManager.saveSettings(
							this.plugin.settings
						);
					})
			);

		new Setting(containerEl)
			.setName("Delete old file")
			.setDesc(
				"After copying a selected audio file into the vault, delete the original from its old location (desktop only). Off: the original stays where it was."
			)
			.addToggle((toggle) =>
				toggle
					.setValue(this.plugin.settings.deleteOldFile)
					.onChange(async (value) => {
						this.plugin.settings.deleteOldFile = value;
						await this.settingsManager.saveSettings(
							this.plugin.settings
						);
					})
			);

		new Setting(containerEl)
			.setName("Audio folder")
			.setDesc(
				"Vault folder where imported audio files are stored. Empty = vault root."
			)
			.addText((text) =>
				text
					.setPlaceholder("Example: assets/audio")
					.setValue(this.plugin.settings.audioFolder)
					.onChange(async (value) => {
						this.plugin.settings.audioFolder = value;
						await this.settingsManager.saveSettings(
							this.plugin.settings
						);
					})
			);

		new Setting(containerEl)
			.setName("Notes folder")
			.setDesc(
				"Vault folder where transcription notes are created. Empty = vault root."
			)
			.addText((text) =>
				text
					.setPlaceholder("Example: transcripts")
					.setValue(this.plugin.settings.notesFolder)
					.onChange(async (value) => {
						this.plugin.settings.notesFolder = value;
						await this.settingsManager.saveSettings(
							this.plugin.settings
						);
					})
			);
	}
}
