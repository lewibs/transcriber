import { Plugin } from "obsidian";

export interface TranscriberSettings {
	audioFolder: string;
	notesFolder: string;
	localModel: string;
	localBackend: "wasm" | "webgpu";
	deleteOldFile: boolean;
	speakerLabels: boolean;
}

export const DEFAULT_SETTINGS: TranscriberSettings = {
	audioFolder: "",
	notesFolder: "",
	localModel: "parakeet-tdt-0.6b-v3",
	localBackend: "webgpu",
	deleteOldFile: false,
	speakerLabels: true,
};

export class SettingsManager {
	private plugin: Plugin;

	constructor(plugin: Plugin) {
		this.plugin = plugin;
	}

	async loadSettings(): Promise<TranscriberSettings> {
		return Object.assign(
			{},
			DEFAULT_SETTINGS,
			await this.plugin.loadData()
		);
	}

	async saveSettings(settings: TranscriberSettings): Promise<void> {
		await this.plugin.saveData(settings);
	}
}
