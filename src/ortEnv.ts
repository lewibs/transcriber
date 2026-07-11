// Central ONNX Runtime WASM configuration for the Obsidian environment.
//
// WASM always runs single-threaded here: Obsidian's Electron is not
// cross-origin isolated, and even with --enable-features=SharedArrayBuffer
// (which makes SAB worker-transferable) the emscripten pthread pool never
// finishes starting — sessions hang forever at creation. Speed comes from
// the WebGPU backend instead (requires --enable-unsafe-webgpu
// --enable-features=Vulkan launch flags on Linux).
import * as ort from "onnxruntime-web";

let configured = false;

export async function configureOrt(): Promise<number> {
	if (!configured) {
		configured = true;
		ort.env.wasm.numThreads = 1;
		ort.env.wasm.proxy = false;
		if (!ort.env.wasm.wasmPaths) {
			const ver = ort.env.versions?.web || "1.24.1";
			ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ver}/dist/`;
		}
	}
	return 1;
}
