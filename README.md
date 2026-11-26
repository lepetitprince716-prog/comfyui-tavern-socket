# ComfyUI-TavernSocket

**English** | **[简体中文](README.zh-CN.md)**

A **zero-daemon, zero-frontend-JS, zero-extra-pip** custom node that mounts a SillyTavern-compatible `/tavern/*` socket directly onto ComfyUI's built-in `aiohttp` server.

Pair with **[ST-TavernDirector](https://github.com/lepetitprince716-prog/st-tavern-director)** for one-click roleplay illustration, drift-free 3-layer character state, searchable 800+ LoRA routing, and inline director controls—or use standalone with vanilla SillyTavern's built-in ComfyUI image generation.

## Why TavernSocket?

 connecting vanilla SillyTavern to modern ComfyUI workflows typically breaks in three ways:
1. **Mixed Checkpoint / UNet dropdowns** (`UNETLoader` Flux/Anima weights crash standard `CheckpointLoaderSimple` templates with `value_not_in_list`).
2. **Hardcoded custom nodes & `512×512` resolution overrides** that ruin high-resolution Illustrious / SDXL / Flux / Anima aspect ratios.
3. **High-maintenance bridge daemons** requiring separate Python/Node processes, SQLite databases, or fragile ComfyUI frontend scripts.

`ComfyUI-TavernSocket` eliminates all three in ~400 lines of pure standard-library + ComfyUI-native Python:

- **Live Canvas (`00_Live_Canvas.preset`)**: Automatically binds SillyTavern renders to your latest successful manual ComfyUI canvas workflow (`prompt[0]` monotonic execution order, dual anti-self-pollution markers, persisted across restarts).
- **9 Built-In Multi-Architecture Starter Presets + Custom Drop-In `.png`/`.json` Presets**: Ships ready-to-use templates in `presets/` for **Anima (Fast Turbo & HD)**, **SDXL Illustrious (`eps`)**, **NoobAI (`v-pred` + ZSNR)**, **Pony V6**, **MOSS-Image (Int8)**, **Krea-2 Turbo**, **Qwen-Image 2.1**, and **Flux.1 Dev FP8** (each with tailored `<stem>.prefix.txt` quality/medium headers where needed). Drop your own `.png` or API `.json` into `ComfyUI/input/tavern_presets/` anytime to customize.
- **Safe On-the-Fly Checkpoint / UNET Override (`model_override`)**: Exposes all installed `checkpoints` and `diffusion_models` via `/tavern/models/object_info` so `ST-TavernDirector` can swap model weights within the same architecture family directly from SillyTavern—with strict loader-type validation (`ckpt` vs `unet`) so mismatched architectures fail closed instead of rendering noise.
- **Preset-Safe Resolution & Landscape Auto-Flip**: Preserves each preset's native latent dimensions (`EmptyLatentImage`, `EmptySD3LatentImage`, `EmptyFlux2LatentImage`) instead of letting SillyTavern crush renders to `512×512`, and automatically flips pixel area to `16:9` when rendering empty chat backgrounds (`resolution_mode: "landscape"`).
- **Pure Structural Dynamic LoRA Chaining**: Inspects the actual graph topology—inserting `LoraLoader` iff rooted at `CheckpointLoaderSimple` with active CLIP strength, and `LoraLoaderModelOnly` for `UNETLoader` / `CLIPLoader` / `BasicGuider` / Flux / Anima graphs—verified by `assert_consistent` without touching downstream `FaceDetailer` or upscaler branches.
- **Zero-CORS LoRA Catalog & Reference Face Pinning (`ref.png`)**: Serves filtered `.safetensors`/`.pt`/`.ckpt` LoRA catalogs (with optional `.civitai.info` trigger words) over SillyTavern's native `/api/sd/comfy/vaes` tunnel, and validates/re-encodes pinned reference faces (`<= 15 MB`, `<= 16 MP` PIL verification) atomically to `ComfyUI/input/tavern_chars/<sha8>/ref.png`.
- **Safe `/interrupt` & LAN Token Auth**: Loopback (`127.0.0.1` / `::1`) works with zero config; LAN requests require `/tavern/t/<token>` (auto-generated in `ComfyUI/user/tavern_socket/token.txt`). `/tavern/interrupt` cancels only prompts submitted by TavernSocket, never killing your manual ComfyUI renders.

## Installation

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lepetitprince716-prog/comfyui-tavern-socket.git
```

No `pip install` step is needed (uses ComfyUI's built-in `aiohttp` and `Pillow`).

### Connecting SillyTavern

- **Recommended (1-Click with ST-TavernDirector)**: Install `https://github.com/lepetitprince716-prog/st-tavern-director` in SillyTavern's Extension installer and click **⚡ One-Click Bind & Sync LoRAs**.
- **Same-Machine URL**: `http://127.0.0.1:8188/tavern`
- **LAN URL**: Visit `http://127.0.0.1:8188/tavern/setup` on the ComfyUI host to copy `/tavern/t/<token>`, then use `http://<LAN-IP>:8188/tavern/t/<token>`.

## Explicit Workflow Slots (Optional)

Most KSampler / SamplerCustomAdvanced / CFGGuider / DualCFGGuider / BasicGuider workflows work with **zero extra nodes**. For complex multi-branch graphs or IPAdapter / Redux / ReferenceLatent face locking, drop these optional nodes from the `tavern` category:

- `TavernPromptSlot` / `TavernNegativeSlot` (`append_after_prefix` or `replace`)
- `TavernAvatarSlot` (automatically loads `input/tavern_chars/<sha8>/ref.png` when pinned, else `avatar.png`, else `fallback_image` during manual runs)

## Optional Cloud Adapter (`cloud-civitai-worker/`)

`cloud-civitai-worker/` provides a lightweight Cloudflare Worker (`<= 150` LOC) exposing the exact same `/tavern/t/<token>/*` protocol backed by Civitai Orchestration v2 (`civitai.red`), complete with `whatif=true` `MAX_BUZZ_PER_IMAGE` budget caps, AIR `loras` mapping, and 1-hour Edge Cache API image retention. Copy `wrangler.toml.example` to `wrangler.toml`, set `CIVITAI_API_TOKEN` and `TAVERN_WORKER_TOKEN` secrets, and deploy with `npx wrangler deploy`.

## Testing

```bash
./check
```

## License

Apache-2.0
