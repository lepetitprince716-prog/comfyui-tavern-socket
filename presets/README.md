# Built-In Multi-Architecture Starter Presets

When `ComfyUI/input/tavern_presets/` is empty, `ComfyUI-TavernSocket` automatically serves these 9 starter workflow blueprints covering Anima, SDXL Illustrious (`eps`), NoobAI (`v-pred` + ZSNR), Pony V6, MOSS-Image (`int8`), Krea-2 Turbo, Qwen-Image 2.1, and Flux.1 FP8.

- Pair with **Model Override** in `ST-TavernDirector` to swap any local Checkpoint or UNET weight within the same architecture family without editing JSON files.
- To customize or curate your own list, drop `.png` or API `.json` files (plus optional `<stem>.prefix.txt`) into `ComfyUI/input/tavern_presets/`.
