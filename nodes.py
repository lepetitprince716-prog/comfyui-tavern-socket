"""Explicit slot and bridge schema nodes for ComfyUI-TavernSocket."""
from __future__ import annotations
from typing import Any

_ML, _MODES = {"multiline": True, "default": ""}, (["append_after_prefix", "replace"], {"default": "append_after_prefix"})

def _merge_text(prefix: str, injected: str, mode: str) -> str:
    inj, pre = (injected or "").strip(), (prefix or "").strip().rstrip(",")
    return pre if not inj else (inj if (mode == "replace" or not pre) else f"{pre}, {inj}")

class TavernSocketBridge:
    CATEGORY, RETURN_TYPES, FUNCTION = "tavern", ("STRING",), "execute"
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"prompt": ("STRING", _ML), "negative_prompt": ("STRING", _ML), "preset": ("STRING", {"default": "00_Live_Canvas.preset"}), "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}), "width": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 16}), "height": ("INT", {"default": 1216, "min": 64, "max": 4096, "step": 16})}, "optional": {"char_avatar": ("STRING", {"default": ""}), "user_avatar": ("STRING", {"default": ""}), "char_key": ("STRING", {"default": ""}), "extra_loras": ("STRING", {"default": "[]"}), "model_override": ("STRING", {"default": ""}), "prompt_mode": _MODES, "resolution_mode": (["preset", "landscape", "st_override"], {"default": "preset"})}}
    def execute(self, **_: Any) -> tuple[str]: return ("TavernSocketBridge is intercepted by /tavern/prompt.",)

class TavernPinRef:
    CATEGORY, RETURN_TYPES, FUNCTION = "tavern", ("STRING",), "execute"
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"ref_image": ("STRING", {"default": ""})}, "optional": {"char_key": ("STRING", {"default": ""}), "char_avatar": ("STRING", {"default": ""})}}
    def execute(self, **_: Any) -> tuple[str]: return ("TavernPinRef is handled by /tavern/prompt.",)

class _BaseTextSlot:
    CATEGORY, RETURN_TYPES, FUNCTION, FIELD = "tavern", ("STRING",), "execute", "tavern_prompt"
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"prefix": ("STRING", _ML), "mode": _MODES}, "optional": {cls.FIELD: ("STRING", _ML)}}
    def execute(self, prefix: str = "", mode: str = "append_after_prefix", **kw: str) -> tuple[str]: return (_merge_text(prefix, kw.get(self.FIELD, ""), mode),)

class TavernPromptSlot(_BaseTextSlot): FIELD = "tavern_prompt"
class TavernNegativeSlot(_BaseTextSlot): FIELD = "tavern_negative"

class TavernAvatarSlot:
    CATEGORY, RETURN_TYPES, FUNCTION = "tavern", ("IMAGE", "MASK"), "execute"
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"fallback_image": ("STRING", {"default": "example.png"})}, "optional": {"bound_image": ("STRING", {"default": ""})}}
    def execute(self, fallback_image: str = "example.png", bound_image: str = "") -> Any:
        import nodes as comfy_nodes  # type: ignore[import-not-found]
        return comfy_nodes.LoadImage().load_image((bound_image or "").strip() or fallback_image)

NODE_CLASS_MAPPINGS = {"TavernSocketBridge": TavernSocketBridge, "TavernPinRef": TavernPinRef, "TavernPromptSlot": TavernPromptSlot, "TavernNegativeSlot": TavernNegativeSlot, "TavernAvatarSlot": TavernAvatarSlot}
NODE_DISPLAY_NAME_MAPPINGS = {k: k for k in NODE_CLASS_MAPPINGS}
