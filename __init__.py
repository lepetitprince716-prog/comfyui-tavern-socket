"""ComfyUI-TavernSocket: Zero-daemon SillyTavern socket mounted on ComfyUI's own HTTP server."""
from __future__ import annotations
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

try:
    from server import PromptServer  # type: ignore[import-not-found]
except ImportError:
    PromptServer = None

if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    from .routes import register_tavern_routes
    register_tavern_routes(PromptServer.instance)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
