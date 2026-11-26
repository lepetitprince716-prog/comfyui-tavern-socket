"""Async aiohttp /tavern/* endpoints for ComfyUI-TavernSocket (zero blocking HTTP)."""
from __future__ import annotations
import asyncio, base64, hashlib, hmac, io, json, os, re, secrets, uuid
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable
import aiohttp
from aiohttp import web
from PIL import Image
from .binder import BindError, bind_workflow, select_live_canvas_graph

LIVE_PRESET, VALID_LORA_EXTS = "00_Live_Canvas.preset", {".safetensors", ".pt", ".ckpt"}
MAX_B64_CHARS, MAX_PIXELS = 20_971_520, 16_777_216
CHAR_KEY_RE, PIN_SUBFOLDER_RE = re.compile(r"^[0-9a-f]{8}$"), re.compile(r"^tavern_chars/[0-9a-f]{8}$")
AI4_SHA256 = "019003a4430866daa5834f00efb9abbb996cac4f0111feff1ef50f5db3d7ebae"

def _decode_and_sanitize_png(b64_str: str, min_side: int = 64) -> tuple[bytes, str]:
    raw_b64 = (b64_str.split(",", 1)[1] if b64_str.startswith("data:") and "," in b64_str else b64_str).strip()
    if not raw_b64 or len(raw_b64) > MAX_B64_CHARS: raise BindError("参考图大小超出限制（最大允许 15 MB）或为空")
    try: raw_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc: raise BindError("图片 Base64 编码无效") from exc
    if hashlib.sha256(raw_bytes).hexdigest() == AI4_SHA256: raise BindError("检测到默认占位头像，已跳过")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as p: p.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            w, h = img.size
            if w < min_side or h < min_side or w > 4096 or h > 4096 or (w * h) > MAX_PIXELS: raise BindError(f"图片尺寸不在安全范围内（{w}x{h}）")
            clean, buf = img.convert("RGBA" if "A" in img.getbands() else "RGB"), io.BytesIO(); clean.save(buf, format="PNG")
            return buf.getvalue(), hashlib.sha256(f"{clean.mode}:{w}x{h}:".encode() + clean.tobytes()).hexdigest()[:8]
    except BindError: raise
    except Exception as exc: raise BindError("图片解码校验失败") from exc

def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True); tmp = dest.parent / f"{dest.name}.{secrets.token_hex(4)}.tmp"
    with open(tmp, "wb") as fh: fh.write(data); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, dest)

class TavernSocketState:
    def __init__(self, loopback_url: str | Callable[[], str], input_dir: Path, user_dir: Path, get_loras: Callable[[], list[str]], get_vaes: Callable[[], list[str]], lora_roots: Callable[[], list[Path]] | None = None, get_models: Callable[[], list[str]] | None = None, bundled_dir: Path | None = None) -> None:
        self._loopback, self.input_dir, self.state_dir = loopback_url, input_dir, user_dir / "tavern_socket"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.get_loras, self.get_vaes, self.lora_roots = get_loras, get_vaes, (lora_roots or (lambda: []))
        self.get_models, self.bundled_dir = (get_models or (lambda: [])), (bundled_dir or (Path(__file__).resolve().parent / "presets"))
        self.token, self.submitted_ids, self.pin_records = self._load_token(), deque(maxlen=256), OrderedDict()
        self.sha_locks, self.trigger_cache = {}, {}
    @property
    def loopback_url(self) -> str: return (self._loopback() if callable(self._loopback) else self._loopback).rstrip("/")
    def _load_token(self) -> str:
        if env_tok := os.environ.get("TAVERN_SOCKET_TOKEN", "").strip(): return env_tok
        if (tok_file := self.state_dir / "token.txt").is_file() and (saved := tok_file.read_text(encoding="utf-8").strip()): return saved
        fresh = secrets.token_urlsafe(12); _atomic_write_bytes(tok_file, f"{fresh}\n".encode("utf-8")); return fresh
    def _list_valid_presets(self, d: Path) -> list[str]:
        return sorted(p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".json"}) if d.is_dir() else []
    def list_presets(self) -> list[str]:
        return [LIVE_PRESET, *(self._list_valid_presets(self.input_dir / "tavern_presets") or self._list_valid_presets(self.bundled_dir))]
    def load_preset_file(self, name: str) -> tuple[dict[str, Any], str] | None:
        if not name or "/" in name or "\\" in name or ".." in name or name == LIVE_PRESET or (target := next((d / name for d in (self.input_dir / "tavern_presets", self.bundled_dir) if (d / name).is_file()), None)) is None: return None
        prefix = target.with_suffix(".prefix.txt").read_text(encoding="utf-8").strip() if target.with_suffix(".prefix.txt").is_file() else ""
        if target.suffix.lower() == ".json": return json.loads(target.read_text(encoding="utf-8")), prefix
        with Image.open(target) as img:
            if not (raw_prompt := (img.info or {}).get("prompt")): raise BindError(f"预设图片 {name} 不包含 ComfyUI API 元数据")
            return json.loads(raw_prompt), prefix
    def format_lora_catalog(self) -> list[str]:
        roots = self.lora_roots()
        return [f"{rel}|{t}" if (t := self._read_triggers(rel, roots)) else rel for rel in self.get_loras() if os.path.splitext(rel)[1].lower() in VALID_LORA_EXTS]
    def _read_triggers(self, rel: str, roots: list[Path]) -> str:
        for r in roots:
            base = (r / rel.replace("\\", "/")).with_suffix("")
            for cand in (base.with_name(base.name + ".civitai.info"), base.with_suffix(".json")):
                if cand.is_file():
                    mtime = cand.stat().st_mtime
                    if self.trigger_cache.get(str(cand), (-1.0, ""))[0] == mtime: return self.trigger_cache[str(cand)][1]
                    try:
                        meta = json.loads(cand.read_text(encoding="utf-8", errors="replace"))
                        wraw = meta.get("trainedWords") or meta.get("activation text") or []
                        words = [w.strip() for w in wraw.split(",")] if isinstance(wraw, str) else wraw
                        self.trigger_cache[str(cand)] = (mtime, ",".join(str(w).strip() for w in words[:8] if str(w).strip())); return self.trigger_cache[str(cand)][1]
                    except Exception: return ""
        return ""

async def _proxy_get(session: aiohttp.ClientSession, url: str, **kw: Any) -> web.Response:
    async with session.get(url, **kw) as resp: return web.Response(status=resp.status, body=await resp.read(), content_type=resp.content_type)

async def _resolve_char_sha8(char_key: str, char_avatar: str, need_png: bool = True) -> tuple[str, bytes | None]:
    ck = ck_raw if CHAR_KEY_RE.fullmatch(ck_raw := (char_key or "").strip().lower()) else ""
    if ck and not need_png: return ck, None
    if not char_avatar or len(char_avatar.strip()) < 100: return ck, None
    try: png_bytes, pix_sha8 = await asyncio.to_thread(_decode_and_sanitize_png, char_avatar, 3); return (ck or pix_sha8), png_bytes
    except BindError: return ck, None

async def _prepare_bound_graph(state: TavernSocketState, session: aiohttp.ClientSession, wf: dict[str, Any]) -> dict[str, Any]:
    bridge = next((n for n in wf.values() if isinstance(n, dict) and n.get("class_type") == "TavernSocketBridge"), None)
    if bridge is None:
        cname = str((next((n for n in wf.values() if isinstance(n, dict) and n.get("class_type") == "CheckpointLoaderSimple"), None) or {}).get("inputs", {}).get("ckpt_name", ""))
        if cname != LIVE_PRESET and state.load_preset_file(cname) is None: return wf
        texts = [str(n.get("inputs", {}).get("text", "")) for n in wf.values() if isinstance(n, dict) and n.get("class_type") == "CLIPTextEncode"]
        ks = next((n.get("inputs", {}) for n in wf.values() if isinstance(n, dict) and n.get("class_type") == "KSampler"), {})
        bridge = {"inputs": {"prompt": texts[0] if texts else "", "negative_prompt": texts[1] if len(texts) > 1 else "", "preset": cname, "seed": ks.get("seed", 0)}}
    ins = bridge.get("inputs", {})
    if (loaded := state.load_preset_file(str(ins.get("preset") or LIVE_PRESET))) is not None: base_graph, prefix = loaded
    else:
        async with session.get(f"{state.loopback_url}/history?max_items=100") as hresp: hist = await hresp.json() if hresp.status == 200 else {}
        live, cache_file, prefix = select_live_canvas_graph(hist), state.state_dir / "last_live.json", ""
        if live is not None: await asyncio.to_thread(_atomic_write_bytes, cache_file, json.dumps(live).encode("utf-8")); base_graph = live
        elif cache_file.is_file(): base_graph = json.loads(cache_file.read_text(encoding="utf-8"))
        else: raise BindError("Live Canvas 尚无历史画布：请先在 ComfyUI 手动生成 1 张图，或放入 input/tavern_presets/ 预设")
    ck_pre = ck_raw if CHAR_KEY_RE.fullmatch(ck_raw := str(ins.get("char_key", "")).strip().lower()) else ""
    has_pinned_ref = bool(ck_pre and (state.input_dir / "tavern_chars" / ck_pre / "ref.png").is_file())
    sha8, avatar_png = (ck_pre, None) if has_pinned_ref else await _resolve_char_sha8(str(ins.get("char_key", "")), str(ins.get("char_avatar", "")), True)
    avatar_rel = f"tavern_chars/{sha8}/ref.png" if sha8 and (state.input_dir / "tavern_chars" / sha8 / "ref.png").is_file() else ""
    if not avatar_rel and sha8 and avatar_png is not None:
        await asyncio.to_thread(_atomic_write_bytes, state.input_dir / "tavern_chars" / sha8 / "avatar.png", avatar_png); avatar_rel = f"tavern_chars/{sha8}/avatar.png"
    avail = {rel for rel in state.get_loras() if os.path.splitext(rel)[1].lower() in VALID_LORA_EXTS}
    raw_m = state.get_models()
    avail_m = {x.split("|", 1)[0] for x in raw_m} | {f"{x.split('|', 1)[1]}:{x.split('|', 1)[0]}" for x in raw_m if "|" in x} if raw_m else None
    return bind_workflow(base_graph, str(ins.get("prompt", "")), str(ins.get("negative_prompt", "")), int(ins["seed"]) if isinstance(ins.get("seed"), (int, float)) else None, int(ins["width"]) if isinstance(ins.get("width"), (int, float)) else None, int(ins["height"]) if isinstance(ins.get("height"), (int, float)) else None, str(ins.get("resolution_mode", "preset")), str(ins.get("prompt_mode", "append_after_prefix")), prefix, avatar_rel, ins.get("extra_loras"), avail, str(ins.get("lora_clip_mode", "auto")), str(ins.get("model_override", "")), avail_m)

def create_tavern_handler(state: TavernSocketState) -> Callable[[web.Request], Any]:
    async def handle(request: web.Request) -> web.StreamResponse:
        is_loopback = (request.remote or "").strip() in {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
        if (tok := request.match_info.get("token")) is not None:
            if not hmac.compare_digest(tok, state.token): return web.Response(status=403, text="Invalid TavernSocket token.")
        elif not is_loopback: return web.Response(status=403, text="LAN access requires /tavern/t/<token>/.")
        subpath, method = re.sub(r"/{2,}", "/", "/" + request.match_info.get("subpath", "").lstrip("/")), request.method.upper()
        if method == "GET" and subpath in {"/", "/setup"}:
            hint = f"Local URL: {state.loopback_url}/tavern" + (f"\nLAN Token Path: /tavern/t/{state.token}" if is_loopback else "")
            return web.Response(text=f"{hint}\nWorkflow: assets/00_TavernSocket.json\n", content_type="text/plain")
        if method == "GET" and subpath == "/object_info":
            return web.json_response({"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [state.list_presets()]}}}, "UNETLoader": {"input": {"required": {"unet_name": [[]]}}}, "KSampler": {"input": {"required": {"sampler_name": [["(preset_default)"]], "scheduler": [["(preset_default)"]]}}}, "VAELoader": {"input": {"required": {"vae_name": [state.get_vaes() or ["default"]]}}}})
        if method == "GET" and subpath == "/loras/object_info": return web.json_response({"VAELoader": {"input": {"required": {"vae_name": [state.format_lora_catalog()]}}}})
        if method == "GET" and subpath == "/models/object_info": return web.json_response({"VAELoader": {"input": {"required": {"vae_name": [state.get_models()]}}}})
        async with aiohttp.ClientSession() as session:
            if method == "GET" and subpath == "/system_stats": return await _proxy_get(session, f"{state.loopback_url}/system_stats")
            if method == "GET" and subpath.startswith("/history/"):
                pid = subpath.split("/history/", 1)[1].strip("/")
                return web.json_response({pid: state.pin_records[pid]}) if pid in state.pin_records else await _proxy_get(session, f"{state.loopback_url}/history/{pid}")
            if method == "GET" and subpath == "/view":
                fname, sub, vtype = request.query.get("filename", ""), request.query.get("subfolder", ""), request.query.get("type", "output")
                if not fname or ".." in fname or "/" in fname or "\\" in fname or ".." in sub or (vtype not in {"output", "temp"} and not (vtype == "input" and fname == "ref.png" and PIN_SUBFOLDER_RE.fullmatch(sub))):
                    return web.Response(status=403, text="Forbidden view target.")
                return await _proxy_get(session, f"{state.loopback_url}/view", params=request.query)
            if method == "POST" and subpath == "/interrupt":
                async with session.get(f"{state.loopback_url}/queue") as qresp: qdata = await qresp.json() if qresp.status == 200 else {}
                if pdel := [it[1] for it in qdata.get("queue_pending", []) if isinstance(it, list) and len(it) > 1 and it[1] in state.submitted_ids]: await session.post(f"{state.loopback_url}/queue", json={"delete": pdel})
                if (run_q := qdata.get("queue_running", [])) and isinstance(run_q[0], list) and len(run_q[0]) > 1 and run_q[0][1] in state.submitted_ids: await session.post(f"{state.loopback_url}/interrupt")
                return web.json_response({"interrupted": True})
            if method == "POST" and subpath == "/prompt":
                body = await request.json()
                wf = json.loads(body["prompt"]) if isinstance(body.get("prompt"), str) else body.get("prompt", body)
                if not isinstance(wf, dict): return web.Response(status=400, text="无效的 workflow JSON")
                try:
                    if (pin := next((n for n in wf.values() if isinstance(n, dict) and n.get("class_type") == "TavernPinRef"), None)) is not None:
                        ins = pin.get("inputs", {})
                        png_bytes, fb_sha8 = await asyncio.to_thread(_decode_and_sanitize_png, str(ins.get("ref_image", "")), 64)
                        sha8 = (await _resolve_char_sha8(str(ins.get("char_key", "")), str(ins.get("char_avatar", "")), False))[0] or fb_sha8
                        async with state.sha_locks.setdefault(sha8, asyncio.Lock()): await asyncio.to_thread(_atomic_write_bytes, state.input_dir / "tavern_chars" / sha8 / "ref.png", png_bytes)
                        pin_id = f"tavern-pin-{uuid.uuid4().hex[:12]}"
                        state.pin_records[pin_id] = {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {"1": {"images": [{"filename": "ref.png", "subfolder": f"tavern_chars/{sha8}", "type": "input"}]}}}
                        if len(state.pin_records) > 64: state.pin_records.popitem(last=False)
                        return web.json_response({"prompt_id": pin_id, "number": 0, "node_errors": {}})
                    bound = await _prepare_bound_graph(state, session, wf)
                except BindError as exc: return web.Response(status=400, text=str(exc))
                async with session.post(f"{state.loopback_url}/prompt", json={"prompt": bound, "extra_data": {"tavern_socket": True}}) as presp:
                    raw = await presp.read()
                    if presp.status == 200 and (pdata := json.loads(raw)).get("prompt_id"): state.submitted_ids.append(str(pdata["prompt_id"]))
                    return web.Response(status=presp.status, body=raw, content_type=presp.content_type)
        return web.Response(status=404, text="Unknown TavernSocket endpoint.")
    return handle

def register_tavern_routes(prompt_server: Any) -> TavernSocketState:
    import folder_paths  # type: ignore[import-not-found]
    get_m = lambda: [*(f"{c}|ckpt" for c in folder_paths.get_filename_list("checkpoints")), *(f"{u}|unet" for u in folder_paths.get_filename_list("diffusion_models"))]
    state = TavernSocketState(lambda: f"http://127.0.0.1:{getattr(prompt_server, 'port', None) or 8188}", Path(folder_paths.get_input_directory()), Path(folder_paths.get_user_directory()), lambda: list(folder_paths.get_filename_list("loras")), lambda: list(folder_paths.get_filename_list("vae")), lambda: [Path(p) for p in folder_paths.get_folder_paths("loras")], get_m)
    handler = create_tavern_handler(state)
    for r in ("/tavern/t/{token}/{subpath:.*}", "/tavern/t/{token}", "/tavern/{subpath:.*}", "/tavern"): prompt_server.app.router.add_route("*", r, handler)
    return state
