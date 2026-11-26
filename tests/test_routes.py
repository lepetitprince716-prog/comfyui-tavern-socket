from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parent.parent


def _load_pkg():
    pkg_name = "comfyui_tavern_socket_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(pkg_name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_load_pkg()
from comfyui_tavern_socket_pkg.routes import TavernSocketState, create_tavern_handler  # noqa: E402


def _make_png_b64(w: int = 96, h: int = 96, color: tuple[int, int, int] = (40, 90, 160), text_chunk: str = "") -> str:
    img = Image.new("RGB", (w, h), color)
    info = PngImagePlugin.PngInfo()
    if text_chunk:
        info.add_text("chara", text_chunk)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestRoutesAsync(unittest.IsolatedAsyncioTestCase):
    def test_zero_blocking_http_imports(self) -> None:
        banned = {"urllib", "urllib3", "requests", "httpx", "http.client"}
        for fname in ("__init__.py", "nodes.py", "binder.py", "routes.py"):
            tree = ast.parse((ROOT / fname).read_text(encoding="utf-8"), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], banned, f"Banned import {alias.name} in {fname}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], banned, f"Banned import {node.module} in {fname}")
                    self.assertNotEqual(node.module, "http.client")

    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.input_dir = base / "input"
        self.user_dir = base / "user"
        self.lora_dir = base / "loras"
        (self.input_dir / "tavern_presets").mkdir(parents=True)
        (self.lora_dir / "Anima").mkdir(parents=True)
        (self.lora_dir / "Anima" / "clean_line.civitai.info").write_text(
            json.dumps({"trainedWords": ["clean lineart", "sharp eyes"]}), encoding="utf-8"
        )
        preset_graph = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "old", "clip": ["1", 1]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "neg", "clip": ["1", 1]}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
            "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": 1}},
            "6": {"class_type": "TavernAvatarSlot", "inputs": {"fallback_image": "fallback.png"}},
        }
        (self.input_dir / "tavern_presets" / "01_Anime.json").write_text(json.dumps(preset_graph), encoding="utf-8")

        self.interrupt_calls = 0
        self.deleted_queue: list[str] = []
        self.queue_running: list[list[object]] = [[1, "manual-user-job"]]
        self.queue_pending: list[list[object]] = [[2, "manual-pending"], [3, "tavern-job-1"]]
        self.last_submitted_prompt: dict[str, object] = {}

        async def up_stats(_: web.Request) -> web.Response:
            return web.json_response({"ok": True})

        async def up_get_queue(_: web.Request) -> web.Response:
            return web.json_response({"queue_running": self.queue_running, "queue_pending": self.queue_pending})

        upstream = web.Application()
        upstream.router.add_get("/system_stats", up_stats)
        upstream.router.add_get("/queue", up_get_queue)

        async def up_post_queue(req: web.Request) -> web.Response:
            data = await req.json()
            self.deleted_queue.extend(data.get("delete", []))
            return web.json_response({"ok": True})

        async def up_interrupt(_: web.Request) -> web.Response:
            self.interrupt_calls += 1
            return web.json_response({"ok": True})

        async def up_prompt(req: web.Request) -> web.Response:
            self.last_submitted_prompt = await req.json()
            return web.json_response({"prompt_id": "tavern-job-2", "number": 10, "node_errors": {}})

        async def up_view(req: web.Request) -> web.Response:
            if req.query.get("type") == "input":
                p = self.input_dir / req.query.get("subfolder", "") / req.query.get("filename", "")
                return web.Response(body=p.read_bytes(), content_type="image/png")
            return web.Response(body=b"PNGDATA", content_type="image/png")

        upstream.router.add_post("/queue", up_post_queue)
        upstream.router.add_post("/interrupt", up_interrupt)
        upstream.router.add_post("/prompt", up_prompt)
        upstream.router.add_get("/view", up_view)
        self.up_server = TestServer(upstream)
        await self.up_server.start_server()

        self.dummy_port = 8188
        self.state = TavernSocketState(
            loopback_url=lambda: f"http://127.0.0.1:{self.dummy_port}",
            input_dir=self.input_dir,
            user_dir=self.user_dir,
            get_loras=lambda: ["Anima\\clean_line.safetensors", "4x_foolhardy_Remacri.pth"],
            get_vaes=lambda: ["ae.safetensors"],
            lora_roots=lambda: [self.lora_dir],
            get_models=lambda: ["base.safetensors|ckpt", "hassaku.safetensors|ckpt", "anima.safetensors|unet"],
        )
        self.dummy_port = self.up_server.port
        self.state.submitted_ids.append("tavern-job-1")
        app = web.Application()
        handler = create_tavern_handler(self.state)
        for r in ("/tavern/t/{token}/{subpath:.*}", "/tavern/t/{token}", "/tavern/{subpath:.*}", "/tavern"):
            app.router.add_route("*", r, handler)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()

    async def asyncTearDown(self) -> None:
        await self.client.close()
        await self.up_server.close()
        self.tmp.cleanup()

    async def test_object_info_lora_filter_and_double_slash(self) -> None:
        resp = await self.client.get("/tavern//object_info")
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        for key in ("CheckpointLoaderSimple", "UNETLoader", "KSampler", "VAELoader"):
            self.assertIn(key, data)
        self.assertIn("00_Live_Canvas.preset", data["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0])
        self.assertIn("01_Anime.json", data["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0])

        lresp = await self.client.get(f"/tavern/t/{self.state.token}//loras/object_info")
        self.assertEqual(lresp.status, 200)
        loras = (await lresp.json())["VAELoader"]["input"]["required"]["vae_name"][0]
        self.assertEqual(loras, ["Anima\\clean_line.safetensors|clean lineart,sharp eyes"])

        mresp = await self.client.get(f"/tavern/t/{self.state.token}/models/object_info")
        self.assertEqual(mresp.status, 200)
        models = (await mresp.json())["VAELoader"]["input"]["required"]["vae_name"][0]
        self.assertIn("hassaku.safetensors|ckpt", models)

        # Fallback to bundled presets when user input/tavern_presets is empty
        empty_state = TavernSocketState("http://127.0.0.1:8188", self.user_dir / "empty_in", self.user_dir, lambda: [], lambda: [])
        self.assertGreaterEqual(len(empty_state.list_presets()), 9)

        ov_wf = {"1": {"class_type": "TavernSocketBridge", "inputs": {"prompt": "1girl", "negative_prompt": "", "preset": "01_Anime.json", "model_override": "ckpt:hassaku.safetensors", "seed": 5}}}
        ov_ok = await self.client.post("/tavern/prompt", json={"prompt": json.dumps(ov_wf)})
        self.assertEqual(ov_ok.status, 200)
        self.assertEqual(self.last_submitted_prompt["prompt"]["1"]["inputs"]["ckpt_name"], "hassaku.safetensors")  # type: ignore[index]

        ov_bad = await self.client.post("/tavern/prompt", json={"prompt": json.dumps({"1": {"class_type": "TavernSocketBridge", "inputs": {"prompt": "1girl", "negative_prompt": "", "preset": "01_Anime.json", "model_override": "unet:anima.safetensors", "seed": 5}}})})
        self.assertEqual(ov_bad.status, 400)

        bad_tok = await self.client.get("/tavern/t/wrong/object_info")
        self.assertEqual(bad_tok.status, 403)

    async def test_pin_ref_card_edit_invariance_and_view_whitelist(self) -> None:
        char_key = hashlib.sha256(b"Evelyn Voss.png").hexdigest()[:8]
        unpinned_avatar = _make_png_b64(96, 96, (20, 40, 80))
        pre_pin_wf = {
            "1": {
                "class_type": "TavernSocketBridge",
                "inputs": {"prompt": "1girl", "negative_prompt": "", "preset": "01_Anime.json", "seed": 1, "char_key": char_key, "char_avatar": unpinned_avatar},
            }
        }
        r_pre = await self.client.post("/tavern/prompt", json={"prompt": json.dumps(pre_pin_wf)})
        self.assertEqual(r_pre.status, 200)
        self.assertEqual(self.last_submitted_prompt["prompt"]["6"]["inputs"]["bound_image"], f"tavern_chars/{char_key}/avatar.png")  # type: ignore[index]

        nokey_avatar = _make_png_b64(96, 96, (90, 30, 30))
        r_pix = await self.client.post("/tavern/prompt", json={"prompt": json.dumps({"1": {"class_type": "TavernSocketBridge", "inputs": {"prompt": "1girl", "negative_prompt": "", "preset": "01_Anime.json", "seed": 2, "char_avatar": nokey_avatar}}})})
        self.assertEqual(r_pix.status, 200)
        self.assertTrue(str(self.last_submitted_prompt["prompt"]["6"]["inputs"]["bound_image"]).endswith("/avatar.png"))  # type: ignore[index]

        ref_b64 = _make_png_b64(128, 128, (200, 50, 60))
        pin_wf = {"1": {"class_type": "TavernPinRef", "inputs": {"char_key": char_key, "ref_image": f"data:image/png;base64,{ref_b64}"}}}
        presp = await self.client.post("/tavern/prompt", json={"prompt": json.dumps(pin_wf)})
        self.assertEqual(presp.status, 200)
        pin_id = (await presp.json())["prompt_id"]

        hresp = await self.client.get(f"/tavern/history/{pin_id}")
        hdata = await hresp.json()
        img_meta = hdata[pin_id]["outputs"]["1"]["images"][0]
        self.assertEqual(img_meta["subfolder"], f"tavern_chars/{char_key}")

        v_ok = await self.client.get("/tavern/view", params=img_meta)
        self.assertEqual(v_ok.status, 200)
        self.assertTrue((await v_ok.read()).startswith(b"\x89PNG"))

        v_bad1 = await self.client.get("/tavern/view", params={"filename": "other.png", "subfolder": f"tavern_chars/{char_key}", "type": "input"})
        self.assertEqual(v_bad1.status, 403)
        v_bad2 = await self.client.get("/tavern/view", params={"filename": "../secret.png", "subfolder": "", "type": "output"})
        self.assertEqual(v_bad2.status, 403)

        tiny_bad = await self.client.post("/tavern/prompt", json={"prompt": {"1": {"class_type": "TavernPinRef", "inputs": {"ref_image": _make_png_b64(16, 16)}}}})
        self.assertEqual(tiny_bad.status, 400)

        edited_avatar = _make_png_b64(96, 96, (10, 20, 30), text_chunk="updated card v2 json")
        gen_wf = {
            "1": {
                "class_type": "TavernSocketBridge",
                "inputs": {
                    "prompt": "1girl, evelyn, trench coat",
                    "negative_prompt": "child",
                    "preset": "01_Anime.json",
                    "seed": 88,
                    "width": 512,
                    "height": 512,
                    "char_key": char_key,
                    "char_avatar": edited_avatar,
                    "extra_loras": [{"name": "Anima\\clean_line.safetensors", "strength_model": 0.8, "strength_clip": 0.8}],
                },
            }
        }
        gresp = await self.client.post("/tavern/prompt", json={"prompt": json.dumps(gen_wf)})
        self.assertEqual(gresp.status, 200)
        bound = self.last_submitted_prompt["prompt"]  # type: ignore[index]
        self.assertEqual(bound["6"]["inputs"]["bound_image"], f"tavern_chars/{char_key}/ref.png")  # type: ignore[index]

    async def test_safe_interrupt_protects_manual_canvas_jobs(self) -> None:
        iresp = await self.client.post("/tavern/interrupt")
        self.assertEqual(iresp.status, 200)
        self.assertEqual(self.deleted_queue, ["tavern-job-1"])
        self.assertEqual(self.interrupt_calls, 0)

        self.queue_running = [[4, "tavern-job-1"]]
        await self.client.post("/tavern/interrupt")
        self.assertEqual(self.interrupt_calls, 1)


if __name__ == "__main__":
    unittest.main()
