from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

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
from comfyui_tavern_socket_pkg.binder import BindError, bind_workflow, select_live_canvas_graph  # noqa: E402
from comfyui_tavern_socket_pkg.nodes import TavernNegativeSlot, TavernPromptSlot  # noqa: E402


class TestBinderAndTopology(unittest.TestCase):
    def test_loc_budget_under_420(self) -> None:
        files = ["__init__.py", "nodes.py", "binder.py", "routes.py"]
        total = sum(len((ROOT / f).read_text(encoding="utf-8").splitlines()) for f in files)
        self.assertLessEqual(total, 420, f"Backend LOC {total} exceeds 420 cap")

    def test_live_canvas_selection_comfy0421_5tuple(self) -> None:
        g_old = {"1": {"class_type": "KSampler", "inputs": {"seed": 1}}}
        g_win = {"12:5": {"class_type": "KSampler", "inputs": {"seed": 99}}}
        g_polluted = {"1": {"class_type": "KSampler", "inputs": {"seed": 200}, "_meta": {"tavern_socket": True}}}
        history = {
            "p_old": {
                "prompt": [2134, "p_old", g_old, {"create_time": 100.0}, ["9"]],
                "status": {"status_str": "success"},
                "outputs": {"9": {"images": [{"filename": "a.png", "type": "output"}]}},
            },
            "p_win": {
                "prompt": [2135, "p_win", g_win, {"create_time": 105.0}, ["9"]],
                "status": {"status_str": "success"},
                "outputs": {"9": {"images": [{"filename": "preview.png", "type": "temp"}]}},
            },
            "p_self_extra": {
                "prompt": [2136, "p_self_extra", g_old, {"tavern_socket": True, "create_time": 200.0}, ["9"]],
                "status": {"status_str": "success"},
                "outputs": {"9": {"images": [{"filename": "b.png", "type": "output"}]}},
            },
            "p_self_meta": {
                "prompt": [2137, "p_self_meta", g_polluted, {"create_time": 300.0}, ["9"]],
                "status": {"status_str": "success"},
                "outputs": {"9": {"images": [{"filename": "c.png", "type": "output"}]}},
            },
            "p_err": {
                "prompt": [2138, "p_err", g_old, {"create_time": 400.0}, ["9"]],
                "status": {"status_str": "error"},
                "outputs": {"9": {"images": [{"filename": "d.png", "type": "output"}]}},
            },
        }
        picked = select_live_canvas_graph(history)
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertIn("12:5", picked)
        self.assertEqual(picked["12:5"]["inputs"]["seed"], 99)

    def test_sdxl_checkpoint_full_lora_and_detailer_untouched(self) -> None:
        sdxl = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "wai.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "old pos", "clip": ["1", 1]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "old neg", "clip": ["1", 1]}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
            "5": {
                "class_type": "KSampler",
                "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": 1},
            },
            "99": {
                "class_type": "FaceDetailer",
                "inputs": {"model": ["1", 0], "clip": ["1", 1], "positive": ["2", 0], "negative": ["3", 0]},
            },
        }
        avail = {"chars/evelyn.safetensors", "nsfw/pose.safetensors"}
        out = bind_workflow(
            sdxl,
            prompt="1girl, evelyn, black hair",
            negative_prompt="child, loli",
            seed=4242,
            width=512,
            height=512,
            resolution_mode="preset",
            preset_prefix="masterpiece",
            extra_loras=[
                {"name": "chars/evelyn.safetensors", "strength_model": 0.8, "strength_clip": 0.7},
                {"name": "nsfw/pose.safetensors", "strength_model": 0.6, "strength_clip": 0.0},
            ],
            available_loras=avail,
        )
        self.assertEqual(out["2"]["inputs"]["text"], "masterpiece, 1girl, evelyn, black hair")
        self.assertEqual(out["3"]["inputs"]["text"], "child, loli")
        self.assertEqual(out["4"]["inputs"]["width"], 832)
        self.assertEqual(out["4"]["inputs"]["height"], 1216)
        self.assertEqual(out["5"]["inputs"]["seed"], 4242)
        self.assertEqual(out["ts_lora_1"]["class_type"], "LoraLoader")
        self.assertEqual(out["ts_lora_2"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(out["5"]["inputs"]["model"], ["ts_lora_2", 0])
        self.assertEqual(out["2"]["inputs"]["clip"], ["ts_lora_1", 1])
        self.assertEqual(out["99"]["inputs"]["model"], ["1", 0])
        self.assertEqual(out["99"]["inputs"]["clip"], ["1", 1])

    def test_anima_unet_flux2_latent_and_landscape(self) -> None:
        anima = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima.safetensors"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen.safetensors"}},
            "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "Anima\\base.safetensors", "strength_model": 1.0}},
            "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["3", 0], "shift": 3.0}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "old", "clip": ["2", 0]}},
            "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
            "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1536, "batch_size": 1}},
            "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": 7}},
        }
        avail = {"Anima\\base.safetensors", "Anima\\style.safetensors"}
        out = bind_workflow(
            anima,
            prompt="scenery, neon rain street",
            negative_prompt="ignored because zeroed",
            seed=777,
            resolution_mode="landscape",
            extra_loras=[
                {"name": "Anima\\base.safetensors", "strength_model": 1.0},
                {"name": "Anima\\style.safetensors", "strength_model": 0.75, "strength_clip": 0.75},
            ],
            available_loras=avail,
        )
        self.assertNotIn("ts_lora_1", out)
        self.assertEqual(out["ts_lora_2"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(out["4"]["inputs"]["model"], ["ts_lora_2", 0])
        self.assertEqual(out["5"]["inputs"]["text"], "scenery, neon rain street")
        self.assertGreater(out["7"]["inputs"]["width"], out["7"]["inputs"]["height"])
        self.assertEqual(out["7"]["inputs"]["width"] % 16, 0)

    def test_basic_guider_dual_encoder_and_slots(self) -> None:
        flux_graph = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux.safetensors"}},
            "2": {"class_type": "DualCLIPLoader", "inputs": {}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "a", "clip": ["2", 0]}},
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "b", "clip": ["2", 0]}},
            "5": {"class_type": "ConditioningCombine", "inputs": {"conditioning_1": ["3", 0], "conditioning_2": ["4", 0]}},
            "6": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
            "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
            "8": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024}},
            "9": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["6", 0], "latent_image": ["8", 0]}},
            "10": {"class_type": "TavernAvatarSlot", "inputs": {"fallback_image": "def.png"}},
        }
        out = bind_workflow(
            flux_graph,
            prompt="portrait",
            negative_prompt="dropped",
            seed=12345,
            avatar_rel_path="tavern_chars/a1b2c3d4/ref.png",
        )
        self.assertEqual(out["3"]["inputs"]["text"], "portrait")
        self.assertEqual(out["4"]["inputs"]["text"], "portrait")
        self.assertEqual(out["7"]["inputs"]["noise_seed"], 12345)
        self.assertEqual(out["10"]["inputs"]["bound_image"], "tavern_chars/a1b2c3d4/ref.png")

        self.assertEqual(TavernPromptSlot().execute("best quality", "append_after_prefix", tavern_prompt="1girl")[0], "best quality, 1girl")
        self.assertEqual(TavernNegativeSlot().execute("lowres", "replace", tavern_negative="bad hands")[0], "bad hands")

        with self.assertRaises(BindError):
            bind_workflow(flux_graph, prompt="x", extra_loras=[{"name": "missing.safetensors"}], available_loras=set())

    def test_model_override_and_bundled_presets_all_bind_cleanly(self) -> None:
        sdxl = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "old.safetensors"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "old", "clip": ["1", 1]}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "neg", "clip": ["1", 1]}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
            "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": 1}},
        }
        swapped = bind_workflow(
            sdxl,
            prompt="1girl",
            model_override="ckpt:Illustrious\\anime\\hassaku.safetensors",
            available_models={"Illustrious\\anime\\hassaku.safetensors", "ckpt:Illustrious\\anime\\hassaku.safetensors"},
        )
        self.assertEqual(swapped["1"]["inputs"]["ckpt_name"], "Illustrious\\anime\\hassaku.safetensors")

        with self.assertRaises(BindError):
            bind_workflow(sdxl, prompt="1girl", model_override="unet:anima.safetensors")
        with self.assertRaises(BindError):
            bind_workflow(sdxl, prompt="1girl", model_override="ckpt:missing.safetensors", available_models={"other.safetensors"})

        presets_dir = ROOT / "presets"
        if presets_dir.is_dir():
            import json as _json
            json_files = sorted(presets_dir.glob("*.json"))
            self.assertGreaterEqual(len(json_files), 8)
            for p in json_files:
                raw = _json.loads(p.read_text(encoding="utf-8"))
                prefix_f = p.with_suffix(".prefix.txt")
                pref = prefix_f.read_text(encoding="utf-8").strip() if prefix_f.is_file() else ""
                bound = bind_workflow(raw, prompt="1girl, solo, silver hair", negative_prompt="lowres, child", seed=123, preset_prefix=pref)
                self.assertTrue(bound, f"Failed binding preset {p.name}")


if __name__ == "__main__":
    unittest.main()
