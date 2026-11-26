"""Deterministic workflow graph binding, Live Canvas selection, and structural LoRA chaining."""
from __future__ import annotations
import copy, json, math
from typing import Any

SAMPLER_TYPES = {"KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced"}
EXCLUDED_MARKERS, TEXT_INPUT_KEYS = ("Detailer", "UltimateSDUpscale", "SDUpscale"), ("text", "text_g", "text_l", "clip_l", "t5xxl", "prompt")
COND_PASS_KEYS = ("conditioning", "conditioning_1", "conditioning_2", "cond", "cond1", "cond2", "positive", "negative")
MODEL_PATCH_PREFIXES = ("ModelSampling", "FreeU", "PerturbedAttention", "DifferentialDiffusion", "PatchModel", "RescaleCFG", "CFGZero")
LORA_NODE_TYPES = {"LoraLoader", "LoraLoaderModelOnly", "Power Lora Loader (rgthree)", "LoraLoaderBlockWeight"}

class BindError(ValueError): """Raised when a workflow cannot be safely bound and must return HTTP 400."""
def _is_link(v: Any) -> bool: return isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int)) and isinstance(v[1], int)
def _is_excluded(node: dict[str, Any]) -> bool: return any(m in str(node.get("class_type", "")) for m in EXCLUDED_MARKERS)

def _norm_graph(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, node in raw.items():
        if isinstance(node, dict) and "class_type" in node:
            cloned = copy.deepcopy(node); ins = cloned.setdefault("inputs", {})
            for ik, iv in list(ins.items()):
                if _is_link(iv): ins[ik] = [str(iv[0]), int(iv[1])]
            out[str(k)] = cloned
    return out

def _backward_closure(graph: dict[str, dict[str, Any]], start_ids: list[str]) -> set[str]:
    seen, stack = set(), [s for s in start_ids if s in graph and not _is_excluded(graph[s])]
    while stack:
        if (nid := stack.pop()) not in seen:
            seen.add(nid); stack.extend(iv[0] for iv in graph[nid].get("inputs", {}).values() if _is_link(iv) and iv[0] in graph and not _is_excluded(graph[iv[0]]))
    return seen

def select_live_canvas_graph(history: dict[str, Any]) -> dict[str, Any] | None:
    cands: list[tuple[int, float, int, dict[str, Any]]] = []
    for idx, item in enumerate((history or {}).values()):
        if not isinstance(item, dict) or item.get("status", {}).get("status_str") != "success": continue
        if not any(isinstance(v, dict) and (v.get("images") or v.get("gifs")) for v in (item.get("outputs") or {}).values()): continue
        pt = item.get("prompt")
        if not isinstance(pt, (list, tuple)) or len(pt) < 3 or not isinstance(pt[2], dict): continue
        extra = pt[3] if len(pt) > 3 and isinstance(pt[3], dict) else {}
        if extra.get("tavern_socket") is True or any(isinstance(n, dict) and (n.get("_meta") or {}).get("tavern_socket") is True for n in pt[2].values()): continue
        cands.append((int(pt[0]) if isinstance(pt[0], (int, float)) else -1, float(extra.get("create_time", 0.0) or 0.0), idx, pt[2]))
    return _norm_graph(max(cands, key=lambda t: (t[0], t[1], t[2]))[3]) if cands else None

def _find_primary_sampler(graph: dict[str, dict[str, Any]]) -> str:
    samplers = [nid for nid, n in graph.items() if n.get("class_type") in SAMPLER_TYPES and not _is_excluded(n)]
    if not samplers: raise BindError("预设工作流中未找到主采样器（KSampler / SamplerCustom*）")
    return min(samplers, key=lambda sid: (sum(1 for o in samplers if o != sid and o in _backward_closure(graph, [sid])), sid))

def _trace_text_targets(graph: dict[str, dict[str, Any]], links: list[list[Any]]) -> tuple[list[tuple[str, str, str]], bool]:
    targets, seen, zeroed, stack = [], set(), False, [lk[0] for lk in links if _is_link(lk) and lk[0] in graph]
    while stack:
        if (nid := stack.pop()) in seen: continue
        seen.add(nid)
        ctype, ins = str(graph[nid].get("class_type", "")), graph[nid].get("inputs", {})
        if ctype == "ConditioningZeroOut": zeroed = True; continue
        if mkeys := [k for k in TEXT_INPUT_KEYS if k in ins]:
            for mk in mkeys:
                val = ins[mk]
                if isinstance(val, str): targets.append((nid, mk, ctype))
                elif _is_link(val) and val[0] in graph:
                    src = graph[val[0]]
                    if not (pkeys := [pk for pk in ("value", "string", "text") if isinstance(src.get("inputs", {}).get(pk), str)]):
                        raise BindError("提示词输入连接了复杂动态节点，请改用 TavernPromptSlot 插槽")
                    targets.append((val[0], pkeys[0], str(src.get("class_type", ""))))
            continue
        stack.extend(ins[ck][0] for ck in COND_PASS_KEYS if _is_link(ins.get(ck)) and ins[ck][0] in graph)
    return targets, zeroed

def _extract_cond_links(graph: dict[str, dict[str, Any]], sampler_id: str) -> tuple[list[list[Any]], list[list[Any]], tuple[str, str] | None]:
    s_in = graph[sampler_id].get("inputs", {})
    if _is_link(s_in.get("guider")) and s_in["guider"][0] in graph:
        gid = s_in["guider"][0]
        g_in, g_type = graph[gid].get("inputs", {}), graph[gid].get("class_type")
        mref = (gid, "model") if _is_link(g_in.get("model")) else None
        if g_type == "BasicGuider": return ([g_in["conditioning"]] if _is_link(g_in.get("conditioning")) else []), [], mref
        pos_keys = ("cond1", "cond2") if g_type == "DualCFGGuider" else ("positive",)
        return [g_in[k] for k in pos_keys if _is_link(g_in.get(k))], ([g_in["negative"]] if _is_link(g_in.get("negative")) else []), mref
    return ([s_in["positive"]] if _is_link(s_in.get("positive")) else []), ([s_in["negative"]] if _is_link(s_in.get("negative")) else []), ((sampler_id, "model") if _is_link(s_in.get("model")) else None)

def assert_consistent(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]], inserted_ids: list[str], excluded_ids: set[str], sampler_id: str) -> None:
    for nid, node in after.items():
        if any(_is_link(iv) and (str(iv[0]) not in after or str(iv[0]) == nid) for iv in node.get("inputs", {}).values()):
            raise BindError(f"图拓扑一致性校验失败：节点 {nid} 存在悬空或自环连接")
    reach = _backward_closure(after, [sampler_id])
    if any(ins not in reach for ins in inserted_ids) or any(after.get(ex, {}).get("inputs") != before.get(ex, {}).get("inputs") for ex in excluded_ids):
        raise BindError("图拓扑一致性校验失败：LoRA 未可达或下游细修节点被修改")

def bind_workflow(raw_graph: dict[str, Any], prompt: str, negative_prompt: str = "", seed: int | None = None, width: int | None = None, height: int | None = None, resolution_mode: str = "preset", prompt_mode: str = "append_after_prefix", preset_prefix: str = "", avatar_rel_path: str = "", extra_loras: list[dict[str, Any]] | str | None = None, available_loras: set[str] | None = None, lora_clip_mode: str = "auto", model_override: str = "", available_models: set[str] | None = None) -> dict[str, dict[str, Any]]:
    before = _norm_graph(raw_graph)
    graph, sampler_id = copy.deepcopy(before), _find_primary_sampler(before)
    reachable = _backward_closure(graph, [sampler_id])
    excluded_ids = {nid for nid, n in before.items() if nid not in reachable and _is_excluded(n)}
    if mraw := (model_override or "").strip():
        mkind, mname = mraw.split(":", 1) if mraw.startswith(("ckpt:", "unet:")) else ("", mraw)
        if available_models is not None and mname not in available_models and f"{mkind}:{mname}" not in available_models: raise BindError(f"本机未找到请求的底模文件：{mname}")
        loaders = [(nid, graph[nid].get("class_type")) for nid in sorted(reachable) if graph[nid].get("class_type") in ("CheckpointLoaderSimple", "UNETLoader")]
        if not loaders: raise BindError("当前预设不包含可覆盖的 CheckpointLoaderSimple 或 UNETLoader 节点")
        for lid, ltype in loaders:
            if (mkind == "ckpt" and ltype != "CheckpointLoaderSimple") or (mkind == "unet" and ltype != "UNETLoader"): raise BindError(f"底模类型({mkind})与当前预设加载器({ltype})不匹配，请先切换对应架构预设")
            graph[lid]["inputs"]["ckpt_name" if ltype == "CheckpointLoaderSimple" else "unet_name"] = mname
    eff_pos = f"{preset_prefix.strip().rstrip(',')}, {prompt.strip()}".strip(", ") if preset_prefix.strip() else prompt.strip()
    p_slots = [nid for nid, n in graph.items() if n.get("class_type") == "TavernPromptSlot"]
    n_slots = [nid for nid, n in graph.items() if n.get("class_type") == "TavernNegativeSlot"]
    pos_links, neg_links, model_consumer = _extract_cond_links(graph, sampler_id)
    if p_slots:
        for nid in p_slots:
            graph[nid]["inputs"]["tavern_prompt"] = eff_pos
            if prompt_mode in ("append_after_prefix", "replace"): graph[nid]["inputs"]["mode"] = prompt_mode
        pos_ids = set(p_slots)
    else:
        pos_targets, _ = _trace_text_targets(graph, pos_links)
        if not pos_targets or len({"clip" if t[2].startswith("CLIPTextEncode") else t[2] for t in pos_targets}) > 1:
            raise BindError("无法自动消歧正向提示词节点，请接入 TavernPromptSlot 插槽")
        for nid, key, _ in pos_targets: graph[nid]["inputs"][key] = eff_pos
        pos_ids = {nid for nid, _, _ in pos_targets}
    if n_slots:
        for nid in n_slots: graph[nid]["inputs"]["tavern_negative"] = negative_prompt
    elif negative_prompt and neg_links:
        neg_targets, zeroed = _trace_text_targets(graph, neg_links)
        if neg_targets and not zeroed and {nid for nid, _, _ in neg_targets}.isdisjoint(pos_ids):
            for nid, key, _ in neg_targets: graph[nid]["inputs"][key] = negative_prompt
    for n in (graph.values() if avatar_rel_path else ()):
        if n.get("class_type") == "TavernAvatarSlot": n["inputs"]["bound_image"] = avatar_rel_path
    if isinstance(seed, int) and seed >= 0:
        s_in = graph[sampler_id]["inputs"]
        for sk in ("seed", "noise_seed"):
            if sk in s_in and not _is_link(s_in[sk]): s_in[sk] = seed; break
        for nid in reachable:
            if graph[nid].get("class_type") == "RandomNoise" and "noise_seed" in graph[nid]["inputs"]: graph[nid]["inputs"]["noise_seed"] = seed
    for nid in reachable:
        ctype, ins = str(graph[nid].get("class_type", "")), graph[nid].get("inputs", {})
        if "Empty" in ctype and "Latent" in ctype and isinstance(ins.get("width"), int) and isinstance(ins.get("height"), int):
            if resolution_mode == "landscape":
                lw = max(512, int(round(math.sqrt(max(ins["width"] * ins["height"], 262144) * 16.0 / 9.0) / 16.0)) * 16)
                ins["width"], ins["height"] = lw, max(512, int(round((lw * 9.0 / 16.0) / 16.0)) * 16)
            elif resolution_mode == "st_override" and isinstance(width, int) and isinstance(height, int) and width >= 256 and height >= 256:
                ins["width"], ins["height"] = (width // 16) * 16, (height // 16) * 16
    loras = json.loads(extra_loras) if isinstance(extra_loras, str) and extra_loras.strip() else (extra_loras or [])
    if not isinstance(loras, list) or len(loras) > 5: raise BindError("extra_loras 必须是不超过 5 项的数组")
    inserted_ids: list[str] = []
    if loras:
        if model_consumer is None: raise BindError("主采样器缺少可挂载 LoRA 的 model 连接")
        cur_link = list(graph[model_consumer[0]]["inputs"][model_consumer[1]])
        while cur_link[0] in graph and str(graph[cur_link[0]].get("class_type", "")).startswith(MODEL_PATCH_PREFIXES) and _is_link(m_in := graph[cur_link[0]].get("inputs", {}).get("model")): cur_link = list(m_in)
        orig_model_link, existing_loras, walk = list(cur_link), set(), cur_link[0]
        while walk in graph:
            wn, win = graph[walk], graph[walk].get("inputs", {})
            if wn.get("class_type", "") in LORA_NODE_TYPES:
                if isinstance(win.get("lora_name"), str): existing_loras.add(win["lora_name"])
                existing_loras.update(v["lora"] for v in win.values() if isinstance(v, dict) and v.get("on") and isinstance(v.get("lora"), str))
            walk = win["model"][0] if _is_link(win.get("model")) else ""
        orig_clip_link, clip_root_type = None, ""
        for nid in sorted(reachable):
            if _is_link(cin := graph[nid].get("inputs", {}).get("clip")) and cin[0] in graph:
                orig_clip_link, cwalk = list(cin), cin[0]
                while _is_link(c_up := graph[cwalk].get("inputs", {}).get("clip")) and c_up[0] in graph: cwalk = c_up[0]
                clip_root_type = str(graph[cwalk].get("class_type", "")); break
        cur_model, cur_clip, last_full_id = list(orig_model_link), (list(orig_clip_link) if orig_clip_link else None), None
        for idx, spec in enumerate(loras, start=1):
            if not isinstance(spec, dict) or not (lname := str(spec.get("name", ""))): continue
            if available_loras is not None and lname not in available_loras: raise BindError(f"本机未找到请求的 LoRA 文件：{lname}")
            if lname in existing_loras: continue
            existing_loras.add(lname)
            sm, sc, m_only = float(spec.get("strength_model", 1.0)), float(spec.get("strength_clip", spec.get("strength_model", 1.0))), bool(spec.get("model_only", False))
            ins_id = f"ts_lora_{idx}"
            while ins_id in graph: ins_id = f"ts_{ins_id}"
            if cur_clip is not None and (lora_clip_mode == "full" or (lora_clip_mode == "auto" and clip_root_type == "CheckpointLoaderSimple" and sc != 0.0 and not m_only)):
                graph[ins_id] = {"class_type": "LoraLoader", "inputs": {"model": cur_model, "clip": cur_clip, "lora_name": lname, "strength_model": sm, "strength_clip": sc}}
                cur_model, cur_clip, last_full_id = [ins_id, 0], [ins_id, 1], ins_id
            else:
                graph[ins_id] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": cur_model, "lora_name": lname, "strength_model": sm}}
                cur_model = [ins_id, 0]
            inserted_ids.append(ins_id)
        for nid in (reachable if inserted_ids else ()):
            ins = graph[nid].get("inputs", {})
            for ik, iv in list(ins.items()):
                if iv == orig_model_link: ins[ik] = list(cur_model)
                elif last_full_id is not None and orig_clip_link is not None and iv == orig_clip_link: ins[ik] = [last_full_id, 1]
    assert_consistent(before, graph, inserted_ids, excluded_ids, sampler_id)
    graph[next(iter(graph))].setdefault("_meta", {})["tavern_socket"] = True
    return graph
