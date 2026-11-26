// Optional Cloudflare Worker adapter mapping /tavern/t/<token>/* to Civitai Orchestration v2 (civitai.red).
const CIVITAI_API = "https://orchestration.civitai.com/v2/consumer/workflows";
const MINOR_BAN_RE = /\b(child|children|underage|minor|preteen|toddler|infant|loli|shota|csam)\b/i;
const NSFW_SIGNAL_RE = /\b(nsfw|nude|naked|nipples|pussy|penis|sex|explicit|topless|cum)\b/i;

const jsonResp = (data, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
const extFromMime = (ct = "") => (ct.includes("webp") ? "webp" : ct.includes("jpeg") || ct.includes("jpg") ? "jpeg" : "png");

function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const m = url.pathname.replace(/\/{2,}/g, "/").match(/^\/tavern\/t\/([^/]+)(\/.*)?$/);
    if (!m || !env.TAVERN_WORKER_TOKEN || !constantTimeEqual(m[1], env.TAVERN_WORKER_TOKEN)) return new Response("Forbidden", { status: 403 });
    if (!env.CIVITAI_API_TOKEN) return new Response("Missing CIVITAI_API_TOKEN secret", { status: 500 });

    const sub = m[2] || "/";
    const method = request.method.toUpperCase();
    const authHeaders = { Authorization: `Bearer ${env.CIVITAI_API_TOKEN}`, "Content-Type": "application/json" };
    let catalog = [];
    try { catalog = JSON.parse(env.CIVITAI_LORA_CATALOG_JSON || "[]"); } catch { catalog = []; }

    if (method === "GET" && sub === "/system_stats") return jsonResp({ system: { os: "civitai-worker" } });
    if (method === "GET" && sub === "/object_info") {
      const presets = (env.CIVITAI_BASE_MODELS || "urn:air:sdxl:checkpoint:civitai:827184@2514310").split(",").map((s) => s.trim()).filter(Boolean);
      return jsonResp({
        CheckpointLoaderSimple: { input: { required: { ckpt_name: [presets] } } },
        UNETLoader: { input: { required: { unet_name: [[]] } } },
        KSampler: { input: { required: { sampler_name: [["EulerA"]], scheduler: [["normal"]] } } },
        VAELoader: { input: { required: { vae_name: [["default"]] } } },
      });
    }
    if (method === "GET" && sub === "/loras/object_info") {
      return jsonResp({ VAELoader: { input: { required: { vae_name: [catalog.map((it) => (it.triggers ? `${it.air}|${it.triggers}` : it.air))] } } } });
    }

    if (method === "POST" && sub === "/prompt") {
      const body = await request.json();
      const wf = typeof body.prompt === "string" ? JSON.parse(body.prompt) : (body.prompt || body);
      if (Object.values(wf).some((n) => n && n.class_type === "TavernPinRef")) return new Response("云端模式不支持本地 ref.png 钉参考脸，请切换至本地 ComfyUI", { status: 400 });
      const bridge = Object.values(wf).find((n) => n && n.class_type === "TavernSocketBridge") || { inputs: {} };
      const ins = bridge.inputs || {};
      const pos = String(ins.prompt || "");
      if (MINOR_BAN_RE.test(pos) && NSFW_SIGNAL_RE.test(pos)) return new Response("禁止生成涉及未成年人的露骨内容", { status: 400 });

      const rawLoras = typeof ins.extra_loras === "string" ? JSON.parse(ins.extra_loras || "[]") : (ins.extra_loras || []);
      const lorasMap = {};
      for (const l of rawLoras.slice(0, 5)) {
        const air = l.civitai_air || (String(l.name || "").startsWith("urn:air:") ? l.name : "");
        if (air) lorasMap[air] = Number(l.strength_model ?? 0.8);
      }
      const modelAir = String(ins.preset || "").startsWith("urn:air:") ? ins.preset : (env.CIVITAI_DEFAULT_MODEL || "urn:air:sdxl:checkpoint:civitai:827184@2514310");
      const stepSpec = {
        $type: "textToImage",
        input: {
          model: modelAir,
          params: {
            prompt: pos, negativePrompt: String(ins.negative_prompt || ""), scheduler: "EulerA",
            steps: Number(env.CIVITAI_STEPS || 24), cfgScale: Number(env.CIVITAI_CFG || 5.5),
            width: Number(ins.width || 832), height: Number(ins.height || 1216), seed: Number(ins.seed || 1),
          },
          ...(Object.keys(lorasMap).length ? { loras: lorasMap } : {}),
        },
      };
      const maxBuzz = Number(env.MAX_BUZZ_PER_IMAGE || 25);
      const whatifRes = await fetch(`${CIVITAI_API}?whatif=true`, { method: "POST", headers: authHeaders, body: JSON.stringify({ steps: [stepSpec] }) });
      if (!whatifRes.ok) return new Response(`Civitai 预算预检失败 (${whatifRes.status})`, { status: 400 });
      const whatifData = await whatifRes.json();
      const cost = Number(whatifData?.cost?.total ?? whatifData?.transactions?.[0]?.amount ?? 0);
      if (cost > maxBuzz) return new Response(`单张预估消耗 ${cost} Buzz 超出上限 ${maxBuzz} Buzz，已自动拦截`, { status: 400 });

      const subRes = await fetch(`${CIVITAI_API}?wait=0`, { method: "POST", headers: authHeaders, body: JSON.stringify({ steps: [stepSpec] }) });
      if (!subRes.ok) return new Response(await subRes.text(), { status: 400 });
      const subData = await subRes.json();
      return jsonResp({ prompt_id: subData.id, number: 0, node_errors: {} });
    }

    if (method === "GET" && sub.startsWith("/history/")) {
      const id = sub.slice("/history/".length).replace(/\/+$/, "");
      const hRes = await fetch(`${CIVITAI_API}/${encodeURIComponent(id)}`, { headers: authHeaders });
      if (!hRes.ok) return jsonResp({});
      const job = await hRes.json();
      const status = String(job?.status || "").toLowerCase();
      if (["failed", "canceled", "expired"].includes(status)) {
        return jsonResp({ [id]: { status: { status_str: "error", messages: [["execution_error", { node_type: "Civitai", node_id: "1", exception_type: "CloudError", exception_message: status }]] }, outputs: {} } });
      }
      const blobUrl = job?.steps?.[0]?.output?.images?.[0]?.url;
      if (status !== "succeeded" || !blobUrl) return jsonResp({});
      const cacheKey = new Request(`${url.origin}/__blob_cache/${encodeURIComponent(id)}`);
      let cached = await caches.default.match(cacheKey);
      if (!cached) {
        const imgRes = await fetch(blobUrl);
        if (!imgRes.ok) return jsonResp({});
        const ct = imgRes.headers.get("Content-Type") || "image/png";
        cached = new Response(await imgRes.arrayBuffer(), { headers: { "Content-Type": ct, "Cache-Control": "public, max-age=3600", "X-Ext": extFromMime(ct) } });
        await caches.default.put(cacheKey, cached.clone());
      }
      const ext = cached.headers.get("X-Ext") || extFromMime(cached.headers.get("Content-Type") || "");
      return jsonResp({ [id]: { status: { status_str: "success", completed: true, messages: [] }, outputs: { "1": { images: [{ filename: `${id}.${ext}`, subfolder: "", type: "output" }] } } } });
    }

    if (method === "GET" && sub === "/view") {
      const id = (url.searchParams.get("filename") || "").replace(/\.[a-z0-9]+$/i, "");
      return (await caches.default.match(new Request(`${url.origin}/__blob_cache/${encodeURIComponent(id)}`))) || new Response("Not Found", { status: 404 });
    }

    if (method === "POST" && sub === "/interrupt") {
      const body = await request.json().catch(() => ({}));
      if (body?.prompt_id) await fetch(`${CIVITAI_API}/${encodeURIComponent(body.prompt_id)}`, { method: "DELETE", headers: authHeaders });
      return jsonResp({ interrupted: true });
    }
    return new Response("Not Found", { status: 404 });
  },
};
