import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import worker from "./worker.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

test("cloud-civitai-worker stays <= 150 LOC and enforces token, minor block, Buzz cap, and AIR loras", async () => {
  const lines = fs.readFileSync(path.join(__dirname, "worker.js"), "utf8").split("\n").length;
  assert.ok(lines <= 150, `worker.js LOC ${lines} > 150`);

  const store = new Map();
  globalThis.caches = {
    default: {
      async match(req) { return store.get(req.url)?.clone() || null; },
      async put(req, res) { store.set(req.url, res.clone()); },
    },
  };

  let submittedBody = null;
  let mockCost = 12;
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, opts = {}) => {
    const u = String(url);
    if (u.includes("?whatif=true")) return new Response(JSON.stringify({ cost: { total: mockCost } }), { status: 200 });
    if (u.includes("?wait=0")) {
      submittedBody = JSON.parse(opts.body);
      return new Response(JSON.stringify({ id: "job-42" }), { status: 200 });
    }
    if (u.endsWith("/job-42")) {
      return new Response(JSON.stringify({ status: "succeeded", steps: [{ output: { images: [{ url: "https://cdn.example.com/out.webp" }] } }] }), { status: 200 });
    }
    if (u === "https://cdn.example.com/out.webp") {
      return new Response(new Uint8Array([82, 73, 70, 70]), { status: 200, headers: { "Content-Type": "image/webp" } });
    }
    return new Response("not found", { status: 404 });
  };

  try {
    const env = {
      TAVERN_WORKER_TOKEN: "tok123",
      CIVITAI_API_TOKEN: "civ-key",
      MAX_BUZZ_PER_IMAGE: "20",
      CIVITAI_LORA_CATALOG_JSON: JSON.stringify([{ air: "urn:air:sdxl:lora:civitai:111@222", triggers: "sharp eyes" }]),
    };

    const r403 = await worker.fetch(new Request("https://w.example.com/tavern/t/bad/object_info"), env);
    assert.equal(r403.status, 403);

    const rLora = await worker.fetch(new Request("https://w.example.com/tavern/t/tok123//loras/object_info"), env);
    assert.equal(rLora.status, 200);
    assert.deepEqual((await rLora.json()).VAELoader.input.required.vae_name[0], ["urn:air:sdxl:lora:civitai:111@222|sharp eyes"]);

    const rMinor = await worker.fetch(new Request("https://w.example.com/tavern/t/tok123/prompt", {
      method: "POST",
      body: JSON.stringify({ prompt: { "1": { class_type: "TavernSocketBridge", inputs: { prompt: "1girl, underage, nude" } } } }),
    }), env);
    assert.equal(rMinor.status, 400);

    const rPinCloud = await worker.fetch(new Request("https://w.example.com/tavern/t/tok123/prompt", {
      method: "POST",
      body: JSON.stringify({ prompt: { "1": { class_type: "TavernPinRef", inputs: { ref_image: "abc" } } } }),
    }), env);
    assert.equal(rPinCloud.status, 400);

    mockCost = 99;
    const rBuzz = await worker.fetch(new Request("https://w.example.com/tavern/t/tok123/prompt", {
      method: "POST",
      body: JSON.stringify({ prompt: { "1": { class_type: "TavernSocketBridge", inputs: { prompt: "1girl, mature female" } } } }),
    }), env);
    assert.equal(rBuzz.status, 400);

    mockCost = 10;
    const rOk = await worker.fetch(new Request("https://w.example.com/tavern/t/tok123/prompt", {
      method: "POST",
      body: JSON.stringify({
        prompt: JSON.stringify({
          "1": {
            class_type: "TavernSocketBridge",
            inputs: { prompt: "1girl, mature female", extra_loras: [{ name: "local.safetensors", civitai_air: "urn:air:sdxl:lora:civitai:111@222", strength_model: 0.75 }] },
          },
        }),
      }),
    }), env);
    assert.equal(rOk.status, 200);
    assert.equal((await rOk.json()).prompt_id, "job-42");
    assert.deepEqual(submittedBody.steps[0].input.loras, { "urn:air:sdxl:lora:civitai:111@222": 0.75 });

    const rHist = await worker.fetch(new Request("https://w.example.com/tavern/t/tok123/history/job-42"), env);
    const hist = await rHist.json();
    assert.equal(hist["job-42"].outputs["1"].images[0].filename, "job-42.webp");

    const rView = await worker.fetch(new Request("https://w.example.com/tavern/t/tok123/view?filename=job-42.webp"), env);
    assert.equal(rView.status, 200);
    assert.equal(rView.headers.get("Content-Type"), "image/webp");
  } finally {
    globalThis.fetch = origFetch;
  }
});
