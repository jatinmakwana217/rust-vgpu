/**
 * RustVGPU-9 Cloud AI Studio — Complete Self-Hosted Cloudflare Worker
 *
 * Full-stack serverless website + OpenAI-compatible API running on Cloudflare's global edge:
 *  - GET  /                        Full Studio Web App:
 *                                    1. AI Coding Agent (multi-model, multi-turn refine, presets, live HTML preview, copy/download/pop-out)
 *                                    2. Image Generator (FLUX.1 Schnell, SDXL, SDXL Lightning, negative prompt, gallery, PNG download)
 *                                    3. Multi-Model Chat (full conversation history, system prompt, temperature, copy)
 *                                    4. RAG Embeddings Search (BGE embeddings + live cosine similarity ranking)
 *                                    5. vGPU Status & Benchmarks (live Cloudflare registry + RustVGPU-9 origin tunnel bridge)
 *                                    6. API Explorer (copy-paste curl, Python, JS snippets)
 *  - GET  /health                  Health check
 *  - GET  /v1/models               OpenAI-compatible model catalog (+ optional origin RustVGPU-9)
 *  - GET  /v1/gpu/status           Live status & optional RustVGPU-9 VRAM telemetry
 *  - POST /v1/gpu/benchmark        Proxies live SGEMM/Q8/Q4_0/F16C/VecFMA/FusedGELU/Conv2D/CosineSim benchmarks to origin RustVGPU-9
 *  - POST /v1/chat/completions     OpenAI-compatible chat & coding completions
 *  - POST /v1/images/generations   OpenAI-compatible image generation (Workers AI or origin RustVGPU-9)
 *  - POST /v1/embeddings           OpenAI-compatible text embeddings (BGE)
 */

const CHAT_MODELS = [
  {
    id: "@cf/qwen/qwen2.5-coder-32b-instruct",
    label: "Qwen2.5-Coder 32B Instruct (Best Coding)",
    category: "coding",
  },
  {
    id: "@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
    label: "DeepSeek-R1 Distill Qwen 32B (Reasoning)",
    category: "reasoning",
  },
  {
    id: "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    label: "Llama 3.3 70B Instruct FP8 Fast (General)",
    category: "chat",
  },
  {
    id: "@cf/meta/llama-3.1-8b-instruct-fast",
    label: "Llama 3.1 8B Instruct Fast (Fastest)",
    category: "fast",
  },
  {
    id: "@cf/qwen/qwq-32b",
    label: "QwQ 32B (Deep Thinking)",
    category: "reasoning",
  },
];

const IMAGE_MODELS = [
  {
    id: "@cf/black-forest-labs/flux-1-schnell",
    label: "FLUX.1 Schnell (Fast High Quality)",
    defaultSteps: 4,
    maxSteps: 8,
  },
  {
    id: "@cf/stabilityai/stable-diffusion-xl-base-1.0",
    label: "Stable Diffusion XL Base 1.0",
    defaultSteps: 20,
    maxSteps: 20,
  },
  {
    id: "@cf/bytedance/stable-diffusion-xl-lightning",
    label: "SDXL Lightning (4-step)",
    defaultSteps: 4,
    maxSteps: 8,
  },
];

const EMBED_MODELS = [
  {
    id: "@cf/baai/bge-base-en-v1.5",
    label: "BGE Base EN v1.5 (768-dim)",
    dims: 768,
  },
  {
    id: "@cf/baai/bge-small-en-v1.5",
    label: "BGE Small EN v1.5 (384-dim)",
    dims: 384,
  },
];

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
};

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    try {
      if (request.method === "GET" && (path === "/" || path === "/index.html")) {
        return new Response(renderStudioHtml(env), {
          headers: { "Content-Type": "text/html; charset=utf-8", ...CORS_HEADERS },
        });
      }

      if (request.method === "GET" && path === "/health") {
        return jsonResponse({
          status: "ok",
          service: "rust-vgpu-cloudflare-studio",
          version: "0.9.0",
          runtime: "cloudflare-workers-ai",
          api_key_required: Boolean(env.API_KEY),
          origin_vgpu_configured: Boolean(env.ORIGIN_VGPU_URL),
        });
      }

      if (request.method === "GET" && path === "/v1/models") {
        const data = [
          ...CHAT_MODELS.map((m) => ({
            id: m.id,
            object: "model",
            owned_by: "cloudflare-workers-ai",
            type: m.category,
          })),
          ...IMAGE_MODELS.map((m) => ({
            id: m.id,
            object: "model",
            owned_by: "cloudflare-workers-ai",
            type: "image",
          })),
          ...EMBED_MODELS.map((m) => ({
            id: m.id,
            object: "model",
            owned_by: "cloudflare-workers-ai",
            type: "embedding",
          })),
        ];
        if (env.ORIGIN_VGPU_URL) {
          data.push({
            id: "origin-rust-vgpu",
            object: "model",
            owned_by: "rust-vgpu-origin",
            type: "bridge-chat",
          });
          data.push({
            id: "origin-rust-vgpu-image",
            object: "model",
            owned_by: "rust-vgpu-origin",
            type: "bridge-image",
          });
        }
        return jsonResponse({ object: "list", data });
      }

      if (request.method === "GET" && path === "/v1/gpu/status") {
        let origin = null;
        let originError = null;
        if (env.ORIGIN_VGPU_URL) {
          try {
            const originRes = await fetch(
              `${trimSlash(env.ORIGIN_VGPU_URL)}/v1/gpu/status`,
              { headers: { Accept: "application/json" } }
            );
            if (originRes.ok) {
              origin = await originRes.json();
            } else {
              originError = `Origin returned HTTP ${originRes.status}`;
            }
          } catch (e) {
            originError = e instanceof Error ? e.message : String(e);
          }
        }
        return jsonResponse({
          mode: origin ? "cloudflare+origin" : "cloudflare-workers-ai",
          version: "0.9.0",
          device: "Cloudflare Workers AI (Global Serverless GPUs)",
          api_key_required: Boolean(env.API_KEY),
          origin_vgpu_configured: Boolean(env.ORIGIN_VGPU_URL),
          origin,
          origin_error: originError,
          chat_models: CHAT_MODELS,
          image_models: IMAGE_MODELS,
          embed_models: EMBED_MODELS,
        });
      }

      // Optional API key gate for POST endpoints when API_KEY secret is set
      if (request.method === "POST" && env.API_KEY) {
        const auth = request.headers.get("Authorization") || "";
        if (auth !== `Bearer ${env.API_KEY}`) {
          return jsonResponse({ error: { message: "Unauthorized — set a valid Bearer API_KEY" } }, 401);
        }
      }

      if (request.method === "POST" && path === "/v1/gpu/benchmark") {
        if (!env.ORIGIN_VGPU_URL) {
          return jsonResponse(
            {
              error: {
                message:
                  "Live RustVGPU-9 benchmarks require ORIGIN_VGPU_URL to be bridged via scripts/cloudflare_tunnel.sh.",
              },
            },
            400
          );
        }
        const originRes = await fetch(`${trimSlash(env.ORIGIN_VGPU_URL)}/v1/gpu/benchmark`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
        });
        const text = await originRes.text();
        return new Response(text, {
          status: originRes.status,
          headers: { "Content-Type": "application/json", ...CORS_HEADERS },
        });
      }

      if (request.method === "POST" && path === "/v1/chat/completions") {
        return await handleChat(request, env);
      }

      if (request.method === "POST" && path === "/v1/images/generations") {
        return await handleImage(request, env);
      }

      if (request.method === "POST" && path === "/v1/embeddings") {
        return await handleEmbeddings(request, env);
      }

      return jsonResponse({ error: { message: "Not found" } }, 404);
    } catch (err) {
      return jsonResponse(
        { error: { message: err instanceof Error ? err.message : String(err) } },
        500
      );
    }
  },
};

function trimSlash(s) {
  return String(s || "").replace(/\/+$/, "");
}

async function parseJsonBody(request) {
  try {
    return await request.json();
  } catch {
    throw new Error("Invalid JSON request body");
  }
}

async function handleChat(request, env) {
  const body = await parseJsonBody(request);
  const model = body.model || env.DEFAULT_CHAT_MODEL || CHAT_MODELS[0].id;

  // Optional pass-through to your self-hosted RustVGPU-9 + llama-server via Cloudflare Tunnel
  if (model === "origin-rust-vgpu" && env.ORIGIN_VGPU_URL) {
    const res = await fetch(`${trimSlash(env.ORIGIN_VGPU_URL)}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, stream: false }),
    });
    const text = await res.text();
    return new Response(text, {
      status: res.status,
      headers: { "Content-Type": "application/json", ...CORS_HEADERS },
    });
  }

  if (!env.AI) {
    return jsonResponse(
      { error: { message: "Cloudflare AI binding 'AI' is not configured. Check wrangler.toml [ai]." } },
      500
    );
  }

  const messages =
    Array.isArray(body.messages) && body.messages.length > 0
      ? body.messages
      : [{ role: "user", content: body.prompt || "Hello" }];

  const maxTokens = Math.min(Math.max(Number(body.max_tokens) || 1024, 1), 4096);
  const temperature = Math.min(Math.max(Number(body.temperature ?? 0.2), 0), 2);

  const started = Date.now();
  const result = await env.AI.run(model, {
    messages,
    max_tokens: maxTokens,
    temperature,
  });
  const latencyMs = Date.now() - started;

  const content =
    typeof result === "string"
      ? result
      : result?.response ?? result?.choices?.[0]?.message?.content ?? JSON.stringify(result);

  return jsonResponse({
    id: `chatcmpl-cf-${started}`,
    object: "chat.completion",
    created: Math.floor(started / 1000),
    model,
    choices: [
      {
        index: 0,
        message: { role: "assistant", content },
        finish_reason: "stop",
      },
    ],
    usage: result?.usage || { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
    cloudflare_telemetry: { latency_ms: latencyMs, backend: "cloudflare-workers-ai" },
  });
}

async function handleImage(request, env) {
  const body = await parseJsonBody(request);
  const model = body.model || env.DEFAULT_IMAGE_MODEL || IMAGE_MODELS[0].id;

  // Optional pass-through to self-hosted RustVGPU-9 Causal-MMDiT RGBA PNG generator
  if (model === "origin-rust-vgpu-image" && env.ORIGIN_VGPU_URL) {
    const res = await fetch(`${trimSlash(env.ORIGIN_VGPU_URL)}/v1/images/generations`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    return new Response(text, {
      status: res.status,
      headers: { "Content-Type": "application/json", ...CORS_HEADERS },
    });
  }

  if (!env.AI) {
    return jsonResponse(
      { error: { message: "Cloudflare AI binding 'AI' is not configured. Check wrangler.toml [ai]." } },
      500
    );
  }

  const prompt = String(body.prompt || "futuristic glowing rust chip, studio lighting");
  const negativePrompt = body.negative_prompt ? String(body.negative_prompt) : undefined;
  const started = Date.now();

  let inputs;
  if (model.includes("flux")) {
    inputs = {
      prompt,
      steps: Math.min(Math.max(Number(body.steps) || 4, 1), 8),
    };
  } else {
    inputs = {
      prompt,
      num_steps: Math.min(Math.max(Number(body.steps) || 20, 1), 20),
    };
    if (negativePrompt) inputs.negative_prompt = negativePrompt;
  }

  const output = await env.AI.run(model, inputs);
  const latencyMs = Date.now() - started;

  let b64 = "";
  if (typeof output?.image === "string") {
    b64 = output.image;
  } else {
    const bytes = new Uint8Array(await new Response(output).arrayBuffer());
    b64 = bytesToBase64(bytes);
  }

  return jsonResponse({
    created: Math.floor(started / 1000),
    model,
    data: [{ b64_json: b64 }],
    cloudflare_telemetry: { latency_ms: latencyMs, backend: "cloudflare-workers-ai" },
  });
}

async function handleEmbeddings(request, env) {
  const body = await parseJsonBody(request);
  if (!env.AI) {
    return jsonResponse(
      { error: { message: "Cloudflare AI binding 'AI' is not configured. Check wrangler.toml [ai]." } },
      500
    );
  }
  const model = body.model || env.DEFAULT_EMBED_MODEL || EMBED_MODELS[0].id;
  const input = Array.isArray(body.input) ? body.input.map(String) : [String(body.input || "")];
  const started = Date.now();
  const result = await env.AI.run(model, { text: input });
  const latencyMs = Date.now() - started;
  const vectors = result?.data || [];
  return jsonResponse({
    object: "list",
    model,
    data: vectors.map((embedding, index) => ({
      object: "embedding",
      index,
      embedding,
    })),
    cloudflare_telemetry: { latency_ms: latencyMs, backend: "cloudflare-workers-ai" },
  });
}

function bytesToBase64(bytes) {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function jsonResponse(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS },
  });
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderStudioHtml(env) {
  const appName = escapeHtml(env.APP_NAME || "RustVGPU-9 Cloud AI Studio");
  const hasOrigin = Boolean(env.ORIGIN_VGPU_URL);

  const chatModels = hasOrigin
    ? [...CHAT_MODELS, { id: "origin-rust-vgpu", label: "Origin RustVGPU-9 (Self-Hosted Tunnel)" }]
    : CHAT_MODELS;
  const imgModels = hasOrigin
    ? [...IMAGE_MODELS, { id: "origin-rust-vgpu-image", label: "Origin RustVGPU-9 Causal-MMDiT (RGBA PNG)" }]
    : IMAGE_MODELS;

  const chatOptions = chatModels
    .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)}</option>`)
    .join("");
  const imgOptions = imgModels
    .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)}</option>`)
    .join("");
  const embedOptions = EMBED_MODELS.map(
    (m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.label)}</option>`
  ).join("");

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>${appName}</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #070b12;
    --card: #101724;
    --card2: #0b111c;
    --border: #1e2c42;
    --text: #e8eef7;
    --muted: #8ea3bf;
    --accent: #4da3ff;
    --accent2: #7c5cff;
    --ok: #38d39f;
    --warn: #fbbf24;
    --err: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(circle at 15% 0%, #122038 0%, var(--bg) 45%);
    color: var(--text);
    min-height: 100vh;
  }
  .wrap { max-width: 1280px; margin: 0 auto; padding: 20px; }
  header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 24px; letter-spacing: -0.02em; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .badges { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .pill { font-size: 11px; font-weight: 700; color: var(--ok); border: 1px solid #1e5f4b; background: #0b261f; padding: 4px 10px; border-radius: 999px; letter-spacing: 0.03em; }
  .pill.sec { color: var(--accent); border-color: #264873; background: #0c1d33; }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
  .tab { background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 9px 14px; border-radius: 9px; cursor: pointer; font-weight: 600; font-size: 13px; transition: .15s; }
  .tab:hover { border-color: var(--accent); }
  .tab.active { background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; border-color: transparent; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; margin-bottom: 16px; box-shadow: 0 10px 30px rgba(0,0,0,.22); }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
  .split { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .grid3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
  @media (max-width: 900px) { .split { grid-template-columns: 1fr; } }
  select, textarea, input[type=text], input[type=password], input[type=number] {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-family: inherit; font-size: 13px;
  }
  textarea { width: 100%; min-height: 76px; resize: vertical; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .codebox { min-height: 490px; font-size: 12px; line-height: 1.48; tab-size: 2; }
  iframe { width: 100%; height: 490px; border: 1px solid var(--border); border-radius: 10px; background: #fff; }
  .btn { background: linear-gradient(135deg, var(--accent), #2e7fe0); color: #fff; border: none; border-radius: 8px; padding: 8px 15px; font-weight: 700; font-size: 13px; cursor: pointer; }
  .btn.sec { background: #182336; color: var(--text); border: 1px solid var(--border); }
  .btn.ok { background: #145b43; color: #d8ffef; border: 1px solid #228463; }
  .btn:disabled { opacity: .5; cursor: wait; }
  .status { font-size: 12px; color: var(--muted); margin: 6px 0 10px; min-height: 18px; }
  .status.err { color: var(--err); }
  .status.ok { color: var(--ok); }
  pre { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; overflow: auto; white-space: pre-wrap; font-size: 12px; line-height: 1.5; margin: 0; }
  .hide { display: none; }
  .stat { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .stat .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .stat .v { font-size: 18px; font-weight: 800; margin-top: 4px; }
  .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; margin-top: 12px; }
  .gallery-item { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 8px; }
  .gallery-item img { width: 100%; border-radius: 8px; display: block; }
  .gallery-item .cap { font-size: 11px; color: var(--muted); margin-top: 6px; word-break: break-word; }
  .chat-log { max-height: 430px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; margin: 12px 0; padding-right: 4px; }
  .msg { padding: 10px 13px; border-radius: 10px; border: 1px solid var(--border); font-size: 13px; line-height: 1.55; white-space: pre-wrap; }
  .msg.user { background: #14243d; border-color: #264873; align-self: flex-end; max-width: 85%; }
  .msg.assistant { background: var(--card2); align-self: flex-start; max-width: 92%; }
  .msg .role { font-size: 10px; font-weight: 800; text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }
  .bar-bg { height: 8px; background: #182336; border-radius: 999px; overflow: hidden; margin-top: 6px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--ok)); }
  .key-bar { display: flex; gap: 8px; align-items: center; font-size: 12px; color: var(--muted); }
  label.small { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 6px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>${appName}</h1>
      <div class="sub">Self-Hosted on Cloudflare Workers AI • Coding Agent • FLUX / SDXL Images • Multi-Model Chat • RAG Embeddings • RustVGPU-9 Bridge</div>
    </div>
    <div class="badges">
      <span class="pill">CLOUDFLARE EDGE ONLINE</span>
      <span class="pill sec">${hasOrigin ? "ORIGIN BRIDGE CONNECTED" : "SERVERLESS MODE"}</span>
    </div>
  </header>

  <div class="row" style="justify-content:space-between; margin-bottom:14px;">
    <div class="tabs" style="margin:0;">
      <button class="tab active" data-tab="agent">AI Coding Agent</button>
      <button class="tab" data-tab="image">Image Generator</button>
      <button class="tab" data-tab="chat">Multi-Model Chat</button>
      <button class="tab" data-tab="rag">RAG Embeddings</button>
      <button class="tab" data-tab="status">vGPU & Status</button>
      <button class="tab" data-tab="api">API Explorer</button>
    </div>
    <div class="key-bar">
      <input id="apiKeyInput" type="password" placeholder="Optional API_KEY" style="width:155px;" />
      <button class="btn sec" id="saveKeyBtn" style="padding:7px 10px;">Save</button>
    </div>
  </div>

  <!-- 1. AI CODING AGENT -->
  <section id="tab-agent" class="card">
    <div class="row">
      <select id="agentModel">${chatOptions}</select>
      <select id="agentMode">
        <option value="html">Web App (HTML/CSS/JS + Live Preview)</option>
        <option value="python">Python Script</option>
        <option value="rust">Rust Program (std-only)</option>
        <option value="js">JavaScript Module</option>
      </select>
      <select id="agentPreset">
        <option value="">Load Preset Prompt...</option>
        <option value="Build a sleek dark-mode Pomodoro timer web app with start/pause/reset, session counter, sound toggle, and SVG circular progress ring.">Pomodoro Timer</option>
        <option value="Build an interactive HTML5 canvas particle constellation background with mouse repulsion, color presets, FPS counter, and sliders for speed and density.">Particle Constellation</option>
        <option value="Build a responsive Kanban task board with To Do, In Progress, Done columns, drag-and-drop cards, add/delete, and localStorage persistence.">Kanban Board</option>
        <option value="Build a live Markdown editor and previewer split pane with formatting toolbar, word count, dark mode, and export to HTML button.">Markdown Studio</option>
        <option value="Build a scientific calculator with history log, keyboard support, trig/log functions, and sleek glassmorphism design.">Scientific Calculator</option>
      </select>
      <button class="btn" id="agentBtn">Generate Full Code</button>
      <button class="btn ok" id="refineBtn">Refine Current Code</button>
      <button class="btn sec" id="refreshBtn">Run Preview</button>
      <button class="btn sec" id="popoutBtn">Pop Out</button>
      <button class="btn sec" id="copyCodeBtn">Copy</button>
      <button class="btn sec" id="dlBtn">Download</button>
    </div>
    <textarea id="agentPrompt" placeholder="Describe the app to generate, or describe changes to refine the current code...">Build a sleek dark-mode Pomodoro timer web app with start/pause/reset, session counter, and smooth circular progress ring.</textarea>
    <div class="status" id="agentStatus">Ready. Generate full single-file code and preview HTML/CSS/JS live on the right.</div>
    <div class="split">
      <textarea id="codeOut" class="codebox" placeholder="Full generated code appears here (editable)..."></textarea>
      <iframe id="preview" sandbox="allow-scripts allow-forms allow-modals"></iframe>
    </div>
  </section>

  <!-- 2. IMAGE GENERATOR -->
  <section id="tab-image" class="card hide">
    <div class="row">
      <select id="imgModel">${imgOptions}</select>
      <label class="small">Steps <input id="imgSteps" type="number" min="1" max="20" value="4" style="width:70px" /></label>
      <button class="btn" id="imgBtn">Generate Image</button>
      <button class="btn sec" id="dlImgBtn">Download Latest PNG</button>
      <button class="btn sec" id="clearGalleryBtn">Clear Gallery</button>
    </div>
    <textarea id="imgPrompt" placeholder="Describe your image...">futuristic transparent glass microchip glowing neon blue on a dark studio desk, ultra detailed, photorealistic</textarea>
    <input id="imgNegPrompt" type="text" placeholder="Optional negative prompt (for SDXL models)..." style="width:100%; margin-top:8px;" />
    <div class="status" id="imgStatus">Ready. Powered by FLUX.1 Schnell & SDXL on Cloudflare Workers AI.</div>
    <div id="imgLatest"></div>
    <div class="gallery" id="imgGallery"></div>
  </section>

  <!-- 3. MULTI-MODEL CHAT -->
  <section id="tab-chat" class="card hide">
    <div class="row">
      <select id="chatModel">${chatOptions}</select>
      <label class="small">Temp <input id="chatTemp" type="number" min="0" max="2" step="0.1" value="0.2" style="width:68px" /></label>
      <label class="small">Max tokens <input id="chatMaxTokens" type="number" min="64" max="4096" step="64" value="1024" style="width:82px" /></label>
      <button class="btn sec" id="clearChatBtn">Clear History</button>
      <button class="btn sec" id="copyChatBtn">Copy Last Reply</button>
    </div>
    <input id="chatSystem" type="text" value="You are a concise, expert systems and AI engineer." style="width:100%;" placeholder="System prompt..." />
    <div class="chat-log" id="chatLog"></div>
    <div class="row" style="margin-bottom:0;">
      <textarea id="chatPrompt" style="flex:1; min-height:64px;" placeholder="Ask anything (supports multi-turn history)...">Explain how RustVGPU-9 hits 105 GOPS INT8 and 89 GFLOPS FP32 on a 4-core CPU with AVX2+FMA.</textarea>
      <button class="btn" id="chatBtn" style="height:64px; padding:0 22px;">Send</button>
    </div>
    <div class="status" id="chatStatus">Ready.</div>
  </section>

  <!-- 4. RAG EMBEDDINGS -->
  <section id="tab-rag" class="card hide">
    <div class="row">
      <select id="embedModel">${embedOptions}</select>
      <button class="btn" id="ragBtn">Embed & Rank Similarity</button>
    </div>
    <input id="ragQuery" type="text" value="How does sparse paged VRAM reduce physical RAM usage?" style="width:100%; margin-bottom:10px;" placeholder="Search query..." />
    <textarea id="ragDocs" style="min-height:130px;" placeholder="One document per line...">RustVGPU uses 2 MiB sparse demand-paged virtual VRAM so untouched pages consume zero physical RAM.
AVX2+FMA packed 6x16 SGEMM keeps C accumulators in YMM registers to reach 89+ GFLOPS on a 4-core Xeon.
Cloudflare Workers AI runs Qwen2.5-Coder 32B, DeepSeek-R1, Llama 3.3 70B, FLUX.1, and SDXL globally.
Q4_0 4-bit block quantization compresses LLM weights 7.11x compared to FP32.</textarea>
    <div class="status" id="ragStatus">Ready. Computes real embeddings on Cloudflare Workers AI and ranks via cosine similarity.</div>
    <div id="ragResults"></div>
  </section>

  <!-- 5. STATUS & BENCHMARKS -->
  <section id="tab-status" class="card hide">
    <div class="row">
      <button class="btn" id="refreshStatusBtn">Refresh Status</button>
      <button class="btn ok" id="runBenchBtn">Run Live Origin Benchmark</button>
    </div>
    <div class="grid3" id="statusCards"></div>
    <div class="status" id="statusMsg">Click Refresh Status to inspect live edge & origin telemetry.</div>
    <pre id="statusRaw">Loading...</pre>
  </section>

  <!-- 6. API EXPLORER -->
  <section id="tab-api" class="card hide">
    <div class="row">
      <button class="btn sec" id="copyCurlBtn">Copy cURL</button>
      <button class="btn sec" id="copyPyBtn">Copy Python</button>
      <button class="btn sec" id="copyJsBtn">Copy JS</button>
    </div>
    <h3>OpenAI-Compatible Endpoints</h3>
    <pre id="apiList"></pre>
    <h3 style="margin-top:16px;">Quick Examples</h3>
    <pre id="apiExamples"></pre>
  </section>
</div>

<script>
const $ = (id) => document.getElementById(id);
let latestImgDataUrl = "";
let chatHistory = [];
let lastAssistantReply = "";

// Load saved optional API_KEY
$('apiKeyInput').value = localStorage.getItem('rvgpu_api_key') || '';
$('saveKeyBtn').onclick = () => {
  localStorage.setItem('rvgpu_api_key', $('apiKeyInput').value.trim());
  alert('API key saved locally in browser storage.');
};

function authHeaders() {
  const h = { 'Content-Type': 'application/json' };
  const key = ($('apiKeyInput').value || '').trim();
  if (key) h['Authorization'] = 'Bearer ' + key;
  return h;
}

async function apiFetch(url, opts = {}) {
  const r = await fetch(url, opts);
  const text = await r.text();
  let json = null;
  try { json = JSON.parse(text); } catch { json = { raw: text }; }
  if (!r.ok) {
    throw new Error(json?.error?.message || json?.error || ('HTTP ' + r.status + ': ' + text.slice(0, 200)));
  }
  return json;
}

function setStatus(id, text, cls = '') {
  const el = $(id);
  el.textContent = text;
  el.className = 'status' + (cls ? ' ' + cls : '');
}

// Tabs
document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    ['agent','image','chat','rag','status','api'].forEach(id => {
      $('tab-' + id).classList.toggle('hide', id !== btn.dataset.tab);
    });
    if (btn.dataset.tab === 'status') loadStatus();
    if (btn.dataset.tab === 'api') renderApiDocs();
  };
});

// Code Agent helpers
$('agentPreset').onchange = (e) => {
  if (e.target.value) $('agentPrompt').value = e.target.value;
};

function extractCode(text) {
  const m = [...text.matchAll(/\`\`\`(?:[a-zA-Z0-9_+-]*)\\s*\\n([\\s\\S]*?)\`\`\`/g)];
  if (m.length) return m.sort((a,b) => b[1].length - a[1].length)[0][1].trim();
  const u = text.match(/\`\`\`(?:[a-zA-Z0-9_+-]*)\\s*\\n([\\s\\S]*)$/);
  return u ? u[1].trim() : text.trim();
}

function modeExt(mode) {
  return mode === 'html' ? '.html' : mode === 'python' ? '.py' : mode === 'js' ? '.js' : '.rs';
}

function modeSystem(mode) {
  if (mode === 'html') return 'You are an expert frontend engineer. Output ONE complete, self-contained HTML5 file with inline <style> and <script> inside a single \`\`\`html code block. No truncation.';
  if (mode === 'python') return 'You are an expert Python engineer. Output ONE complete, runnable Python 3 script inside a single \`\`\`python code block.';
  if (mode === 'js') return 'You are an expert JavaScript engineer. Output ONE complete ES module script inside a single \`\`\`javascript code block.';
  return 'You are an expert Rust engineer. Output ONE complete std-only Rust file with fn main() inside a single \`\`\`rust code block.';
}

function updatePreview() {
  const mode = $('agentMode').value;
  const code = $('codeOut').value;
  const frame = $('preview');
  frame.srcdoc = mode === 'html'
    ? code
    : '<html><body style="font-family:ui-monospace,monospace;padding:22px;background:#0b111c;color:#e8eef7"><h3>' + mode.toUpperCase() + ' code ready</h3><p>Click <b>Download</b> or <b>Copy</b> to run it locally.</p></body></html>';
}

$('refreshBtn').onclick = updatePreview;
$('popoutBtn').onclick = () => {
  const w = window.open('', '_blank');
  if (w) { w.document.open(); w.document.write($('codeOut').value); w.document.close(); }
};
$('copyCodeBtn').onclick = async () => {
  await navigator.clipboard.writeText($('codeOut').value);
  setStatus('agentStatus', 'Copied code to clipboard.', 'ok');
};
$('dlBtn').onclick = () => {
  const ext = modeExt($('agentMode').value);
  const blob = new Blob([$('codeOut').value], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'rustvgpu_app' + ext; a.click();
};

async function runAgent(isRefine) {
  const mode = $('agentMode').value;
  const prompt = $('agentPrompt').value.trim();
  const existing = $('codeOut').value.trim();
  if (!prompt) return;
  $('agentBtn').disabled = true;
  $('refineBtn').disabled = true;
  setStatus('agentStatus', isRefine ? 'Refining current code on Cloudflare Workers AI...' : 'Generating full code on Cloudflare Workers AI...');
  try {
    const messages = [{ role: 'system', content: modeSystem(mode) }];
    if (isRefine && existing) {
      messages.push({
        role: 'user',
        content: 'Here is the current code:\\n\\n\`\`\`' + mode + '\\n' + existing + '\\n\`\`\`\\n\\nApply this change and return the FULL updated file:\\n' + prompt
      });
    } else {
      messages.push({ role: 'user', content: prompt });
    }
    const j = await apiFetch('/v1/chat/completions', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify({ model: $('agentModel').value, messages, max_tokens: 3072, temperature: 0.2 })
    });
    const raw = j.choices?.[0]?.message?.content || JSON.stringify(j, null, 2);
    $('codeOut').value = extractCode(raw);
    updatePreview();
    setStatus('agentStatus', 'Done in ' + (j.cloudflare_telemetry?.latency_ms || 0) + ' ms • ' + (j.model || ''), 'ok');
  } catch (err) {
    setStatus('agentStatus', 'Error: ' + err.message, 'err');
  } finally {
    $('agentBtn').disabled = false;
    $('refineBtn').disabled = false;
  }
}

$('agentBtn').onclick = () => runAgent(false);
$('refineBtn').onclick = () => runAgent(true);

// Image Generator
$('imgBtn').onclick = async (e) => {
  e.target.disabled = true;
  const prompt = $('imgPrompt').value.trim();
  const model = $('imgModel').value;
  setStatus('imgStatus', 'Generating image on GPU...');
  try {
    const j = await apiFetch('/v1/images/generations', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify({
        model,
        prompt,
        negative_prompt: $('imgNegPrompt').value.trim() || undefined,
        steps: Number($('imgSteps').value) || 4
      })
    });
    const b64 = j.data?.[0]?.b64_json;
    if (!b64) throw new Error('No image data returned');
    latestImgDataUrl = 'data:image/png;base64,' + b64;
    $('imgLatest').innerHTML = '<img src="' + latestImgDataUrl + '" style="max-width:512px;width:100%;border-radius:12px;border:1px solid var(--border);margin-top:8px;" />';
    const item = document.createElement('div');
    item.className = 'gallery-item';
    item.innerHTML = '<img src="' + latestImgDataUrl + '" /><div class="cap">' + prompt.replace(/</g,'&lt;').slice(0, 90) + '</div>';
    $('imgGallery').prepend(item);
    setStatus('imgStatus', 'Generated in ' + (j.cloudflare_telemetry?.latency_ms || 0) + ' ms • ' + (j.model || model), 'ok');
  } catch (err) {
    setStatus('imgStatus', 'Error: ' + err.message, 'err');
  } finally {
    e.target.disabled = false;
  }
};

$('dlImgBtn').onclick = () => {
  if (!latestImgDataUrl) return;
  const a = document.createElement('a');
  a.href = latestImgDataUrl; a.download = 'rustvgpu_image.png'; a.click();
};
$('clearGalleryBtn').onclick = () => {
  $('imgGallery').innerHTML = '';
  $('imgLatest').innerHTML = '';
  latestImgDataUrl = '';
};

// Multi-Model Chat
function renderChatLog() {
  const log = $('chatLog');
  log.innerHTML = '';
  chatHistory.forEach(m => {
    const div = document.createElement('div');
    div.className = 'msg ' + (m.role === 'user' ? 'user' : 'assistant');
    const role = document.createElement('div');
    role.className = 'role';
    role.textContent = m.role;
    const body = document.createElement('div');
    body.textContent = m.content;
    div.appendChild(role);
    div.appendChild(body);
    log.appendChild(div);
  });
  log.scrollTop = log.scrollHeight;
}

$('clearChatBtn').onclick = () => { chatHistory = []; renderChatLog(); setStatus('chatStatus', 'History cleared.'); };
$('copyChatBtn').onclick = async () => {
  if (lastAssistantReply) {
    await navigator.clipboard.writeText(lastAssistantReply);
    setStatus('chatStatus', 'Copied last reply.', 'ok');
  }
};

$('chatBtn').onclick = async (e) => {
  const text = $('chatPrompt').value.trim();
  if (!text) return;
  e.target.disabled = true;
  chatHistory.push({ role: 'user', content: text });
  renderChatLog();
  $('chatPrompt').value = '';
  setStatus('chatStatus', 'Thinking...');
  try {
    const sys = $('chatSystem').value.trim();
    const messages = sys ? [{ role: 'system', content: sys }, ...chatHistory] : chatHistory;
    const j = await apiFetch('/v1/chat/completions', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify({
        model: $('chatModel').value,
        messages,
        max_tokens: Number($('chatMaxTokens').value) || 1024,
        temperature: Number($('chatTemp').value) || 0.2
      })
    });
    const reply = j.choices?.[0]?.message?.content || JSON.stringify(j, null, 2);
    lastAssistantReply = reply;
    chatHistory.push({ role: 'assistant', content: reply });
    renderChatLog();
    setStatus('chatStatus', 'Done in ' + (j.cloudflare_telemetry?.latency_ms || 0) + ' ms • ' + (j.model || ''), 'ok');
  } catch (err) {
    setStatus('chatStatus', 'Error: ' + err.message, 'err');
  } finally {
    e.target.disabled = false;
  }
};

// RAG Embeddings + Cosine Similarity
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const d = Math.sqrt(na) * Math.sqrt(nb);
  return d > 0 ? dot / d : 0;
}

$('ragBtn').onclick = async (e) => {
  const query = $('ragQuery').value.trim();
  const docs = $('ragDocs').value.split('\\n').map(s => s.trim()).filter(Boolean);
  if (!query || !docs.length) return;
  e.target.disabled = true;
  setStatus('ragStatus', 'Computing embeddings on Cloudflare Workers AI...');
  try {
    const j = await apiFetch('/v1/embeddings', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify({ model: $('embedModel').value, input: [query, ...docs] })
    });
    const qVec = j.data[0].embedding;
    const ranked = docs.map((text, idx) => ({
      text,
      score: cosine(qVec, j.data[idx + 1].embedding)
    })).sort((a, b) => b.score - a.score);
    const wrap = $('ragResults');
    wrap.innerHTML = '';
    ranked.forEach((item, i) => {
      const pct = Math.max(0, Math.min(100, item.score * 100));
      const div = document.createElement('div');
      div.className = 'stat';
      div.style.marginTop = '8px';
      div.innerHTML = '<div class="k">#' + (i + 1) + ' • Cosine Similarity: ' + item.score.toFixed(4) + '</div>'
        + '<div style="margin-top:4px;font-size:13px;">' + item.text.replace(/</g,'&lt;') + '</div>'
        + '<div class="bar-bg"><div class="bar-fill" style="width:' + pct.toFixed(1) + '%"></div></div>';
      wrap.appendChild(div);
    });
    setStatus('ragStatus', 'Ranked ' + docs.length + ' docs (' + qVec.length + '-dim) in ' + (j.cloudflare_telemetry?.latency_ms || 0) + ' ms.', 'ok');
  } catch (err) {
    setStatus('ragStatus', 'Error: ' + err.message, 'err');
  } finally {
    e.target.disabled = false;
  }
};

// Status & Benchmarks
async function loadStatus() {
  setStatus('statusMsg', 'Fetching /v1/gpu/status...');
  try {
    const j = await apiFetch('/v1/gpu/status');
    $('statusRaw').textContent = JSON.stringify(j, null, 2);
    const cards = [
      ['Mode', j.mode],
      ['Version', 'v' + (j.version || '0.9.0')],
      ['Chat Models', (j.chat_models || []).length],
      ['Image Models', (j.image_models || []).length],
      ['Embed Models', (j.embed_models || []).length],
      ['Origin Bridge', j.origin ? (j.origin.device || 'Connected') : (j.origin_vgpu_configured ? 'Offline' : 'Not set')],
    ];
    if (j.origin) {
      cards.push(['Origin VRAM Peak', ((j.origin.vram_peak_used_bytes || 0) / (1024*1024)).toFixed(1) + ' MiB']);
      cards.push(['Origin Frag', (((j.origin.vram_fragmentation_ratio || 0)) * 100).toFixed(2) + '%']);
    }
    $('statusCards').innerHTML = cards.map(([k, v]) =>
      '<div class="stat"><div class="k">' + k + '</div><div class="v">' + String(v).replace(/</g,'&lt;') + '</div></div>'
    ).join('');
    setStatus('statusMsg', 'Updated.', 'ok');
  } catch (err) {
    setStatus('statusMsg', 'Error: ' + err.message, 'err');
  }
}

$('refreshStatusBtn').onclick = loadStatus;
$('runBenchBtn').onclick = async (e) => {
  e.target.disabled = true;
  setStatus('statusMsg', 'Running live RustVGPU-9 benchmarks on origin...');
  try {
    const j = await apiFetch('/v1/gpu/benchmark', { method: 'POST', headers: authHeaders() });
    $('statusRaw').textContent = JSON.stringify(j, null, 2);
    setStatus('statusMsg', 'Benchmark complete!', 'ok');
  } catch (err) {
    setStatus('statusMsg', err.message, 'err');
  } finally {
    e.target.disabled = false;
  }
};

// API Explorer
function renderApiDocs() {
  const origin = window.location.origin;
  $('apiList').textContent = [
    'GET  ' + origin + '/health',
    'GET  ' + origin + '/v1/models',
    'GET  ' + origin + '/v1/gpu/status',
    'POST ' + origin + '/v1/gpu/benchmark       (requires ORIGIN_VGPU_URL)',
    'POST ' + origin + '/v1/chat/completions',
    'POST ' + origin + '/v1/images/generations',
    'POST ' + origin + '/v1/embeddings',
  ].join('\\n');

  const curlEx = 'curl ' + origin + '/v1/chat/completions \\\\\\n  -H "Content-Type: application/json" \\\\\\n  -d \\'{"model":"@cf/qwen/qwen2.5-coder-32b-instruct","messages":[{"role":"user","content":"Write hello world in Rust"}]}\\'';
  const pyEx = 'from openai import OpenAI\\nclient = OpenAI(base_url="' + origin + '/v1", api_key="cf-key")\\nres = client.chat.completions.create(model="@cf/qwen/qwen2.5-coder-32b-instruct", messages=[{"role":"user","content":"Hello"}])\\nprint(res.choices[0].message.content)';
  const jsEx = 'const res = await fetch("' + origin + '/v1/chat/completions", {\\n  method: "POST",\\n  headers: { "Content-Type": "application/json" },\\n  body: JSON.stringify({ model: "@cf/qwen/qwen2.5-coder-32b-instruct", messages: [{ role: "user", content: "Hello" }] })\\n});\\nconsole.log(await res.json());';
  $('apiExamples').textContent = '# cURL\\n' + curlEx + '\\n\\n# Python (OpenAI SDK)\\n' + pyEx + '\\n\\n# JavaScript\\n' + jsEx;
  $('copyCurlBtn').onclick = () => navigator.clipboard.writeText(curlEx);
  $('copyPyBtn').onclick = () => navigator.clipboard.writeText(pyEx);
  $('copyJsBtn').onclick = () => navigator.clipboard.writeText(jsEx);
}
</script>
</body>
</html>`;
}
