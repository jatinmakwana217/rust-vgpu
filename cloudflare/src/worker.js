/**
 * RustVGPU Cloud AI Studio — Full-Stack Cloudflare Worker
 *
 * Hosts on Cloudflare's global edge with zero dedicated servers:
 *  - GET  /                      Full AI Coding Agent Studio UI (live HTML preview + image gen + chat)
 *  - GET  /health                Health check
 *  - GET  /v1/models             OpenAI-compatible catalog of Workers AI models (+ optional origin RustVGPU)
 *  - GET  /v1/gpu/status         Status / model registry JSON
 *  - POST /v1/chat/completions   OpenAI-compatible chat/coding completions (Qwen2.5-Coder, Llama, DeepSeek-R1)
 *  - POST /v1/images/generations   OpenAI-compatible image generation (FLUX.1 Schnell / SDXL)
 *  - POST /v1/embeddings         OpenAI-compatible text embeddings (BGE)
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
  },
  {
    id: "@cf/stabilityai/stable-diffusion-xl-base-1.0",
    label: "Stable Diffusion XL Base 1.0",
  },
  {
    id: "@cf/bytedance/stable-diffusion-xl-lightning",
    label: "SDXL Lightning (4-step)",
  },
];

const EMBED_MODELS = [
  {
    id: "@cf/baai/bge-base-en-v1.5",
    label: "BGE Base EN v1.5 (768-dim)",
  },
  {
    id: "@cf/baai/bge-small-en-v1.5",
    label: "BGE Small EN v1.5 (384-dim)",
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
      if (request.method === "GET" && path === "/") {
        return new Response(renderStudioHtml(env), {
          headers: { "Content-Type": "text/html; charset=utf-8", ...CORS_HEADERS },
        });
      }

      if (request.method === "GET" && path === "/health") {
        return jsonResponse({
          status: "ok",
          service: "rust-vgpu-cloudflare-studio",
          runtime: "cloudflare-workers-ai",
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
            type: "bridge",
          });
        }
        return jsonResponse({ object: "list", data });
      }

      if (request.method === "GET" && path === "/v1/gpu/status") {
        if (env.ORIGIN_VGPU_URL) {
          const originRes = await fetch(`${env.ORIGIN_VGPU_URL.replace(/\/$/, "")}/v1/gpu/status`);
          if (originRes.ok) {
            const originJson = await originRes.json();
            return jsonResponse({ mode: "cloudflare+origin", origin: originJson, cloudflare_models: { chat: CHAT_MODELS, image: IMAGE_MODELS, embeddings: EMBED_MODELS } });
          }
        }
        return jsonResponse({
          mode: "cloudflare-workers-ai",
          device: "Cloudflare Workers AI (Global Serverless GPUs)",
          origin_vgpu_configured: Boolean(env.ORIGIN_VGPU_URL),
          chat_models: CHAT_MODELS,
          image_models: IMAGE_MODELS,
          embed_models: EMBED_MODELS,
        });
      }

      // Optional API key gate for POST endpoints when API_KEY secret is set
      if (request.method === "POST" && env.API_KEY) {
        const auth = request.headers.get("Authorization") || "";
        if (auth !== `Bearer ${env.API_KEY}`) {
          return jsonResponse({ error: { message: "Unauthorized" } }, 401);
        }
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

async function handleChat(request, env) {
  const body = await request.json();
  const model = body.model || env.DEFAULT_CHAT_MODEL || CHAT_MODELS[0].id;

  // Optional pass-through to your local/VM RustVGPU server via Cloudflare Tunnel
  if (model === "origin-rust-vgpu" && env.ORIGIN_VGPU_URL) {
    const res = await fetch(`${env.ORIGIN_VGPU_URL.replace(/\/$/, "")}/v1/chat/completions`, {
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
    return jsonResponse({ error: { message: "Cloudflare AI binding 'AI' is not configured." } }, 500);
  }

  const messages = Array.isArray(body.messages) && body.messages.length > 0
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
  const body = await request.json();
  if (!env.AI) {
    return jsonResponse({ error: { message: "Cloudflare AI binding 'AI' is not configured." } }, 500);
  }

  const model = body.model || env.DEFAULT_IMAGE_MODEL || IMAGE_MODELS[0].id;
  const prompt = body.prompt || "futuristic glowing rust chip, studio lighting";
  const steps = Math.min(Math.max(Number(body.steps) || 4, 1), 8);

  const started = Date.now();
  const inputs = model.includes("flux")
    ? { prompt, steps }
    : { prompt, num_steps: Math.min(Math.max(Number(body.steps) || 20, 1), 20) };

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
  const body = await request.json();
  if (!env.AI) {
    return jsonResponse({ error: { message: "Cloudflare AI binding 'AI' is not configured." } }, 500);
  }
  const model = body.model || env.DEFAULT_EMBED_MODEL || EMBED_MODELS[0].id;
  const input = Array.isArray(body.input) ? body.input : [String(body.input || "")];
  const result = await env.AI.run(model, { text: input });
  const vectors = result?.data || [];
  return jsonResponse({
    object: "list",
    model,
    data: vectors.map((embedding, index) => ({
      object: "embedding",
      index,
      embedding,
    })),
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

function renderStudioHtml(env) {
  const appName = env.APP_NAME || "RustVGPU Cloud AI Studio";
  const chatOptions = CHAT_MODELS.map(
    (m) => `<option value="${m.id}">${m.label}</option>`
  ).join("");
  const imgOptions = IMAGE_MODELS.map(
    (m) => `<option value="${m.id}">${m.label}</option>`
  ).join("");
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>${appName}</title>
<style>
  :root { color-scheme: dark; --bg:#0b0f17; --card:#131a26; --border:#233044; --text:#e6edf7; --muted:#8fa3bf; --accent:#4da3ff; --ok:#38d39f; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:1200px; margin:0 auto; padding:20px; }
  h1 { margin:0; font-size:24px; }
  .sub { color:var(--muted); font-size:13px; margin:4px 0 18px; }
  .tabs { display:flex; gap:8px; margin-bottom:16px; flex-wrap:wrap; }
  .tab { background:var(--card); color:var(--text); border:1px solid var(--border); padding:9px 14px; border-radius:8px; cursor:pointer; font-weight:600; }
  .tab.active { background:var(--accent); color:#071222; border-color:var(--accent); }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:10px; }
  .split { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  @media (max-width:860px) { .split { grid-template-columns:1fr; } }
  select, textarea, input { background:#0d131f; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:9px; font-family:ui-monospace,monospace; }
  textarea { width:100%; min-height:80px; }
  .codebox { min-height:460px; font-size:12px; line-height:1.45; }
  iframe { width:100%; height:460px; border:1px solid var(--border); border-radius:8px; background:#fff; }
  .btn { background:var(--accent); color:#071222; border:none; border-radius:8px; padding:9px 16px; font-weight:700; cursor:pointer; }
  .btn.sec { background:#1e293b; color:var(--text); border:1px solid var(--border); }
  .btn:disabled { opacity:.5; cursor:wait; }
  .pill { font-size:12px; color:var(--ok); border:1px solid #1e5f4b; background:#0d2922; padding:3px 10px; border-radius:999px; }
  pre { background:#0d131f; border:1px solid var(--border); border-radius:8px; padding:12px; overflow:auto; white-space:pre-wrap; font-size:12px; }
  .hide { display:none; }
  img.gen { max-width:512px; width:100%; border-radius:10px; border:1px solid var(--border); margin-top:10px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="row" style="justify-content:space-between">
    <div>
      <h1>${appName}</h1>
      <div class="sub">Global Cloudflare Workers AI • Multi-Model Coding Agent • FLUX / SDXL Image Gen • OpenAI-Compatible API</div>
    </div>
    <span class="pill">CLOUDFLARE EDGE ONLINE</span>
  </div>

  <div class="tabs">
    <button class="tab active" data-tab="agent">AI Coding Agent</button>
    <button class="tab" data-tab="image">Image Generator</button>
    <button class="tab" data-tab="chat">Multi-Model Chat</button>
    <button class="tab" data-tab="api">API Endpoints</button>
  </div>

  <section id="tab-agent" class="card">
    <div class="row">
      <select id="agentModel">${chatOptions}</select>
      <select id="agentMode">
        <option value="html">Web App (HTML/CSS/JS + Live Preview)</option>
        <option value="python">Python Script</option>
        <option value="rust">Rust Program</option>
      </select>
      <button class="btn" id="agentBtn">Generate Full Code</button>
      <button class="btn sec" id="refreshBtn">Refresh Preview</button>
      <button class="btn sec" id="dlBtn">Download</button>
    </div>
    <textarea id="agentPrompt">Build a sleek dark-mode Pomodoro timer web app with start/pause/reset, session counter, and smooth progress ring.</textarea>
    <div class="sub" id="agentStatus">Ready.</div>
    <div class="split">
      <textarea id="codeOut" class="codebox" placeholder="Full generated code appears here (editable)..."></textarea>
      <iframe id="preview" sandbox="allow-scripts allow-forms allow-modals"></iframe>
    </div>
  </section>

  <section id="tab-image" class="card hide">
    <div class="row">
      <select id="imgModel">${imgOptions}</select>
      <input id="imgSteps" type="number" min="1" max="20" value="4" style="width:90px" />
      <button class="btn" id="imgBtn">Generate Image</button>
    </div>
    <textarea id="imgPrompt">futuristic transparent glass microchip glowing neon blue on a dark desk, photorealistic</textarea>
    <div class="sub" id="imgStatus">Ready.</div>
    <div id="imgWrap"></div>
  </section>

  <section id="tab-chat" class="card hide">
    <div class="row">
      <select id="chatModel">${chatOptions}</select>
      <button class="btn" id="chatBtn">Send</button>
    </div>
    <textarea id="chatPrompt">Explain how RustVGPU achieves 100 GFLOPS SGEMM on a 4-core CPU with AVX2+FMA.</textarea>
    <pre id="chatOut">Ready.</pre>
  </section>

  <section id="tab-api" class="card hide">
    <h3>OpenAI-Compatible Endpoints</h3>
    <pre>GET  /health
GET  /v1/models
GET  /v1/gpu/status
POST /v1/chat/completions
POST /v1/images/generations
POST /v1/embeddings</pre>
    <p class="sub">To bridge your own local/VM RustVGPU server too, run a Cloudflare Tunnel (<code>scripts/cloudflare_tunnel.sh</code>) and set <code>ORIGIN_VGPU_URL</code> with <code>wrangler secret put ORIGIN_VGPU_URL</code>.</p>
  </section>
</div>
<script>
document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    ['agent','image','chat','api'].forEach(id => {
      document.getElementById('tab-' + id).classList.toggle('hide', id !== btn.dataset.tab);
    });
  };
});

function extractCode(text) {
  const m = [...text.matchAll(/\`\`\`(?:[a-zA-Z0-9_+-]*)\\s*\\n([\\s\\S]*?)\`\`\`/g)];
  if (m.length) return m.sort((a,b) => b[1].length - a[1].length)[0][1].trim();
  const u = text.match(/\`\`\`(?:[a-zA-Z0-9_+-]*)\\s*\\n([\\s\\S]*)$/);
  return u ? u[1].trim() : text.trim();
}

function updatePreview() {
  const mode = document.getElementById('agentMode').value;
  const code = document.getElementById('codeOut').value;
  const frame = document.getElementById('preview');
  frame.srcdoc = mode === 'html'
    ? code
    : '<html><body style="font-family:monospace;padding:18px;background:#0f172a;color:#e2e8f0"><h3>' + mode.toUpperCase() + ' code generated</h3><p>Click Download to save and run locally.</p></body></html>';
}

document.getElementById('refreshBtn').onclick = updatePreview;
document.getElementById('dlBtn').onclick = () => {
  const mode = document.getElementById('agentMode').value;
  const ext = mode === 'html' ? '.html' : mode === 'python' ? '.py' : '.rs';
  const blob = new Blob([document.getElementById('codeOut').value], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'rustvgpu_app' + ext; a.click();
};

document.getElementById('agentBtn').onclick = async (e) => {
  e.target.disabled = true;
  document.getElementById('agentStatus').textContent = 'Generating full code on Cloudflare Workers AI...';
  const mode = document.getElementById('agentMode').value;
  const sys = mode === 'html'
    ? 'Output ONE complete self-contained HTML5 file with inline <style> and <script> inside a single \`\`\`html code block.'
    : mode === 'python'
    ? 'Output ONE complete runnable Python 3 script inside a single \`\`\`python code block.'
    : 'Output ONE complete std-only Rust file with fn main() inside a single \`\`\`rust code block.';
  const r = await fetch('/v1/chat/completions', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      model: document.getElementById('agentModel').value,
      messages: [{role:'system', content: sys}, {role:'user', content: document.getElementById('agentPrompt').value}],
      max_tokens: 3072, temperature: 0.2
    })
  });
  const j = await r.json();
  const raw = j.choices?.[0]?.message?.content || JSON.stringify(j, null, 2);
  document.getElementById('codeOut').value = extractCode(raw);
  updatePreview();
  document.getElementById('agentStatus').textContent = 'Done in ' + (j.cloudflare_telemetry?.latency_ms || 0) + ' ms • ' + j.model;
  e.target.disabled = false;
};

document.getElementById('imgBtn').onclick = async (e) => {
  e.target.disabled = true;
  document.getElementById('imgStatus').textContent = 'Generating on Cloudflare GPU...';
  const r = await fetch('/v1/images/generations', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      model: document.getElementById('imgModel').value,
      prompt: document.getElementById('imgPrompt').value,
      steps: Number(document.getElementById('imgSteps').value) || 4
    })
  });
  const j = await r.json();
  if (j.data?.[0]?.b64_json) {
    document.getElementById('imgWrap').innerHTML = '<img class="gen" src="data:image/png;base64,' + j.data[0].b64_json + '" />';
    document.getElementById('imgStatus').textContent = 'Generated in ' + (j.cloudflare_telemetry?.latency_ms || 0) + ' ms • ' + j.model;
  } else {
    document.getElementById('imgStatus').textContent = JSON.stringify(j);
  }
  e.target.disabled = false;
};

document.getElementById('chatBtn').onclick = async (e) => {
  e.target.disabled = true;
  document.getElementById('chatOut').textContent = 'Thinking...';
  const r = await fetch('/v1/chat/completions', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      model: document.getElementById('chatModel').value,
      messages: [{role:'user', content: document.getElementById('chatPrompt').value}],
      max_tokens: 1024, temperature: 0.2
    })
  });
  const j = await r.json();
  document.getElementById('chatOut').textContent = j.choices?.[0]?.message?.content || JSON.stringify(j, null, 2);
  e.target.disabled = false;
};
</script>
</body>
</html>`;
}
