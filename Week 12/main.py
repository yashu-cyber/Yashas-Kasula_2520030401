"""
Week 12 Application (Release v0.2) — Demonstrating Selected Generation Defaults
================================================================================
Uses the ADR-001 evidence-selected default configuration (`top_p_0.9`) on local
`openai-community/gpt2`, with optional profile comparison against v0.1 (`greedy`),
`top_k_40` (factual runner-up), and `combo_rp` (zero-loop profile).

Modes:
  1. Demo mode (non-interactive):
       python main.py --demo
  2. Single prompt CLI:
       python main.py --prompt "Binary search finds a target element in a sorted array by repeatedly"
  3. Interactive CLI:
       python main.py --cli
  4. Web UI + REST API (FastAPI):
       python main.py --serve     (opens http://127.0.0.1:8000)
"""

import argparse
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import uvicorn

from benchmark import MODEL_NAME, evaluate_text, generate_once, load_model


RELEASE_VERSION = "v0.2"

# ADR-001 Selected Generation Defaults (Release v0.2)
V02_DEFAULT_PROFILE = "top_p_0.9"

PROFILES = {
    "top_p_0.9": {
        "label": "v0.2 Default — Top-P Nucleus (P=0.9, T=1.0)",
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 0.9,
        "repetition_penalty": 1.0,
    },
    "top_k_40": {
        "label": "Factual Runner-Up — Top-K (K=40, T=1.0)",
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 40,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    },
    "combo_t0.7_k50_p0.9_rp1.15": {
        "label": "Strict Zero-Loop — Combo (T=0.7, K=50, P=0.9, RP=1.15)",
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 50,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
    },
    "greedy": {
        "label": "v0.1 Baseline — Greedy Decoding (do_sample=False)",
        "do_sample": False,
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
    },
}

DEFAULT_MAX_NEW_TOKENS = 60
DEFAULT_SEED = 42

_MODEL_CACHE = {}


def get_model(device: str = "cpu"):
    """Load and cache GPT-2 once per process."""
    if device not in _MODEL_CACHE:
        _MODEL_CACHE[device] = load_model(MODEL_NAME, device)
    return _MODEL_CACHE[device]


def run_generation(
    prompt: str,
    profile: str = V02_DEFAULT_PROFILE,
    seed: int = DEFAULT_SEED,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    device: str = "cpu",
) -> dict:
    """Generate text using a named profile (defaults to ADR-001 v0.2 settings)."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Valid: {list(PROFILES.keys())}")

    cfg = PROFILES[profile]
    tokenizer, model = get_model(device)
    text, tok_count, latency_ms = generate_once(
        tokenizer, model, prompt, cfg, seed, max_new_tokens, device
    )
    metrics = evaluate_text(text, expected_keywords=[], reference="")
    tps = round(tok_count / (latency_ms / 1000.0), 2) if latency_ms > 0 else 0.0

    return {
        "release": RELEASE_VERSION,
        "model": MODEL_NAME,
        "profile": profile,
        "profile_label": cfg["label"],
        "parameters": {
            "do_sample": cfg["do_sample"],
            "temperature": cfg["temperature"],
            "top_k": cfg["top_k"],
            "top_p": cfg["top_p"],
            "repetition_penalty": cfg["repetition_penalty"],
            "max_new_tokens": max_new_tokens,
            "seed": seed,
        },
        "prompt": prompt,
        "generated_text": text,
        "tokens_generated": tok_count,
        "latency_ms": latency_ms,
        "tokens_per_sec": tps,
        "distinct_1": metrics["distinct_1"],
        "distinct_2": metrics["distinct_2"],
        "trigram_repetition_rate": metrics["trigram_repetition_rate"],
        "loop_detected": metrics["loop_detected"],
    }


# ---------------- FastAPI Web Interface ----------------

app = FastAPI(title=f"Week 12 · Generation Defaults Demo ({RELEASE_VERSION})")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Input prompt or sentence stem")
    profile: str = Field(default=V02_DEFAULT_PROFILE, description="Generation profile name")
    seed: int = Field(default=DEFAULT_SEED, ge=0)
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=10, le=200)
    compare_with_v01: bool = Field(default=False, description="Also run v0.1 greedy baseline")


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Week 12 · Release v0.2 Generation Defaults</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 900px; margin: 32px auto; padding: 0 16px; background: #f8fafc; color: #0f172a; }
    h1 { margin-bottom: 4px; }
    .sub { color: #475569; margin-bottom: 20px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-bottom: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
    textarea, select, input { width: 100%; box-sizing: border-box; padding: 9px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 14px; margin-top: 6px; }
    .row { display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 12px; margin-top: 12px; }
    button { background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 6px; font-size: 14px; font-weight: 600; cursor: pointer; margin-top: 14px; }
    button:hover { background: #1d4ed8; }
    .badge { display: inline-block; background: #dbeafe; color: #1e40af; font-size: 12px; font-weight: 600; padding: 3px 8px; border-radius: 999px; }
    .metrics { font-size: 13px; color: #334155; background: #f1f5f9; padding: 8px 10px; border-radius: 6px; margin-top: 10px; }
    pre { white-space: pre-wrap; line-height: 1.5; background: #f8fafc; padding: 10px; border-radius: 6px; border: 1px solid #e2e8f0; }
  </style>
</head>
<body>
  <h1>Week 12 · Text Generation Defaults <span class="badge">Release v0.2</span></h1>
  <p class="sub">ADR-001 Default: <strong>Top-P Nucleus Sampling (top_p=0.9, temperature=1.0, seed=42)</strong> on local <code>openai-community/gpt2</code></p>

  <div class="card">
    <label><strong>Prompt</strong></label>
    <textarea id="prompt" rows="3">Tokenization in large language models is the process of</textarea>

    <div class="row">
      <div>
        <label><strong>Profile</strong></label>
        <select id="profile">
          <option value="top_p_0.9" selected>v0.2 Default — Top-P (P=0.9, T=1.0)</option>
          <option value="top_k_40">Factual Runner-Up — Top-K (K=40, T=1.0)</option>
          <option value="combo_t0.7_k50_p0.9_rp1.15">Strict Zero-Loop — Combo + RP=1.15</option>
          <option value="greedy">v0.1 Baseline — Greedy (do_sample=False)</option>
        </select>
      </div>
      <div>
        <label><strong>Seed</strong></label>
        <input id="seed" type="number" value="42" min="0" />
      </div>
      <div>
        <label><strong>Max New Tokens</strong></label>
        <input id="max_tokens" type="number" value="60" min="10" max="200" />
      </div>
    </div>

    <label style="display:block; margin-top:12px;">
      <input id="compare" type="checkbox" style="width:auto;" checked />
      Compare side-by-side against v0.1 Greedy baseline
    </label>

    <button onclick="runGen()">Generate</button>
  </div>

  <div id="output"></div>

  <script>
    async function runGen() {
      const outDiv = document.getElementById("output");
      outDiv.innerHTML = '<div class="card">Generating locally...</div>';
      const resp = await fetch("/generate", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          prompt: document.getElementById("prompt").value,
          profile: document.getElementById("profile").value,
          seed: parseInt(document.getElementById("seed").value, 10),
          max_new_tokens: parseInt(document.getElementById("max_tokens").value, 10),
          compare_with_v01: document.getElementById("compare").checked
        })
      });
      const data = await resp.json();
      const cards = [data.primary];
      if (data.v01_baseline) cards.push(data.v01_baseline);
      outDiv.innerHTML = cards.map(item => `
        <div class="card">
          <div><strong>${item.profile_label}</strong></div>
          <pre>${item.prompt} ${item.generated_text}</pre>
          <div class="metrics">
            Latency: <strong>${item.latency_ms} ms</strong> |
            Throughput: <strong>${item.tokens_per_sec} tok/s</strong> |
            Distinct-2: <strong>${item.distinct_2}</strong> |
            3-gram Rep: <strong>${(item.trigram_repetition_rate * 100).toFixed(1)}%</strong> |
            Loop Detected: <strong>${item.loop_detected}</strong>
          </div>
        </div>
      `).join("");
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE


@app.get("/health")
def health():
    return {"status": "ok", "release": RELEASE_VERSION, "default_profile": V02_DEFAULT_PROFILE}


@app.get("/defaults")
def defaults():
    return {
        "release": RELEASE_VERSION,
        "selected_default": V02_DEFAULT_PROFILE,
        "config": PROFILES[V02_DEFAULT_PROFILE],
        "available_profiles": PROFILES,
    }


@app.post("/generate")
def generate_endpoint(req: GenerateRequest):
    primary = run_generation(
        prompt=req.prompt,
        profile=req.profile,
        seed=req.seed,
        max_new_tokens=req.max_new_tokens,
    )
    payload = {"primary": primary}
    if req.compare_with_v01 and req.profile != "greedy":
        payload["v01_baseline"] = run_generation(
            prompt=req.prompt,
            profile="greedy",
            seed=req.seed,
            max_new_tokens=req.max_new_tokens,
        )
    return payload


def run_demo():
    """Run a non-interactive demonstration comparing v0.2 defaults vs v0.1 greedy."""
    demo_prompts = [
        "Tokenization in large language models is the process of",
        "The small autonomous rover rolled onto the edge of the lunar crater and",
        "Three practical habits for writing clean, maintainable Python code are:\n1.",
    ]
    lines = [
        "=" * 72,
        f"WEEK 12 APPLICATION DEMO — RELEASE {RELEASE_VERSION} (ADR-001 DEFAULTS)",
        f"Default Profile: {V02_DEFAULT_PROFILE} | Model: {MODEL_NAME} | Seed: {DEFAULT_SEED}",
        "=" * 72,
    ]
    for idx, prompt in enumerate(demo_prompts, start=1):
        v02 = run_generation(prompt, profile=V02_DEFAULT_PROFILE)
        v01 = run_generation(prompt, profile="greedy")
        lines.append(f"\n[Prompt {idx}] {prompt}")
        lines.append(
            f"  v0.2 ({v02['profile']}) | latency={v02['latency_ms']} ms | "
            f"distinct2={v02['distinct_2']} | rep3={v02['trigram_repetition_rate']} | loop={v02['loop_detected']}\n"
            f"    -> {v02['generated_text']}"
        )
        lines.append(
            f"  v0.1 ({v01['profile']})   | latency={v01['latency_ms']} ms | "
            f"distinct2={v01['distinct_2']} | rep3={v01['trigram_repetition_rate']} | loop={v01['loop_detected']}\n"
            f"    -> {v01['generated_text']}"
        )

    report = "\n".join(lines) + "\n"
    print(report)
    out_file = Path(__file__).resolve().parent / "outputs" / "app_demo_output.txt"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(report, encoding="utf-8")
    print(f"Saved demo output to {out_file}")


def run_cli():
    """Interactive terminal loop using v0.2 defaults."""
    print(f"\nWeek 12 Text Generator ({RELEASE_VERSION} defaults: {V02_DEFAULT_PROFILE})")
    print("Type 'quit' to exit.\n")
    while True:
        prompt = input("Prompt> ").strip()
        if not prompt or prompt.lower() in {"quit", "exit"}:
            break
        res = run_generation(prompt)
        print(f"\n[{res['profile_label']}]")
        print(f"{prompt} {res['generated_text']}")
        print(
            f"(latency={res['latency_ms']} ms, distinct_2={res['distinct_2']}, "
            f"rep3={res['trigram_repetition_rate']}, loop={res['loop_detected']})\n"
        )


def main():
    parser = argparse.ArgumentParser(description="Week 12 Release v0.2 Generation App")
    parser.add_argument("--prompt", type=str, default=None, help="Run once on a single prompt")
    parser.add_argument("--profile", type=str, default=V02_DEFAULT_PROFILE, choices=list(PROFILES.keys()))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--demo", action="store_true", help="Run non-interactive v0.2 vs v0.1 demo")
    parser.add_argument("--cli", action="store_true", help="Start interactive CLI prompt loop")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI web UI on http://127.0.0.1:8000")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    elif args.prompt is not None:
        res = run_generation(
            args.prompt, profile=args.profile, seed=args.seed, max_new_tokens=args.max_new_tokens
        )
        print(f"[{res['profile_label']}]")
        print(f"{res['prompt']} {res['generated_text']}")
        print(
            f"\nMetrics: latency={res['latency_ms']} ms | tokens={res['tokens_generated']} | "
            f"distinct_2={res['distinct_2']} | rep3={res['trigram_repetition_rate']} | loop={res['loop_detected']}"
        )
    elif args.cli:
        run_cli()
    else:
        print("Starting Week 12 Web UI at http://127.0.0.1:8000 (docs at /docs)")
        uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
