#!/usr/bin/env python3
"""Benchmark Ollama-compatible servers (Ollama, Ollame) on GSM8K via lm_eval.

Starts a lightweight local OpenAI-compatible (/v1/completions) bridge that
forwards requests to the target server's native POST /api/generate endpoint
with ``raw: true``, capturing per-request prefill/decode token counts and
durations alongside official lm_eval GSM8K accuracy metrics.

Example:
    python docs/benchmarks/bench_gsm8k.py \
        --target http://127.0.0.1:11434 \
        --engine ollama \
        --limit 100 \
        --models qwen3.5:4b muse-glimmer-1.5:30b gemma4:e2b-it-bf16 \
        --json-out /tmp/ollama-cuda.json
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import platform
import socketserver
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class OllamaBridge:
    """Translates OpenAI /v1/completions to Ollama /api/generate (raw=True) and records metrics."""

    def __init__(self, target_url: str, num_ctx: int, timeout: float = 600.0) -> None:
        self.target_url = target_url.rstrip("/")
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.lock = threading.Lock()
        self.records: list[dict[str, Any]] = []
        self._req_counter = 0

        bridge = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/v1/models":
                    self._send_json(200, {"object": "list", "data": []})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path.rstrip("/") != "/v1/completions":
                    self._send_json(404, {"error": f"unsupported path {self.path}"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                try:
                    req = json.loads(raw_body)
                except json.JSONDecodeError as exc:
                    self._send_json(400, {"error": f"invalid json: {exc}"})
                    return

                model = req.get("model", "")
                prompts = req.get("prompt", "")
                if isinstance(prompts, str):
                    prompts = [prompts]
                max_tokens = req.get("max_tokens", 512)
                temperature = req.get("temperature", 0.0)
                stop = req.get("stop")
                if isinstance(stop, str):
                    stop = [stop]
                seed = req.get("seed")

                choices = []
                total_prompt_tokens = 0
                total_completion_tokens = 0

                for idx, prompt_text in enumerate(prompts):
                    options: dict[str, Any] = {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "num_ctx": bridge.num_ctx,
                    }
                    if stop:
                        options["stop"] = stop
                    if seed is not None:
                        options["seed"] = int(seed)

                    ollama_req = {
                        "model": model,
                        "prompt": prompt_text,
                        "raw": True,
                        "stream": False,
                        "options": options,
                    }
                    t0 = time.perf_counter()
                    try:
                        resp = bridge._post_generate(ollama_req)
                    except Exception as exc:
                        self._send_json(502, {"error": str(exc)})
                        return
                    elapsed = time.perf_counter() - t0

                    text = resp.get("response", "")
                    done_reason = resp.get("done_reason") or "stop"
                    finish_reason = "length" if done_reason == "length" else "stop"

                    prompt_eval_count = int(resp.get("prompt_eval_count") or 0)
                    prompt_eval_ns = int(resp.get("prompt_eval_duration") or 0)
                    eval_count = int(resp.get("eval_count") or 0)
                    eval_ns = int(resp.get("eval_duration") or 0)
                    load_ns = int(resp.get("load_duration") or 0)
                    total_ns = int(resp.get("total_duration") or 0)
                    # Ollama reports prompt_eval_cached_count; Ollame reports cached_prompt_tokens.
                    cached_tokens = int(
                        resp.get("cached_prompt_tokens")
                        or resp.get("prompt_eval_cached_count")
                        or 0
                    )
                    kv_tier = resp.get("kv_cache_hit_tier") or ""

                    total_prompt_tokens += prompt_eval_count + cached_tokens
                    total_completion_tokens += eval_count

                    with bridge.lock:
                        bridge._req_counter += 1
                        bridge.records.append(
                            {
                                "index": bridge._req_counter,
                                "prompt_eval_count": prompt_eval_count,
                                "cached_prompt_tokens": cached_tokens,
                                "kv_cache_hit_tier": kv_tier,
                                "prompt_eval_ns": prompt_eval_ns,
                                "eval_count": eval_count,
                                "eval_ns": eval_ns,
                                "load_ns": load_ns,
                                "total_ns": total_ns,
                                "client_elapsed_s": elapsed,
                                "done_reason": done_reason,
                            }
                        )

                    choices.append(
                        {
                            "index": idx,
                            "text": text,
                            "logprobs": None,
                            "finish_reason": finish_reason,
                        }
                    )

                self._send_json(
                    200,
                    {
                        "id": f"cmpl-{int(time.time() * 1000)}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": model,
                        "choices": choices,
                        "usage": {
                            "prompt_tokens": total_prompt_tokens,
                            "completion_tokens": total_completion_tokens,
                            "total_tokens": total_prompt_tokens + total_completion_tokens,
                        },
                    },
                )

        self._server = _ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _post_generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.target_url}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def reset_records(self) -> None:
        with self.lock:
            self.records.clear()
            self._req_counter = 0

    def get_version(self) -> str:
        try:
            with urllib.request.urlopen(f"{self.target_url}/api/version", timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8")).get("version", "unknown")
        except Exception:
            return "unknown"

    def get_ps(self) -> list[dict[str, Any]]:
        try:
            with urllib.request.urlopen(f"{self.target_url}/api/ps", timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8")).get("models", [])
        except Exception:
            return []

    def warmup(self, model: str) -> dict[str, Any]:
        """Load model and warm multi-token prefill + decode kernels before timed eval."""
        warmup_prompt = (
            "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
            "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
            "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
            "So there must have been 21 - 15 = 6. #### 6\n\n"
            "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
            "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
            "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
            "Answer:"
        )
        t0 = time.perf_counter()
        resp = self._post_generate(
            {
                "model": model,
                "prompt": warmup_prompt,
                "raw": True,
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "num_predict": 32,
                    "num_ctx": self.num_ctx,
                    "seed": 1234,
                },
            }
        )
        wall_s = time.perf_counter() - t0
        ps = self.get_ps()
        return {
            "warmup_wall_s": wall_s,
            "load_s": int(resp.get("load_duration") or 0) / 1e9,
            "prompt_eval_count": int(resp.get("prompt_eval_count") or 0),
            "eval_count": int(resp.get("eval_count") or 0),
            "ps": ps,
        }

    def unload(self, model: str) -> None:
        """Ask the server to unload the model from VRAM."""
        try:
            self._post_generate({"model": model, "prompt": "", "keep_alive": 0, "stream": False})
        except Exception:
            pass


def get_system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        info["gpu"] = gpu
    except Exception:
        info["gpu"] = "unknown"
    try:
        cpu = subprocess.check_output(["lscpu"], text=True)
        for line in cpu.splitlines():
            if line.startswith("Model name:"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except Exception:
        info["cpu"] = platform.processor()
    try:
        import lm_eval

        info["lm_eval_version"] = getattr(lm_eval, "__version__", "unknown")
    except Exception:
        info["lm_eval_version"] = "unknown"
    return info


def get_gpu_vram_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def summarize_records(records: list[dict[str, Any]], eval_wall_s: float) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"num_requests": 0, "eval_wall_s": eval_wall_s}

    prompt_eval_tokens = sum(r["prompt_eval_count"] for r in records)
    cached_tokens = sum(r["cached_prompt_tokens"] for r in records)
    total_prompt_tokens = prompt_eval_tokens + cached_tokens
    prompt_eval_s = sum(r["prompt_eval_ns"] for r in records) / 1e9
    eval_tokens = sum(r["eval_count"] for r in records)
    eval_s = sum(r["eval_ns"] for r in records) / 1e9
    load_s = sum(r["load_ns"] for r in records) / 1e9
    latencies = [r["client_elapsed_s"] for r in records]
    inference_wall_s = sum(latencies)
    latencies_sorted = sorted(latencies)
    p95_idx = min(n - 1, int(0.95 * n))

    kv_hits = sum(1 for r in records if r["cached_prompt_tokens"] > 0)
    length_stops = sum(1 for r in records if r["done_reason"] == "length")

    return {
        "num_requests": n,
        "inference_wall_s": inference_wall_s,
        "eval_wall_s": eval_wall_s,
        "load_during_eval_s": load_s,
        "prompt_eval_tokens": prompt_eval_tokens,
        "cached_prompt_tokens": cached_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "kv_cache_hit_requests": kv_hits,
        "prompt_eval_s": prompt_eval_s,
        "prefill_tok_per_s": (prompt_eval_tokens / prompt_eval_s) if prompt_eval_s > 0 else 0.0,
        "effective_prompt_tok_per_s": (total_prompt_tokens / prompt_eval_s) if prompt_eval_s > 0 else 0.0,
        "eval_tokens": eval_tokens,
        "eval_s": eval_s,
        "decode_tok_per_s": (eval_tokens / eval_s) if eval_s > 0 else 0.0,
        "e2e_gen_tok_per_s": (eval_tokens / inference_wall_s) if inference_wall_s > 0 else 0.0,
        "avg_gen_tokens_per_q": eval_tokens / n,
        "mean_latency_s": statistics.mean(latencies),
        "p50_latency_s": statistics.median(latencies),
        "p95_latency_s": latencies_sorted[p95_idx],
        "max_tokens_truncated": length_stops,
    }


def _run_lm_eval_in_process(
    model_args: dict[str, Any],
    limit: int,
    max_gen_toks: int,
    num_fewshot: int,
    model_out_dir: str,
) -> dict[str, Any]:
    import lm_eval
    import lm_eval.utils as lm_utils

    # Guard metadata-only transformers.__version__ import if venv has an incompatible
    # huggingface-hub version (tokenized_requests=False never uses transformers).
    try:
        import transformers  # noqa: F401
    except Exception:
        lm_utils.is_transformers_available = lambda: False

    results = lm_eval.simple_evaluate(
        model="local-completions",
        model_args=model_args,
        tasks=["gsm8k"],
        num_fewshot=num_fewshot,
        limit=limit,
        gen_kwargs={"temperature": 0.0, "max_gen_toks": max_gen_toks},
        log_samples=True,
    )

    samples = results.pop("samples", None)
    os.makedirs(model_out_dir, exist_ok=True)
    res_path = os.path.join(model_out_dir, "results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    if samples is not None:
        samples_path = os.path.join(model_out_dir, "samples.json")
        with open(samples_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, indent=2, default=str)
    results["_saved_result_file"] = res_path
    return results


def run_model(
    bridge: OllamaBridge,
    model: str,
    limit: int,
    max_gen_toks: int,
    num_fewshot: int,
    samples_dir: str | None,
) -> dict[str, Any]:
    print(f"\n=== Benchmarking {model} (limit={limit}, max_gen_toks={max_gen_toks}) ===", flush=True)
    warmup_stats = bridge.warmup(model)
    vram_mib = get_gpu_vram_used_mib()
    warmup_stats["gpu_vram_used_mib"] = vram_mib
    ps_desc = ""
    if warmup_stats.get("ps"):
        p0 = warmup_stats["ps"][0]
        size_gb = (p0.get("size") or 0) / (1024**3)
        vram_gb = (p0.get("size_vram") or 0) / (1024**3)
        backend = p0.get("backend") or ""
        ps_desc = f" | ps: size={size_gb:.2f}GiB vram={vram_gb:.2f}GiB {backend}".strip()
    print(
        f"  Warmup complete in {warmup_stats['warmup_wall_s']:.2f}s "
        f"(server load_duration={warmup_stats['load_s']:.2f}s, nvidia-smi VRAM={vram_mib} MiB){ps_desc}",
        flush=True,
    )

    bridge.reset_records()
    out_dir = samples_dir or tempfile.mkdtemp(prefix="lm_eval_gsm8k_")
    os.makedirs(out_dir, exist_ok=True)
    sanitized = model.replace("/", "__").replace(":", "__")
    model_out_dir = os.path.join(out_dir, sanitized)

    model_args = {
        "model": model,
        "base_url": f"http://127.0.0.1:{bridge.port}/v1/completions",
        "tokenizer_backend": None,
        "tokenized_requests": False,
        "num_concurrent": 1,
        "max_gen_toks": max_gen_toks,
        "timeout": 600,
    }

    t0 = time.perf_counter()
    lm_results = _run_lm_eval_in_process(
        model_args=model_args,
        limit=limit,
        max_gen_toks=max_gen_toks,
        num_fewshot=num_fewshot,
        model_out_dir=model_out_dir,
    )
    eval_wall_s = time.perf_counter() - t0

    gsm = lm_results.get("results", {}).get("gsm8k", {})
    perf = summarize_records(bridge.records, eval_wall_s)

    print(
        f"  GSM8K strict={gsm.get('exact_match,strict-match', 0.0)*100:.1f}% "
        f"flexible={gsm.get('exact_match,flexible-extract', 0.0)*100:.1f}% | "
        f"decode={perf['decode_tok_per_s']:.1f} tok/s "
        f"prefill={perf['prefill_tok_per_s']:.1f} tok/s "
        f"infer_wall={perf['inference_wall_s']:.1f}s "
        f"(cached_toks={perf['cached_prompt_tokens']}, eval_toks={perf['eval_tokens']})",
        flush=True,
    )

    bridge.unload(model)
    time.sleep(1.5)

    return {
        "model": model,
        "warmup": warmup_stats,
        "accuracy": {
            "strict_match": gsm.get("exact_match,strict-match"),
            "strict_match_stderr": gsm.get("exact_match_stderr,strict-match"),
            "flexible_extract": gsm.get("exact_match,flexible-extract"),
            "flexible_extract_stderr": gsm.get("exact_match_stderr,flexible-extract"),
        },
        "performance": perf,
        "lm_eval_result_file": lm_results.get("_saved_result_file"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Ollama/Ollame on GSM8K via lm_eval.")
    parser.add_argument("--target", default="http://127.0.0.1:11434", help="Target server base URL")
    parser.add_argument("--engine", required=True, help="Label for engine under test (e.g. ollama, ollame)")
    parser.add_argument("--models", nargs="+", required=True, help="Model names to evaluate")
    parser.add_argument("--limit", type=int, default=100, help="GSM8K sample limit")
    parser.add_argument("--num-fewshot", type=int, default=5, help="Few-shot count (default: 5)")
    parser.add_argument("--max-gen-toks", type=int, default=512, help="Max generated tokens per question")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Context window passed via options.num_ctx")
    parser.add_argument("--samples-dir", default=None, help="Directory to store lm_eval outputs/samples")
    parser.add_argument("--json-out", required=True, help="Path to write structured benchmark JSON")
    args = parser.parse_args()

    bridge = OllamaBridge(args.target, num_ctx=args.num_ctx)
    bridge.start()
    try:
        report: dict[str, Any] = {
            "engine": args.engine,
            "target": args.target,
            "server_version": bridge.get_version(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "system": get_system_info(),
            "config": {
                "task": "gsm8k",
                "limit": args.limit,
                "num_fewshot": args.num_fewshot,
                "max_gen_toks": args.max_gen_toks,
                "num_ctx": args.num_ctx,
                "temperature": 0.0,
                "raw": True,
                "num_concurrent": 1,
            },
            "models": [],
        }

        for model in args.models:
            res = run_model(
                bridge=bridge,
                model=model,
                limit=args.limit,
                max_gen_toks=args.max_gen_toks,
                num_fewshot=args.num_fewshot,
                samples_dir=args.samples_dir,
            )
            report["models"].append(res)

        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nWrote benchmark report JSON to {args.json_out}", flush=True)
        return 0
    finally:
        bridge.stop()


if __name__ == "__main__":
    raise SystemExit(main())
