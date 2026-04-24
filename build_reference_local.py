#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build local references for sim_task_pool.jsonl using local Qwen3-32B via vLLM.

Outputs a jsonl pool with _local_eval references:
- generate_until:
    item["model_reference_answer"]
- loglikelihood:
    item["model_reference_argmax_index"]
    item["model_reference_logprobs"]
- loglikelihood_rolling:
    item["model_reference_rolling_logprob"]
    item["model_reference_token_count"]

Recommended:
python3 build_references_local.py \
  --input sim_benchmark/sim_task_pool.jsonl \
  --output sim_benchmark/sim_task_pool_with_ref.jsonl \
  --model-path /models/preset/Qwen/Qwen3-32B/v1.0 \
  --start-vllm
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from transformers import AutoTokenizer


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl_atomic(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def get_task_id(row: Dict[str, Any]) -> Optional[int]:
    try:
        return int(row.get("overview", {}).get("task_id"))
    except Exception:
        return None


def merge_resume_rows(input_rows: List[Dict[str, Any]], output_path: Path) -> List[Dict[str, Any]]:
    if not output_path.exists():
        return input_rows

    done_rows = load_jsonl(output_path)
    done_by_id = {}
    for r in done_rows:
        tid = get_task_id(r)
        if tid is not None:
            done_by_id[tid] = r

    merged = []
    for r in input_rows:
        tid = get_task_id(r)
        if tid is not None and tid in done_by_id:
            merged.append(done_by_id[tid])
        else:
            merged.append(r)
    print(f"[resume] loaded {len(done_by_id)} referenced tasks from {output_path}")
    return merged


def ensure_local_eval_items(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    messages = row.get("messages", [])
    local_eval = row.setdefault("_local_eval", {})
    items = local_eval.get("items")

    if not isinstance(items, list):
        # Preserve old single-object metadata if present.
        old = {k: v for k, v in local_eval.items() if k != "items"}
        items = []
        for _ in messages:
            items.append(dict(old))
        local_eval["items"] = items

    while len(items) < len(messages):
        items.append({})

    return items


def is_done(row: Dict[str, Any]) -> bool:
    overview = row.get("overview", {})
    req_type = overview.get("eval_request_type")
    messages = row.get("messages", [])
    items = row.get("_local_eval", {}).get("items", [])

    if not messages or not isinstance(items, list) or len(items) < len(messages):
        return False

    if req_type == "generate_until":
        return all(
            "model_reference_answer" in items[i]
            for i in range(len(messages))
        )

    if req_type == "loglikelihood":
        item0 = items[0] if items else {}
        return (
            "model_reference_argmax_index" in item0
            and "model_reference_logprobs" in item0
        )

    if req_type == "loglikelihood_rolling":
        return all(
            "model_reference_rolling_logprob" in items[i]
            and "model_reference_token_count" in items[i]
            for i in range(len(messages))
        )

    return True


class VLLMReferenceBuilder:
    def __init__(
        self,
        model_path: str,
        base_url: str,
        model_name: str,
        timeout_s: float,
        rolling_max_len: int,
        rolling_stride: int,
    ):
        self.model_path = model_path
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.client = httpx.Client(timeout=timeout_s)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.rolling_max_len = rolling_max_len
        self.rolling_stride = rolling_stride

    def close(self):
        self.client.close()

    def wait_ready(self, timeout_s: float = 600.0):
        start = time.time()
        url = f"{self.base_url}/v1/models"
        while time.time() - start < timeout_s:
            try:
                r = self.client.get(url)
                if r.status_code == 200:
                    print("[vllm] ready")
                    return
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError(f"vLLM not ready after {timeout_s}s: {url}")

    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text or "", add_special_tokens=False)

    def decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids)

    def completion(self, prompt: str, gen_kwargs: Dict[str, Any]) -> str:
        stop = gen_kwargs.get("until", [])
        if stop is None:
            stop = []
        if isinstance(stop, str):
            stop = [stop]

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": int(gen_kwargs.get("max_gen_toks", 256) or 256),
            "temperature": float(gen_kwargs.get("temperature", 0.0) or 0.0),
            "top_p": float(gen_kwargs.get("top_p", 1.0) or 1.0),
            "top_k": int(gen_kwargs.get("top_k", -1) if gen_kwargs.get("top_k", -1) is not None else -1),
            "repetition_penalty": float(gen_kwargs.get("repetition_penalty", 1.0) or 1.0),
            "frequency_penalty": float(gen_kwargs.get("frequency_penalty", 0.0) or 0.0),
            "presence_penalty": float(gen_kwargs.get("presence_penalty", 0.0) or 0.0),
            "stop": stop,
        }

        r = self.client.post(f"{self.base_url}/v1/completions", json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"completion failed {r.status_code}: {r.text[:500]}")

        text = r.json()["choices"][0]["text"]

        # vLLM normally removes stop sequences. This is just a safety cleanup.
        for s in sorted(stop, key=len, reverse=True):
            if s and text.endswith(s):
                text = text[: -len(s)]
                break
        return text

    def echoed_logprobs(self, text: str) -> List[Optional[float]]:
        payload = {
            "model": self.model_name,
            "prompt": text,
            "max_tokens": 0,
            "logprobs": 1,
            "echo": True,
        }
        r = self.client.post(f"{self.base_url}/v1/completions", json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"logprobs failed {r.status_code}: {r.text[:500]}")

        data = r.json()
        return data["choices"][0]["logprobs"]["token_logprobs"]

    def loglikelihood(self, prompt: str, continuation: str) -> float:
        # This mirrors the common contest-client implementation.
        # It is not perfect under BPE boundary merges, but consistent for local ref/client tests.
        prompt_ids = self.encode(prompt)
        full = (prompt or "") + (continuation or "")
        lps = self.echoed_logprobs(full)
        cont_lps = lps[len(prompt_ids):]
        return float(sum(lp for lp in cont_lps if lp is not None and math.isfinite(lp)))

    def rolling_loglikelihood(self, text: str) -> Tuple[float, int]:
        ids = self.encode(text or "")
        if not ids:
            return 0.0, 0

        total = 0.0
        counted = 0

        for target_start in range(0, len(ids), self.rolling_stride):
            target_end = min(target_start + self.rolling_stride, len(ids))
            context_start = max(0, target_end - self.rolling_max_len)

            window_ids = ids[context_start:target_end]
            window_text = self.decode(window_ids)
            lps = self.echoed_logprobs(window_text)

            take = target_end - target_start
            tail = lps[-take:]

            for lp in tail:
                if lp is not None and math.isfinite(lp):
                    total += float(lp)
                    counted += 1

            if target_end >= len(ids):
                break

        return float(total), int(counted)


def start_vllm_server(args: argparse.Namespace) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model_path,
        "--served-model-name",
        args.model_name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-model-len",
        str(args.max_model_len),
        "--disable-custom-all-reduce",
        "--attention-backend",
        args.attention_backend,
        "--generation-config",
        "vllm",
    ]

    print("[vllm] starting:")
    print(" ".join(cmd))

    log_path = Path(args.vllm_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")

    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    return proc


def process_row(builder: VLLMReferenceBuilder, row: Dict[str, Any], overwrite: bool) -> bool:
    overview = row.get("overview", {})
    req_type = overview.get("eval_request_type")
    messages = row.get("messages", [])

    if not messages:
        return False

    items = ensure_local_eval_items(row)

    if not overwrite and is_done(row):
        return False

    if req_type == "generate_until":
        for i, msg in enumerate(messages):
            if not overwrite and "model_reference_answer" in items[i]:
                continue
            gen_kwargs = msg.get("eval_gen_kwargs") or {}
            prompt = msg.get("prompt", "")
            ref = builder.completion(prompt, gen_kwargs)
            items[i]["model_reference_answer"] = ref
            items[i]["model_reference_answer_len"] = len(ref)
        return True

    if req_type == "loglikelihood":
        logps = []
        for msg in messages:
            prompt = msg.get("prompt", "")
            continuation = msg.get("eval_continuation", "") or ""
            logps.append(builder.loglikelihood(prompt, continuation))

        argmax_idx = max(range(len(logps)), key=lambda j: logps[j])
        items[0]["model_reference_argmax_index"] = int(argmax_idx)
        items[0]["model_reference_logprobs"] = [float(x) for x in logps]

        # Keep copies on each item for easier debugging.
        for i in range(len(messages)):
            items[i]["model_reference_argmax_index"] = int(argmax_idx)
            items[i]["model_reference_logprobs"] = [float(x) for x in logps]
        return True

    if req_type == "loglikelihood_rolling":
        for i, msg in enumerate(messages):
            if (
                not overwrite
                and "model_reference_rolling_logprob" in items[i]
                and "model_reference_token_count" in items[i]
            ):
                continue

            prompt = msg.get("prompt", "")
            total_lp, token_count = builder.rolling_loglikelihood(prompt)
            items[i]["model_reference_rolling_logprob"] = float(total_lp)
            items[i]["model_reference_token_count"] = int(token_count)
        return True

    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="sim_benchmark/sim_task_pool.jsonl")
    parser.add_argument("--output", default="sim_benchmark/sim_task_pool_with_ref.jsonl")
    parser.add_argument("--model-path", default="/models/preset/Qwen/Qwen3-32B/v1.0")
    parser.add_argument("--model-name", default="Qwen3-32B")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--base-url", default="http://127.0.0.1:9000")
    parser.add_argument("--start-vllm", action="store_true")
    parser.add_argument("--vllm-log", default="reference_vllm.log")
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--attention-backend", default="TRITON_ATTN")
    parser.add_argument("--rolling-max-len", type=int, default=2048)
    parser.add_argument("--rolling-stride", type=int, default=512)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    rows = load_jsonl(input_path)
    rows = merge_resume_rows(rows, output_path)

    proc: Optional[subprocess.Popen] = None

    def cleanup():
        if proc is not None and proc.poll() is None:
            print("[vllm] stopping...")
            with contextlib.suppress(Exception):
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)

    try:
        if args.start_vllm:
            proc = start_vllm_server(args)

        builder = VLLMReferenceBuilder(
            model_path=args.model_path,
            base_url=args.base_url,
            model_name=args.model_name,
            timeout_s=args.timeout_s,
            rolling_max_len=args.rolling_max_len,
            rolling_stride=args.rolling_stride,
        )
        builder.wait_ready()

        changed_since_save = 0
        processed = 0
        skipped = 0
        failed = 0

        for idx, row in enumerate(rows):
            tid = get_task_id(row)
            req_type = row.get("overview", {}).get("eval_request_type", "unknown")

            if not args.overwrite and is_done(row):
                skipped += 1
                continue

            try:
                changed = process_row(builder, row, args.overwrite)
                if changed:
                    processed += 1
                    changed_since_save += 1
                    print(f"[ok] {idx+1}/{len(rows)} task_id={tid} type={req_type}")
                else:
                    skipped += 1

                if changed_since_save >= args.save_every:
                    save_jsonl_atomic(output_path, rows)
                    changed_since_save = 0
                    print(f"[save] {output_path}")

            except Exception as e:
                failed += 1
                print(f"[fail] {idx+1}/{len(rows)} task_id={tid} type={req_type}: {repr(e)}")
                save_jsonl_atomic(output_path, rows)

        save_jsonl_atomic(output_path, rows)
        print(f"[done] processed={processed}, skipped={skipped}, failed={failed}, output={output_path}")
        builder.close()

    finally:
        cleanup()


if __name__ == "__main__":
    main()