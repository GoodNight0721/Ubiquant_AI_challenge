#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


# =========================================================
# Default paths for your current machine
# =========================================================
BASE_DIR = Path("/home/ajifang/PyCharmMiscProject/PythonProject")
DEFAULT_TASK_POOL = BASE_DIR / "sim_benchmark" / "sim_task_pool.json"
DEFAULT_OUTPUT = BASE_DIR / "sim_benchmark" / "sim_task_pool_with_ref.json"
DEFAULT_MODEL_PATH = os.environ.get("MODEL_PATH", "/home/ajifang/Qwen3-32B")


# =========================================================
# IO helpers
# =========================================================
def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return " ".join(str(text).strip().split())


# =========================================================
# Reference model
# =========================================================
class ReferenceModel:
    def __init__(self, model_path: str, dtype: str = "bfloat16"):
        self.model_path = model_path
        self.dtype = self._parse_dtype(dtype)

        print(f"[model] loading tokenizer from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=False,
            local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"[model] loading model from {model_path}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            device_map="auto",
            trust_remote_code=False,
            local_files_only=True,
        )
        self.model.eval()

        try:
            self.device = next(self.model.parameters()).device
        except StopIteration:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[model] ready on device={self.device}, dtype={self.dtype}")

    @staticmethod
    def _parse_dtype(dtype: str):
        table = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        return table.get(dtype.lower(), torch.bfloat16)

    def generate_until(self, prompt: str, gen_kwargs: Dict[str, Any]) -> str:
        max_new_tokens = int(gen_kwargs.get("max_gen_toks", 256) or 256)
        temperature = float(gen_kwargs.get("temperature", 0.0) or 0.0)
        top_p = float(gen_kwargs.get("top_p", 1.0) or 1.0)
        top_k = gen_kwargs.get("top_k", None)
        repetition_penalty = float(gen_kwargs.get("repetition_penalty", 1.0) or 1.0)
        stop_list = gen_kwargs.get("until", []) or []

        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        hf_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "temperature": max(temperature, 1e-5) if temperature > 0.0 else 1.0,
            "top_p": top_p,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if top_k is not None:
            hf_kwargs["top_k"] = int(top_k)
        if repetition_penalty != 1.0:
            hf_kwargs["repetition_penalty"] = repetition_penalty

        with torch.inference_mode():
            output = self.model.generate(**encoded, **hf_kwargs)

        input_len = encoded["input_ids"].shape[1]
        gen_tokens = output[0, input_len:]
        text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

        # respect until
        if stop_list:
            stop_pos = None
            for s in stop_list:
                pos = text.find(s)
                if pos >= 0 and (stop_pos is None or pos < stop_pos):
                    stop_pos = pos
            if stop_pos is not None:
                text = text[:stop_pos]

        return text

    def score_continuation(self, prompt: str, continuation: str) -> float:
        prompt_ids = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        )["input_ids"]
        cont_ids = self.tokenizer(
            continuation, return_tensors="pt", add_special_tokens=False
        )["input_ids"]

        if cont_ids.numel() == 0:
            return 0.0

        input_ids = torch.cat([prompt_ids, cont_ids], dim=1).to(self.device)

        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits[:, :-1, :]
            targets = input_ids[:, 1:]

            prompt_len = prompt_ids.shape[1]
            start = max(prompt_len - 1, 0)
            end = input_ids.shape[1] - 1

            logits_slice = logits[:, start:end, :]
            targets_slice = targets[:, start:end]

            log_probs = torch.log_softmax(logits_slice, dim=-1)
            token_log_probs = log_probs.gather(
                -1, targets_slice.unsqueeze(-1)
            ).squeeze(-1)

            return float(token_log_probs.sum().item())

    def score_rolling(self, text: str, max_length: int = 2048, stride: int = 512) -> Dict[str, Any]:
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"][0]
        seq_len = input_ids.shape[0]

        if seq_len <= 1:
            return {
                "logprob": 0.0,
                "token_count": int(seq_len),
                "perplexity": 1.0,
            }

        total_logprob = 0.0
        total_target_tokens = 0
        prev_end = 0

        for begin in range(0, seq_len, stride):
            end = min(begin + max_length, seq_len)
            trg_len = end - prev_end

            chunk = input_ids[begin:end].unsqueeze(0).to(self.device)

            with torch.inference_mode():
                outputs = self.model(input_ids=chunk)
                logits = outputs.logits[:, :-1, :]
                labels = chunk[:, 1:]

                log_probs = torch.log_softmax(logits, dim=-1)
                token_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

                valid_from = max(0, token_lp.shape[1] - trg_len)
                valid_part = token_lp[:, valid_from:]

                total_logprob += float(valid_part.sum().item())
                total_target_tokens += int(valid_part.numel())

            prev_end = end
            if end == seq_len:
                break

        avg_nll = -total_logprob / max(total_target_tokens, 1)
        ppl = math.exp(min(avg_nll, 50.0))

        return {
            "logprob": total_logprob,
            "token_count": total_target_tokens,
            "perplexity": ppl,
        }


# =========================================================
# Reference builders
# =========================================================
def build_generate_reference(task: Dict[str, Any], model: ReferenceModel) -> None:
    local_eval = task.setdefault("_local_eval", {})
    messages = task.get("messages", [])

    outputs: List[str] = []
    for msg in messages:
        prompt = msg["prompt"]
        gen_kwargs = msg.get("eval_gen_kwargs", {}) or {}
        text = model.generate_until(prompt, gen_kwargs)
        outputs.append(text)

    if len(outputs) == 1:
        local_eval["model_reference_answer"] = outputs[0]
        local_eval["model_reference_answer_normalized"] = normalize_text(outputs[0])
    else:
        local_eval["model_reference_answer"] = outputs
        local_eval["model_reference_answer_normalized"] = [
            normalize_text(x) for x in outputs
        ]


def build_loglikelihood_reference(task: Dict[str, Any], model: ReferenceModel) -> None:
    local_eval = task.setdefault("_local_eval", {})
    messages = task.get("messages", [])

    logprobs: List[float] = []
    for msg in messages:
        prompt = msg["prompt"]
        continuation = msg.get("eval_continuation", "") or ""
        lp = model.score_continuation(prompt, continuation)
        logprobs.append(lp)

    local_eval["model_reference_logprobs"] = logprobs
    if logprobs:
        local_eval["model_reference_argmax_index"] = max(
            range(len(logprobs)), key=lambda i: logprobs[i]
        )
    else:
        local_eval["model_reference_argmax_index"] = None


def build_rolling_reference(task: Dict[str, Any], model: ReferenceModel) -> None:
    local_eval = task.setdefault("_local_eval", {})
    messages = task.get("messages", [])

    results = []
    for msg in messages:
        prompt = msg["prompt"]
        r = model.score_rolling(prompt, max_length=2048, stride=512)
        results.append(r)

    if len(results) == 1:
        local_eval["model_reference_rolling_logprob"] = results[0]["logprob"]
        local_eval["model_reference_token_count"] = results[0]["token_count"]
        local_eval["model_reference_ppl"] = results[0]["perplexity"]
    else:
        local_eval["model_reference_rolling_logprob"] = [x["logprob"] for x in results]
        local_eval["model_reference_token_count"] = [x["token_count"] for x in results]
        local_eval["model_reference_ppl"] = [x["perplexity"] for x in results]


def task_already_done(task: Dict[str, Any], req_type: str) -> bool:
    local_eval = task.get("_local_eval", {})
    if req_type == "generate_until":
        return "model_reference_answer" in local_eval
    if req_type == "loglikelihood":
        return "model_reference_argmax_index" in local_eval
    if req_type == "loglikelihood_rolling":
        return "model_reference_rolling_logprob" in local_eval
    return False


# =========================================================
# Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task-pool",
        default=str(DEFAULT_TASK_POOL),
        help="Path to sim_task_pool.json",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Path to output task pool with references",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Local Qwen3 model path",
    )
    parser.add_argument(
        "--dtype",
        default=os.environ.get("MODEL_DTYPE", "bfloat16"),
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=["generate_until", "loglikelihood", "loglikelihood_rolling"],
        choices=["generate_until", "loglikelihood", "loglikelihood_rolling"],
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--debug-first-n", type=int, default=5)
    args = parser.parse_args()

    task_pool_path = Path(args.task_pool)
    output_path = Path(args.output)

    if not task_pool_path.exists():
        raise FileNotFoundError(f"task pool not found: {task_pool_path}")

    if output_path.exists():
        print(f"[load] resume from existing output: {output_path}")
        pool = load_json(output_path)
    else:
        print(f"[load] start from source task pool: {task_pool_path}")
        pool = load_json(task_pool_path)

    model = ReferenceModel(args.model_path, dtype=args.dtype)

    task_ids = list(pool.keys())
    processed = 0
    updated = 0
    debug_count = 0

    for task_id in tqdm(task_ids, desc="building references"):
        task = pool[task_id]
        overview = task.get("overview", {})
        req_type = overview.get("eval_request_type", "")

        if req_type not in args.types:
            continue

        if task_already_done(task, req_type):
            continue

        if debug_count < args.debug_first_n:
            print(f"[build] task_id={task_id} req_type={req_type}")
            debug_count += 1

        try:
            if req_type == "generate_until":
                build_generate_reference(task, model)
            elif req_type == "loglikelihood":
                build_loglikelihood_reference(task, model)
            elif req_type == "loglikelihood_rolling":
                build_rolling_reference(task, model)
            else:
                continue

            updated += 1
            processed += 1

            if updated % args.save_every == 0:
                save_json(output_path, pool)

            if args.limit > 0 and processed >= args.limit:
                break

        except Exception as e:
            print(f"[warn] task_id={task_id} req_type={req_type} failed: {e}")

    save_json(output_path, pool)
    print(f"[done] wrote output to {output_path}")
    print(f"[done] updated tasks: {updated}")


if __name__ == "__main__":
    main()