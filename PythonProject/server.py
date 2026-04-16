#!/usr/bin/env python3

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import torch
from flask import Flask, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList


app = Flask(__name__)


def _load_contest_config() -> dict[str, Any]:
    config_path = os.environ.get("CONFIG_PATH", "").strip()
    if not config_path:
        return {}

    path = Path(config_path)
    if not path.exists():
        print(f"[config] CONFIG_PATH does not exist: {config_path}", flush=True)
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


CONFIG = _load_contest_config()
HOST = os.environ.get("CONTESTANT_HOST", "0.0.0.0")
PORT = int(os.environ.get("CONTESTANT_PORT") or CONFIG.get("contestant_port", 9000))
MODEL_PATH = os.environ.get("MODEL_PATH") or CONFIG.get("model_path", "")
MODEL_NAME = os.environ.get("MODEL_NAME") or CONFIG.get("model_name", "Qwen3-32B")
DEFAULT_MAX_TOKENS = int(os.environ.get("DEFAULT_MAX_TOKENS", "256"))


@dataclass
class ModelRuntime:
    tokenizer: Any
    model: Any
    model_name: str
    model_path: str
    device: torch.device
    max_context_tokens: int


class PresenceFrequencyPenaltyProcessor(LogitsProcessor):
    def __init__(self, presence_penalty: float, frequency_penalty: float):
        self.presence_penalty = float(presence_penalty)
        self.frequency_penalty = float(frequency_penalty)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.presence_penalty == 0.0 and self.frequency_penalty == 0.0:
            return scores

        adjusted = scores.clone()
        for row_idx in range(input_ids.shape[0]):
            token_ids, counts = torch.unique(input_ids[row_idx], return_counts=True)
            if self.presence_penalty:
                adjusted[row_idx, token_ids] -= self.presence_penalty
            if self.frequency_penalty:
                adjusted[row_idx, token_ids] -= counts.to(adjusted.dtype) * self.frequency_penalty
        return adjusted


class StopTokenCriteria(StoppingCriteria):
    def __init__(self, stop_token_seqs: list[list[int]]):
        self.stop_token_seqs = [seq for seq in stop_token_seqs if seq]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if not self.stop_token_seqs:
            return False

        generated = input_ids[0].tolist()
        for stop_seq in self.stop_token_seqs:
            if len(generated) >= len(stop_seq) and generated[-len(stop_seq):] == stop_seq:
                return True
        return False


_runtime: ModelRuntime | None = None
_runtime_lock = Lock()


def _infer_max_context_tokens(tokenizer: Any, model: Any) -> int:
    candidates: list[int] = []

    token_limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(token_limit, int) and 0 < token_limit < 10**7:
        candidates.append(token_limit)

    config_limit = getattr(model.config, "max_position_embeddings", None)
    if isinstance(config_limit, int) and config_limit > 0:
        candidates.append(config_limit)

    if not candidates:
        return 4096
    return min(candidates)


def _ensure_runtime() -> ModelRuntime:
    global _runtime
    if _runtime is not None:
        return _runtime

    with _runtime_lock:
        if _runtime is not None:
            return _runtime

        if not MODEL_PATH:
            raise RuntimeError("MODEL_PATH is required but missing.")

        print(f"[startup] loading tokenizer from {MODEL_PATH}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

        print(f"[startup] loading model from {MODEL_PATH}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()

        device = next(model.parameters()).device
        runtime = ModelRuntime(
            tokenizer=tokenizer,
            model=model,
            model_name=MODEL_NAME,
            model_path=MODEL_PATH,
            device=device,
            max_context_tokens=_infer_max_context_tokens(tokenizer, model),
        )
        _runtime = runtime

        print(
            f"[startup] model={runtime.model_name} device={runtime.device} "
            f"max_context_tokens={runtime.max_context_tokens}",
            flush=True,
        )
        return runtime


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def _token_ids(text: str, tokenizer: Any) -> list[int]:
    return tokenizer.encode(text or "", add_special_tokens=False)


def _special_prefix_ids(tokenizer: Any) -> list[int]:
    for token_id in (tokenizer.bos_token_id, tokenizer.eos_token_id):
        if token_id is not None:
            return [int(token_id)]
    return []


def _strip_stop_text(text: str, stop: list[str]) -> tuple[str, str | None]:
    earliest_index: int | None = None
    matched_stop: str | None = None

    for item in stop:
        if not item:
            continue
        idx = text.find(item)
        if idx == -1:
            continue
        if earliest_index is None or idx < earliest_index:
            earliest_index = idx
            matched_stop = item

    if earliest_index is None:
        return text, None
    return text[:earliest_index], matched_stop


def _build_generation_controls(tokenizer: Any, stop: list[str], presence_penalty: float, frequency_penalty: float):
    logits_processors = LogitsProcessorList()
    if presence_penalty != 0.0 or frequency_penalty != 0.0:
        logits_processors.append(PresenceFrequencyPenaltyProcessor(presence_penalty, frequency_penalty))

    stop_token_seqs = [_token_ids(item, tokenizer) for item in stop if item]
    stopping_criteria = StoppingCriteriaList()
    if any(stop_token_seqs):
        stopping_criteria.append(StopTokenCriteria(stop_token_seqs))

    return logits_processors, stopping_criteria


def generate_text(
    runtime: ModelRuntime,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    frequency_penalty: float,
    presence_penalty: float,
    stop: list[str],
) -> dict[str, Any]:
    inputs = runtime.tokenizer(prompt, return_tensors="pt")
    inputs = _to_device(inputs, runtime.device)

    do_sample = temperature > 0.0
    logits_processors, stopping_criteria = _build_generation_controls(
        runtime.tokenizer,
        stop,
        presence_penalty,
        frequency_penalty,
    )

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max(1, int(max_tokens)),
        "do_sample": do_sample,
        "repetition_penalty": max(float(repetition_penalty), 1.0),
    }
    if do_sample:
        gen_kwargs["temperature"] = max(float(temperature), 1e-5)
        gen_kwargs["top_p"] = min(max(float(top_p), 1e-5), 1.0)
        if int(top_k) > 0:
            gen_kwargs["top_k"] = int(top_k)
    if len(logits_processors) > 0:
        gen_kwargs["logits_processor"] = logits_processors
    if len(stopping_criteria) > 0:
        gen_kwargs["stopping_criteria"] = stopping_criteria

    with torch.no_grad():
        outputs = runtime.model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    text = runtime.tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
    text, matched_stop = _strip_stop_text(text, stop)
    finish_reason = "stop" if matched_stop is not None else "length"

    return {
        "text": text,
        "finish_reason": finish_reason,
    }


def continuation_logprob(runtime: ModelRuntime, prompt: str, continuation: str) -> float:
    prefix_ids = _special_prefix_ids(runtime.tokenizer)
    prompt_ids = _token_ids(prompt, runtime.tokenizer)
    continuation_ids = _token_ids(continuation, runtime.tokenizer)

    if not continuation_ids:
        return 0.0

    input_ids = torch.tensor([prefix_ids + prompt_ids + continuation_ids], dtype=torch.long, device=runtime.device)
    labels = input_ids.clone()
    labels[:, : len(prefix_ids) + len(prompt_ids)] = -100

    with torch.no_grad():
        outputs = runtime.model(input_ids=input_ids, labels=labels)

    target_count = int((labels != -100).sum().item())
    return float(-outputs.loss.item() * target_count)


def rolling_logprob(runtime: ModelRuntime, text: str) -> float:
    prefix_ids = _special_prefix_ids(runtime.tokenizer)
    text_ids = _token_ids(text, runtime.tokenizer)
    if not text_ids:
        return 0.0

    all_ids = prefix_ids + text_ids
    input_ids = torch.tensor([all_ids], dtype=torch.long)

    max_length = max(2, runtime.max_context_tokens)
    stride = max_length - 1
    prev_end_loc = 0
    total_neg_logprob = 0.0

    for begin_loc in range(0, input_ids.shape[1], stride):
        end_loc = min(begin_loc + max_length, input_ids.shape[1])
        trg_len = end_loc - prev_end_loc
        chunk_ids = input_ids[:, begin_loc:end_loc].to(runtime.device)
        target_ids = chunk_ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = runtime.model(input_ids=chunk_ids, labels=target_ids)

        target_count = int((target_ids != -100).sum().item())
        if target_count > 0:
            total_neg_logprob += outputs.loss.item() * target_count

        prev_end_loc = end_loc
        if end_loc == input_ids.shape[1]:
            break

    return float(-total_neg_logprob)


@app.get("/healthz")
def healthz():
    try:
        runtime = _ensure_runtime()
        return jsonify(
            {
                "status": "ok",
                "model_name": runtime.model_name,
                "model_path": runtime.model_path,
            }
        )
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500


@app.route("/v1/models", methods=["GET"])
def models():
    runtime = _ensure_runtime()
    return jsonify(
        {
            "object": "list",
            "data": [{"id": runtime.model_name, "object": "model"}],
        }
    )


@app.route("/v1/completions", methods=["POST"])
def completions():
    runtime = _ensure_runtime()
    data = request.get_json(force=True)

    prompt = str(data.get("prompt", ""))
    max_tokens = int(data.get("max_tokens", data.get("max_new_tokens", DEFAULT_MAX_TOKENS)) or DEFAULT_MAX_TOKENS)
    temperature = float(data.get("temperature", 0.0) or 0.0)
    top_p = float(data.get("top_p", 1.0) or 1.0)
    top_k = int(data.get("top_k", 0) or 0)
    repetition_penalty = float(data.get("repetition_penalty", 1.0) or 1.0)
    frequency_penalty = float(data.get("frequency_penalty", 0.0) or 0.0)
    presence_penalty = float(data.get("presence_penalty", 0.0) or 0.0)
    stop = data.get("stop", [])
    if isinstance(stop, str):
        stop = [stop]
    stop = [str(item) for item in stop if item is not None]

    t0 = time.time()
    result = generate_text(
        runtime,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        stop=stop,
    )
    elapsed = time.time() - t0
    print(
        f"[completions] prompt_len={len(prompt)} max_tokens={max_tokens} "
        f"temperature={temperature} elapsed={elapsed:.3f}s finish={result['finish_reason']}",
        flush=True,
    )

    return jsonify(
        {
            "id": "cmpl-local",
            "object": "text_completion",
            "model": runtime.model_name,
            "choices": [
                {
                    "index": 0,
                    "text": result["text"],
                    "finish_reason": result["finish_reason"],
                }
            ],
        }
    )


@app.route("/v1/loglikelihood", methods=["POST"])
def loglikelihood():
    runtime = _ensure_runtime()
    data = request.get_json(force=True)

    prompt = str(data.get("prompt", ""))
    continuation = str(data.get("continuation", ""))

    t0 = time.time()
    logprob = continuation_logprob(runtime, prompt, continuation)
    elapsed = time.time() - t0
    print(
        f"[loglikelihood] prompt_len={len(prompt)} continuation_len={len(continuation)} "
        f"elapsed={elapsed:.3f}s",
        flush=True,
    )

    return jsonify(
        {
            "object": "loglikelihood",
            "model": runtime.model_name,
            "logprob": logprob,
        }
    )


@app.route("/v1/loglikelihood_rolling", methods=["POST"])
def loglikelihood_rolling():
    runtime = _ensure_runtime()
    data = request.get_json(force=True)

    prompt = str(data.get("prompt", ""))

    t0 = time.time()
    logprob = rolling_logprob(runtime, prompt)
    elapsed = time.time() - t0
    print(
        f"[rolling] prompt_len={len(prompt)} elapsed={elapsed:.3f}s",
        flush=True,
    )

    return jsonify(
        {
            "object": "loglikelihood_rolling",
            "model": runtime.model_name,
            "logprob": logprob,
        }
    )


if __name__ == "__main__":
    _ensure_runtime()
    app.run(host=HOST, port=PORT, threaded=True)
