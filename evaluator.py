#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
import os
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence


ROLLING_ALPHA = float(os.environ.get("ROLLING_ALPHA", "1.0"))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def normalize_text(s: Optional[str]) -> str:
    if s is None:
        return ""
    return " ".join(str(s).strip().lower().split())


def extract_last_number(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))
    return nums[-1] if nums else None


def token_f1_like(a: str, b: str) -> float:
    a_toks = normalize_text(a).split()
    b_toks = normalize_text(b).split()

    if not a_toks and not b_toks:
        return 1.0
    if not a_toks or not b_toks:
        return 0.0

    a_count: Dict[str, int] = {}
    b_count: Dict[str, int] = {}

    for t in a_toks:
        a_count[t] = a_count.get(t, 0) + 1
    for t in b_toks:
        b_count[t] = b_count.get(t, 0) + 1

    common = 0
    for t, c in a_count.items():
        common += min(c, b_count.get(t, 0))

    if common == 0:
        return 0.0

    precision = common / len(a_toks)
    recall = common / len(b_toks)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def string_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def looks_numeric_dataset(reference: Dict[str, Any]) -> bool:
    source = str(reference.get("source", "")).lower()
    task_name = str(reference.get("meta", {}).get("task_name", "")).lower()
    hay = f"{source} {task_name}"
    numeric_sources = {"gsm8k", "svamp", "math", "asdiv", "aqua", "mawps"}
    return any(x in hay for x in numeric_sources)


def score_generate_single(
    pred: str,
    dataset_ref: str,
    model_ref: str,
    reference_meta: Dict[str, Any],
) -> float:
    pred_norm = normalize_text(pred)
    dataset_ref_norm = normalize_text(dataset_ref)
    model_ref_norm = normalize_text(model_ref)

    if not pred_norm:
        return 0.0

    pred_num = extract_last_number(pred)
    dataset_num = extract_last_number(dataset_ref)
    model_num = extract_last_number(model_ref)

    # 数值题优先按最终数字答案判断
    if looks_numeric_dataset(reference_meta):
        if dataset_num is not None and pred_num is not None:
            return 1.0 if pred_num == dataset_num else 0.0
        if model_num is not None and pred_num is not None:
            return 1.0 if pred_num == model_num else 0.0

    # 完全一致优先
    if pred_norm == dataset_ref_norm or pred_norm == model_ref_norm:
        return 1.0

    # 再做软匹配
    contains_ds = 1.0 if dataset_ref_norm and (pred_norm in dataset_ref_norm or dataset_ref_norm in pred_norm) else 0.0
    contains_model = 1.0 if model_ref_norm and (pred_norm in model_ref_norm or model_ref_norm in pred_norm) else 0.0

    score = max(
        contains_ds,
        contains_model,
        token_f1_like(pred_norm, dataset_ref_norm),
        token_f1_like(pred_norm, model_ref_norm),
        string_similarity(pred_norm, dataset_ref_norm),
        string_similarity(pred_norm, model_ref_norm),
    )
    return clamp01(score)


def evaluate_generate(messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if not messages:
        return 0.0

    dataset_ref = reference.get("reference_answer", "") or ""
    model_ref = reference.get("model_reference_answer", "") or ""

    # 统一成 list，便于多 message 对齐
    if not isinstance(dataset_ref, list):
        dataset_refs = [str(dataset_ref)] * len(messages)
    else:
        dataset_refs = [str(x) for x in dataset_ref]

    if not isinstance(model_ref, list):
        model_refs = [str(model_ref)] * len(messages)
    else:
        model_refs = [str(x) for x in model_ref]

    subscores: List[float] = []
    for i, m in enumerate(messages):
        pred = str(m.get("response", "") or "")
        ds_ref = dataset_refs[i] if i < len(dataset_refs) else dataset_refs[-1]
        md_ref = model_refs[i] if i < len(model_refs) else model_refs[-1]
        subscores.append(score_generate_single(pred, ds_ref, md_ref, reference))

    return sum(subscores) / len(subscores)


def evaluate_loglikelihood(messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if not messages:
        return 0.0

    vals: List[float] = []
    for m in messages:
        try:
            vals.append(float(m.get("accuracy")))
        except Exception:
            vals.append(float("-inf"))

    pred_idx = max(range(len(vals)), key=lambda i: vals[i])

    ref_idx = reference.get("model_reference_argmax_index", None)
    if ref_idx is None:
        ref_idx = reference.get("answer_index", None)

    return 1.0 if ref_idx is not None and pred_idx == int(ref_idx) else 0.0


def rolling_single_score(pred_total_logprob: float, ref_total_logprob: float, token_count: int) -> float:
    delta = abs(float(pred_total_logprob) - float(ref_total_logprob)) / max(int(token_count), 1)
    return clamp01(math.exp(-ROLLING_ALPHA * delta))


def evaluate_rolling(messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if not messages:
        return 0.0

    ref_lp = reference.get("model_reference_rolling_logprob", None)
    ref_tc = reference.get("model_reference_token_count", None)

    if ref_lp is None:
        return 0.0

    if isinstance(ref_lp, list):
        if not isinstance(ref_tc, list):
            ref_tc = [1] * len(ref_lp)

        subscores: List[float] = []
        for i, m in enumerate(messages):
            try:
                pred = float(m.get("accuracy"))
            except Exception:
                subscores.append(0.0)
                continue

            if i >= len(ref_lp):
                subscores.append(0.0)
                continue

            token_count = ref_tc[i] if i < len(ref_tc) else 1
            subscores.append(rolling_single_score(pred, float(ref_lp[i]), int(token_count)))

        return sum(subscores) / len(subscores) if subscores else 0.0

    try:
        pred = float(messages[0].get("accuracy"))
    except Exception:
        return 0.0

    token_count = 1 if ref_tc is None else int(ref_tc)
    return rolling_single_score(pred, float(ref_lp), token_count)


def evaluate_task(req_type: str, messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if req_type == "generate_until":
        return evaluate_generate(messages, reference)
    if req_type == "loglikelihood":
        return evaluate_loglikelihood(messages, reference)
    if req_type == "loglikelihood_rolling":
        return evaluate_rolling(messages, reference)
    return 0.0