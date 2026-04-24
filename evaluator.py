#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
import os
import re
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence


ROLLING_ALPHA = float(os.environ.get("ROLLING_ALPHA", "1.0"))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def normalize_text(s: Optional[str]) -> str:
    if s is None:
        return ""
    return " ".join(str(s).strip().lower().split())


def is_finite_number(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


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


def get_eval_items(reference: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = reference.get("items")
    if isinstance(items, list) and items:
        return items
    return [reference]


def strip_untils(text: str, msg: Dict[str, Any]) -> str:
    gen_kwargs = msg.get("eval_gen_kwargs") or {}
    stops = gen_kwargs.get("until") or []
    if not isinstance(stops, list) or not stops:
        return text

    best_idx: Optional[int] = None
    for s in stops:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (best_idx is None or idx < best_idx):
            best_idx = idx

    return text if best_idx is None else text[:best_idx]


def remove_think_blocks(text: str) -> str:
    t = str(text)
    t = re.sub(r"<think>.*?</think>", " ", t, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"\[think\].*?\[/think\]", " ", t, flags=re.IGNORECASE | re.DOTALL)
    return " ".join(t.split())


def extract_boxed(text: str) -> List[str]:
    return re.findall(r"\\boxed\{([^{}]+)\}", text)


def extract_final_segments(text: str) -> List[str]:
    patterns = [
        r"(?:final answer|final|answer)\s*[:：]\s*(.+)$",
        r"(?:the answer is|answer is)\s+(.+)$",
        r"(?:therefore|thus|so)\s*[,:]?\s*(.+)$",
    ]
    out: List[str] = []
    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE | re.DOTALL)
        if m:
            out.append(m.group(1).strip())
    return out


def extract_last_line(text: str) -> str:
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return lines[-1] if lines else text.strip()


def parse_fraction_or_decimal(s: str) -> Optional[str]:
    s = s.strip()
    s = s.replace(",", "")

    frac_m = re.fullmatch(r"([+-]?\d+)\s*/\s*(\d+)", s)
    if frac_m:
        try:
            num = int(frac_m.group(1))
            den = int(frac_m.group(2))
            if den == 0:
                return None
            return str(Fraction(num, den))
        except Exception:
            return None

    try:
        d = Decimal(s)
        return format(d.normalize(), "f").rstrip("0").rstrip(".") or "0"
    except InvalidOperation:
        return None


def extract_numbers(text: str) -> List[str]:
    out: List[str] = []
    for x in re.findall(r"[+-]?\d+(?:\.\d+)?|[+-]?\d+\s*/\s*\d+", text.replace(",", "")):
        v = parse_fraction_or_decimal(x)
        if v is not None:
            out.append(v)
    return unique_preserve_order(out)


def extract_choice_letters(text: str) -> List[str]:
    letters = re.findall(r"\b([A-F])\b", text.upper())
    return unique_preserve_order(letters)


def extract_yes_no(text: str) -> List[str]:
    t = normalize_text(text)
    out: List[str] = []
    if re.search(r"\byes\b", t):
        out.append("yes")
    if re.search(r"\bno\b", t):
        out.append("no")
    return out


def unique_preserve_order(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        if x not in seen and x != "":
            seen.add(x)
            out.append(x)
    return out


def build_answer_candidates(text: str) -> Dict[str, List[str]]:
    raw = str(text or "")
    no_think = remove_think_blocks(raw)

    texts = [
        normalize_text(raw),
        normalize_text(no_think),
        normalize_text(extract_last_line(no_think)),
    ]
    texts.extend(normalize_text(x) for x in extract_boxed(no_think))
    texts.extend(normalize_text(x) for x in extract_final_segments(no_think))

    texts = unique_preserve_order([x for x in texts if x])

    numbers = extract_numbers(no_think)
    letters = extract_choice_letters(no_think)
    yesno = extract_yes_no(no_think)

    return {
        "texts": texts,
        "numbers": numbers,
        "letters": letters,
        "yesno": yesno,
    }


def looks_numeric_dataset(source: str) -> bool:
    s = normalize_text(source)
    numeric_sources = {
        "gsm8k", "svamp", "math", "asdiv", "aqua", "mawps",
        "sciq", "arc_challenge"
    }
    return any(x in s for x in numeric_sources)


def semantic_score(pred: str, gold: str, source: str = "") -> float:
    pred_c = build_answer_candidates(pred)
    gold_c = build_answer_candidates(gold)

    # 1) 数值题优先
    if looks_numeric_dataset(source) or (gold_c["numbers"] and pred_c["numbers"]):
        if pred_c["numbers"] and gold_c["numbers"]:
            if any(p == g for p in pred_c["numbers"] for g in gold_c["numbers"]):
                return 1.0
            return 0.0

    # 2) 选项题
    if gold_c["letters"]:
        if pred_c["letters"] and any(p == g for p in pred_c["letters"] for g in gold_c["letters"]):
            return 1.0
        return 0.0

    # 3) 是非题
    if gold_c["yesno"]:
        if pred_c["yesno"] and any(p == g for p in pred_c["yesno"] for g in gold_c["yesno"]):
            return 1.0
        return 0.0

    # 4) 文本语义近似
    best = 0.0
    pred_texts = pred_c["texts"] or [normalize_text(pred)]
    gold_texts = gold_c["texts"] or [normalize_text(gold)]

    for p in pred_texts:
        for g in gold_texts:
            if not p or not g:
                continue

            if p == g:
                return 1.0

            # 短答案包含关系，视作答对
            if len(g) <= 32 and (p in g or g in p):
                best = max(best, 1.0)
                continue

            best = max(best, token_f1_like(p, g))
            best = max(best, string_similarity(p, g))

    return clamp01(best)


def generate_single_score(msg: Dict[str, Any], item: Dict[str, Any]) -> float:
    raw_pred = str(msg.get("response", "") or "")
    pred = strip_untils(raw_pred, msg).strip()

    if not pred:
        return 0.0

    dataset_ref = str(item.get("reference_answer", "") or "")
    model_ref = str(item.get("model_reference_answer", "") or "")
    source = str(item.get("source", "") or "")

    # 开发文档：C_i = absolute_score / reference_score（不超过 1）
    # 本地近似实现：
    # - gold 以 dataset_ref 为主（FAQ 明确判分用的答案一定正确）
    # - 若有 model_ref，则用同一 absolute scorer 算出 reference_score 做修正
    gold = dataset_ref if dataset_ref else model_ref
    if not gold:
        return 0.0

    absolute_score = semantic_score(pred, gold, source)
    if not model_ref:
        return absolute_score

    reference_score = semantic_score(model_ref, gold, source)
    if reference_score <= 1e-8:
        return absolute_score

    return clamp01(min(1.0, absolute_score / reference_score))


def evaluate_generate(messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if not messages:
        return 0.0

    items = get_eval_items(reference)
    subscores: List[float] = []

    for i, m in enumerate(messages):
        item = items[i] if i < len(items) else items[-1]
        subscores.append(generate_single_score(m, item))

    # FAQ：同一 task 多 message 取平均
    return sum(subscores) / len(subscores) if subscores else 0.0


def evaluate_loglikelihood(messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if not messages:
        return 0.0

    vals: List[float] = []
    for m in messages:
        try:
            v = float(m.get("accuracy"))
            if not math.isfinite(v):
                v = float("-inf")
            vals.append(v)
        except Exception:
            vals.append(float("-inf"))

    pred_idx = max(range(len(vals)), key=lambda i: vals[i])

    items = get_eval_items(reference)
    item0 = items[0] if items else reference

    ref_idx = item0.get("answer_index", None)
    if ref_idx is None:
        ref_idx = item0.get("model_reference_argmax_index", None)

    return 1.0 if ref_idx is not None and pred_idx == int(ref_idx) else 0.0


def rolling_single_score(pred_total_logprob: float, ref_total_logprob: float, token_count: int) -> float:
    # 官方口径：越接近参考值越高分
    # 本地近似：按平均每 token logprob 偏差做指数衰减
    delta = abs(float(pred_total_logprob) - float(ref_total_logprob)) / max(int(token_count), 1)
    return clamp01(math.exp(-ROLLING_ALPHA * delta))


def evaluate_rolling(messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if not messages:
        return 0.0

    items = get_eval_items(reference)
    subscores: List[float] = []

    for i, m in enumerate(messages):
        item = items[i] if i < len(items) else items[-1]

        if "model_reference_rolling_logprob" not in item or "model_reference_token_count" not in item:
            subscores.append(0.0)
            continue

        try:
            pred = float(m.get("accuracy"))
            if not math.isfinite(pred):
                subscores.append(0.0)
                continue
        except Exception:
            subscores.append(0.0)
            continue

        ref_lp = float(item["model_reference_rolling_logprob"])
        token_count = int(item["model_reference_token_count"])
        subscores.append(rolling_single_score(pred, ref_lp, token_count))

    return sum(subscores) / len(subscores) if subscores else 0.0


def evaluate_task(req_type: str, messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if req_type == "generate_until":
        return evaluate_generate(messages, reference)
    if req_type == "loglikelihood":
        return evaluate_loglikelihood(messages, reference)
    if req_type == "loglikelihood_rolling":
        return evaluate_rolling(messages, reference)
    return 0.0
