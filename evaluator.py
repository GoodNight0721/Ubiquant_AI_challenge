#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
import os
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence


ROLLING_ALPHA = float(os.environ.get("ROLLING_ALPHA", "1.0"))
ROLLING_TOL_PER_TOKEN = float(os.environ.get("ROLLING_TOL_PER_TOKEN", "0.02"))
GENERATE_STRICT_EXACT = os.environ.get("GENERATE_STRICT_EXACT", "0") == "1"
GENERATE_TEXT_F1_WEIGHT = float(os.environ.get("GENERATE_TEXT_F1_WEIGHT", "0.7"))
GENERATE_STRING_SIM_WEIGHT = float(os.environ.get("GENERATE_STRING_SIM_WEIGHT", "0.3"))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def normalize_unicode(s: Optional[str]) -> str:
    if s is None:
        return ""
    return unicodedata.normalize("NFKC", str(s))


def normalize_text(s: Optional[str]) -> str:
    t = normalize_unicode(s)
    t = t.replace("\u200b", " ")
    t = re.sub(r"\s+", " ", t)
    return t.strip().lower()


def normalize_for_exact(s: Optional[str]) -> str:
    t = normalize_text(s)
    t = remove_think_blocks(t)
    t = strip_common_answer_prefix(t)
    t = re.sub(r"[，。！？、；：,.!?;:]+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def is_finite_number(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def unique_preserve_order(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        x = str(x).strip()
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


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


def item_for_index(items: List[Dict[str, Any]], i: int) -> Dict[str, Any]:
    if not items:
        return {}
    if i < len(items):
        return items[i]
    return items[-1]


def strip_untils(text: str, msg: Dict[str, Any]) -> str:
    gen_kwargs = msg.get("eval_gen_kwargs") or {}
    stops = gen_kwargs.get("until") or []
    if isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or not stops:
        return str(text or "")

    raw = str(text or "")
    best_idx: Optional[int] = None
    for s in stops:
        if not s:
            continue
        idx = raw.find(str(s))
        if idx != -1 and (best_idx is None or idx < best_idx):
            best_idx = idx

    return raw if best_idx is None else raw[:best_idx]


def remove_think_blocks(text: str) -> str:
    t = str(text or "")
    t = re.sub(r"<think>.*?</think>", " ", t, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"\[think\].*?\[/think\]", " ", t, flags=re.IGNORECASE | re.DOTALL)
    t = re.sub(r"<\|.*?\|>", " ", t)
    return " ".join(t.split())


def strip_common_answer_prefix(text: str) -> str:
    t = str(text or "").strip()
    patterns = [
        r"^(?:final answer|final|answer|ans)\s*[:：]\s*",
        r"^(?:the answer is|answer is)\s+",
        r"^####\s*",
        r"^所以答案是\s*",
        r"^答案是\s*",
    ]
    for p in patterns:
        t = re.sub(p, "", t, flags=re.IGNORECASE).strip()
    return t


def extract_boxed(text: str) -> List[str]:
    t = str(text or "")
    out = []

    # Simple \boxed{...}
    out.extend(re.findall(r"\\boxed\{([^{}]+)\}", t))

    # Fallback for one-level nested / malformed endings.
    for m in re.finditer(r"\\boxed\{", t):
        start = m.end()
        depth = 1
        j = start
        while j < len(t):
            if t[j] == "{":
                depth += 1
            elif t[j] == "}":
                depth -= 1
                if depth == 0:
                    out.append(t[start:j])
                    break
            j += 1

    return unique_preserve_order(out)


def extract_final_segments(text: str) -> List[str]:
    t = str(text or "")
    patterns = [
        r"####\s*(.+)$",
        r"(?:final answer|final|answer|ans)\s*[:：]\s*(.+)$",
        r"(?:the answer is|answer is)\s+(.+)$",
        r"(?:therefore|thus|so)\s*[,:]?\s*(.+)$",
        r"(?:答案是|所以答案是)\s*(.+)$",
    ]
    out: List[str] = []
    for p in patterns:
        m = re.search(p, t, flags=re.IGNORECASE | re.DOTALL)
        if m:
            out.append(m.group(1).strip())
    return unique_preserve_order(out)


def extract_last_line(text: str) -> str:
    lines = [x.strip() for x in str(text or "").splitlines() if x.strip()]
    return lines[-1] if lines else str(text or "").strip()


def parse_fraction_or_decimal(s: str) -> Optional[str]:
    t = normalize_unicode(s).strip()
    t = t.replace(",", "")
    t = t.replace("$", "")
    t = t.replace("￥", "")
    t = t.replace("%", "")

    frac_m = re.fullmatch(r"([+-]?\d+)\s*/\s*([+-]?\d+)", t)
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
        d = Decimal(t)
        # Avoid scientific notation when possible.
        out = format(d.normalize(), "f")
        out = out.rstrip("0").rstrip(".")
        return out or "0"
    except InvalidOperation:
        return None


def extract_numbers(text: str) -> List[str]:
    t = normalize_unicode(remove_think_blocks(text)).replace(",", "")

    # Include fractions first.
    candidates = re.findall(
        r"[+-]?\d+\s*/\s*[+-]?\d+|[+-]?(?:\d+\.\d+|\d+|\.\d+)(?:%|\b)",
        t,
    )

    out: List[str] = []
    for c in candidates:
        v = parse_fraction_or_decimal(c)
        if v is not None:
            out.append(v)

    return unique_preserve_order(out)


def extract_choice_letters(text: str) -> List[str]:
    t = normalize_unicode(remove_think_blocks(text)).upper()

    patterns = [
        r"(?:答案|ANSWER|OPTION|CHOICE)\s*(?:IS|:|：)?\s*\(?([A-F])\)?",
        r"\(([A-F])\)",
        r"\b([A-F])\s*[\.\):：]",
        r"\b([A-F])\b",
    ]

    out: List[str] = []
    for p in patterns:
        out.extend(re.findall(p, t))
    return unique_preserve_order(out)


def extract_yes_no(text: str) -> List[str]:
    t = normalize_text(remove_think_blocks(text))
    out: List[str] = []

    if re.search(r"\byes\b|\btrue\b|\bcorrect\b|是|正确", t):
        out.append("yes")
    if re.search(r"\bno\b|\bfalse\b|\bincorrect\b|否|不正确|错误", t):
        out.append("no")

    return unique_preserve_order(out)


def build_answer_candidates(text: str) -> Dict[str, List[str]]:
    raw = str(text or "")
    no_think = remove_think_blocks(raw)

    segments = [
        raw,
        no_think,
        extract_last_line(no_think),
        strip_common_answer_prefix(extract_last_line(no_think)),
    ]
    segments.extend(extract_boxed(no_think))
    segments.extend(extract_final_segments(no_think))

    texts = unique_preserve_order(
        [normalize_for_exact(x) for x in segments if normalize_for_exact(x)]
    )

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
        "gsm8k",
        "svamp",
        "math",
        "asdiv",
        "aqua",
        "mawps",
        "sciq",
        "arc_challenge",
        "competition_math",
    }
    return any(x in s for x in numeric_sources)


def numeric_equal(a: str, b: str) -> bool:
    pa = parse_fraction_or_decimal(a)
    pb = parse_fraction_or_decimal(b)
    if pa is None or pb is None:
        return False

    try:
        return Fraction(pa) == Fraction(pb)
    except Exception:
        try:
            return Decimal(pa) == Decimal(pb)
        except Exception:
            return pa == pb


def semantic_score(pred: str, gold: str, source: str = "") -> float:
    pred_c = build_answer_candidates(pred)
    gold_c = build_answer_candidates(gold)

    # 1) Numeric questions: exact numeric equality.
    if looks_numeric_dataset(source) or gold_c["numbers"]:
        if pred_c["numbers"] and gold_c["numbers"]:
            if any(numeric_equal(p, g) for p in pred_c["numbers"] for g in gold_c["numbers"]):
                return 1.0
        # If gold is numeric, do not give fuzzy text score.
        if gold_c["numbers"]:
            return 0.0

    # 2) Multiple choice.
    if gold_c["letters"]:
        if pred_c["letters"] and any(p == g for p in pred_c["letters"] for g in gold_c["letters"]):
            return 1.0
        return 0.0

    # 3) Yes/no.
    if gold_c["yesno"]:
        if pred_c["yesno"] and any(p == g for p in pred_c["yesno"] for g in gold_c["yesno"]):
            return 1.0
        return 0.0

    # 4) Strict exact mode.
    if GENERATE_STRICT_EXACT:
        pred_texts = pred_c["texts"] or [normalize_for_exact(pred)]
        gold_texts = gold_c["texts"] or [normalize_for_exact(gold)]
        return 1.0 if any(p == g for p in pred_texts for g in gold_texts) else 0.0

    # 5) Text similarity.
    best = 0.0
    pred_texts = pred_c["texts"] or [normalize_for_exact(pred)]
    gold_texts = gold_c["texts"] or [normalize_for_exact(gold)]

    for p in pred_texts:
        for g in gold_texts:
            if not p or not g:
                continue

            if p == g:
                return 1.0

            # Short answer containment.
            if len(g) <= 32 and (p in g or g in p):
                best = max(best, 1.0)
                continue

            f1 = token_f1_like(p, g)
            sim = string_similarity(p, g)
            combined = GENERATE_TEXT_F1_WEIGHT * f1 + GENERATE_STRING_SIM_WEIGHT * sim
            best = max(best, combined)

    return clamp01(best)


def generate_single_score(msg: Dict[str, Any], item: Dict[str, Any]) -> float:
    raw_pred = str(msg.get("response", "") or "")
    pred = strip_untils(raw_pred, msg).strip()

    if not pred:
        return 0.0

    dataset_ref = str(item.get("reference_answer", "") or "")
    model_ref = str(item.get("model_reference_answer", "") or "")
    source = str(item.get("source", "") or "")

    # Prefer dataset gold when available; otherwise use model reference.
    gold = dataset_ref if dataset_ref else model_ref
    if not gold:
        return 0.0

    absolute_score = semantic_score(pred, gold, source)

    # C_i = absolute_score / reference_score, capped at 1.
    # If model_ref is absent or itself scores poorly, fall back to absolute_score.
    if not model_ref:
        return clamp01(absolute_score)

    reference_score = semantic_score(model_ref, gold, source)
    if reference_score <= 1e-8:
        return clamp01(absolute_score)

    return clamp01(min(1.0, absolute_score / reference_score))


def evaluate_generate(messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if not messages:
        return 0.0

    items = get_eval_items(reference)
    subscores: List[float] = []

    for i, m in enumerate(messages):
        item = item_for_index(items, i)
        subscores.append(generate_single_score(m, item))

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

    if ref_idx is None:
        ref_logps = item0.get("model_reference_logprobs", None)
        if isinstance(ref_logps, list) and ref_logps:
            try:
                ref_vals = [float(x) if is_finite_number(x) else float("-inf") for x in ref_logps]
                ref_idx = max(range(len(ref_vals)), key=lambda i: ref_vals[i])
            except Exception:
                ref_idx = None

    if ref_idx is None:
        return 0.0

    try:
        return 1.0 if pred_idx == int(ref_idx) else 0.0
    except Exception:
        return 0.0


def rolling_single_score(pred_total_logprob: float, ref_total_logprob: float, token_count: int) -> float:
    if token_count <= 0:
        return 0.0

    if not math.isfinite(float(pred_total_logprob)) or not math.isfinite(float(ref_total_logprob)):
        return 0.0

    delta = abs(float(pred_total_logprob) - float(ref_total_logprob)) / max(int(token_count), 1)

    # Very small per-token deviations are effectively full score in local simulation.
    if delta <= ROLLING_TOL_PER_TOKEN:
        return 1.0

    return clamp01(math.exp(-ROLLING_ALPHA * (delta - ROLLING_TOL_PER_TOKEN)))


def evaluate_rolling(messages: Sequence[Dict[str, Any]], reference: Dict[str, Any]) -> float:
    if not messages:
        return 0.0

    items = get_eval_items(reference)
    subscores: List[float] = []

    for i, m in enumerate(messages):
        item = item_for_index(items, i)

        if "model_reference_rolling_logprob" not in item:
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

        try:
            ref_lp = float(item["model_reference_rolling_logprob"])
            token_count = int(item.get("model_reference_token_count", item.get("token_count", 1)))
        except Exception:
            subscores.append(0.0)
            continue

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