#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import random
import threading
import time
from collections import defaultdict, deque
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
SIM_DIR = BASE_DIR / "sim_benchmark"

STREAM_PATH = Path(os.environ.get("STREAM_PATH", str(SIM_DIR / "sim_stream.jsonl")))
POOL_PATH = Path(os.environ.get("POOL_PATH", str(SIM_DIR / "sim_task_pool.json")))

PORT = int(os.environ.get("MOCK_PORT", "8003"))
SEED = int(os.environ.get("MOCK_SEED", "42"))

TASK_TTL_BEFORE_ASK_S = int(os.environ.get("TASK_TTL_BEFORE_ASK_S", "300"))
QUERY_RATE_LIMIT_PER_S = int(os.environ.get("QUERY_RATE_LIMIT_PER_S", "32"))
ASK_RATE_LIMIT_PER_S = int(os.environ.get("ASK_RATE_LIMIT_PER_S", "32"))
MAX_INFLIGHT_PER_USER = int(os.environ.get("MAX_INFLIGHT_PER_USER", "64"))

RELEASE_BATCH_SIZE = int(os.environ.get("RELEASE_BATCH_SIZE", "2"))
RELEASE_INTERVAL_S = float(os.environ.get("RELEASE_INTERVAL_S", "2.0"))
COMPETITION_MODE = os.environ.get("COMPETITION_MODE", "preliminary")


def _parse_set_env(name: str, default: str = "") -> Set[str]:
    raw = os.environ.get(name, default).strip()
    if not raw:
        return set()
    return {x.strip() for x in raw.split(",") if x.strip()}


ALLOWED_TYPES = _parse_set_env("ALLOWED_TYPES", "generate_until")
ALLOWED_SLAS = _parse_set_env("ALLOWED_SLAS", "")
MAX_GEN_TOKS_FILTER = int(os.environ.get("MAX_GEN_TOKS_FILTER", "64"))
MAX_TASKS_KEEP = int(os.environ.get("MAX_TASKS_KEEP", "0"))
MIN_REWARD_FILTER = float(os.environ.get("MIN_REWARD_FILTER", "0"))

SLA_TTFT = {
    "Bronze": 10.0,
    "Silver": 8.0,
    "Gold": 6.0,
    "Platinum": 4.0,
    "Diamond": 2.0,
    "Stellar": 1.5,
    "Glorious": 0.8,
    "Supreme": 0.5,
}


class User(BaseModel):
    name: str
    token: str


class ParamQuery(BaseModel):
    token: str


class ParamAsk(BaseModel):
    token: str
    task_id: int
    sla: str


class SubmitPayload(BaseModel):
    user: User
    msg: Dict[str, Any]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def now() -> float:
    return time.time()


def normalize_text(s: Optional[str]) -> str:
    if s is None:
        return ""
    return " ".join(str(s).strip().lower().split())


def extract_last_number(text: str) -> Optional[str]:
    import re
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def task_max_gen_toks(task: Dict[str, Any]) -> int:
    msgs = task.get("messages", []) or []
    mx = 0
    for m in msgs:
        gk = m.get("eval_gen_kwargs", {}) or {}
        try:
            mx = max(mx, int(gk.get("max_gen_toks", 0) or 0))
        except Exception:
            pass
    return mx


class SimpleRateLimiter:
    def __init__(self):
        self.buckets = {}
        self.lock = threading.Lock()

    def check(self, key: str, limit_per_s: int):
        t = now()
        with self.lock:
            remain, last_t = self.buckets.get(key, (limit_per_s, t))
            elapsed = t - last_t
            remain = min(limit_per_s, remain + elapsed * limit_per_s)
            if remain < 1.0:
                raise HTTPException(429, "Rate limit exceeded")
            remain -= 1.0
            self.buckets[key] = (remain, t)


rate_limiter = SimpleRateLimiter()


def build_filtered_dataset(stream_rows: List[Dict[str, Any]], task_pool: Dict[str, Dict[str, Any]]):
    kept_stream: List[Dict[str, Any]] = []
    kept_pool: Dict[str, Dict[str, Any]] = {}

    dropped_type = dropped_sla = dropped_genlen = dropped_missing = dropped_reward = 0

    for ov in stream_rows:
        task_id = str(ov.get("task_id"))
        if task_id not in task_pool:
            dropped_missing += 1
            continue

        full_task = task_pool[task_id]
        req_type = str(ov.get("eval_request_type") or "")
        target_sla = str(ov.get("target_sla") or "")
        reward = float(ov.get("target_reward") or 0.0)

        if ALLOWED_TYPES and req_type not in ALLOWED_TYPES:
            dropped_type += 1
            continue
        if ALLOWED_SLAS and target_sla not in ALLOWED_SLAS:
            dropped_sla += 1
            continue
        if MIN_REWARD_FILTER > 0 and reward < MIN_REWARD_FILTER:
            dropped_reward += 1
            continue
        if req_type == "generate_until" and MAX_GEN_TOKS_FILTER > 0:
            mx = task_max_gen_toks(full_task)
            if mx > MAX_GEN_TOKS_FILTER:
                dropped_genlen += 1
                continue

        kept_stream.append(ov)
        kept_pool[task_id] = full_task
        if MAX_TASKS_KEEP > 0 and len(kept_stream) >= MAX_TASKS_KEEP:
            break

    stats = {
        "original_stream_rows": len(stream_rows),
        "kept_stream_rows": len(kept_stream),
        "kept_pool_tasks": len(kept_pool),
        "dropped_type": dropped_type,
        "dropped_sla": dropped_sla,
        "dropped_genlen": dropped_genlen,
        "dropped_missing": dropped_missing,
        "dropped_reward": dropped_reward,
        "allowed_types": sorted(ALLOWED_TYPES) if ALLOWED_TYPES else [],
        "allowed_slas": sorted(ALLOWED_SLAS) if ALLOWED_SLAS else [],
        "max_gen_toks_filter": MAX_GEN_TOKS_FILTER,
        "max_tasks_keep": MAX_TASKS_KEEP,
        "min_reward_filter": MIN_REWARD_FILTER,
    }
    return kept_stream, kept_pool, stats


class RealisticMockPlatform:
    def __init__(self, stream_rows: List[Dict[str, Any]], task_pool: Dict[str, Dict[str, Any]], seed: int = 42):
        self.rng = random.Random(seed)
        self.all_stream = stream_rows[:]
        self.task_pool = task_pool
        self.pending_release = deque(self.all_stream)
        self.open_tasks: Dict[int, Dict[str, Any]] = {}
        self.queried_by_user = defaultdict(set)
        self.inflight_by_user = defaultdict(set)
        self.user_names: Dict[str, str] = {}
        self.task_generated_at: Dict[int, float] = {}
        self.task_asked_at: Dict[int, float] = {}
        self.task_submit_at: Dict[int, float] = {}
        self.task_owner: Dict[int, str] = {}
        self.task_first_submit_kept: set[int] = set()
        self.score_by_user = defaultdict(float)
        self.tasks_completed_by_user = defaultdict(int)
        self.tasks_accepted_by_user = defaultdict(int)
        self.correctness_sum_by_user = defaultdict(float)
        self.latency_sum_ms_by_user = defaultdict(float)
        self.query_cursor_by_user = defaultdict(int)
        self.lock = threading.Lock()
        self._stop = False
        self._release_thread = threading.Thread(target=self._release_loop, daemon=True)
        self._release_thread.start()

    def shutdown(self):
        self._stop = True

    def _release_loop(self):
        while not self._stop:
            with self.lock:
                for _ in range(RELEASE_BATCH_SIZE):
                    if not self.pending_release:
                        break
                    ov = self.pending_release.popleft()
                    task_id = int(ov["task_id"])
                    self.open_tasks[task_id] = ov
                    self.task_generated_at[task_id] = now()
            time.sleep(RELEASE_INTERVAL_S)

    def _prune_expired_open_tasks(self):
        t = now()
        expired = []
        for task_id, ov in list(self.open_tasks.items()):
            gen_t = self.task_generated_at.get(task_id, t)
            if t - gen_t > TASK_TTL_BEFORE_ASK_S:
                expired.append(task_id)
        for task_id in expired:
            self.open_tasks.pop(task_id, None)
            for token in list(self.queried_by_user.keys()):
                self.queried_by_user[token].discard(task_id)

    def register(self, name: str, token: str):
        with self.lock:
            self.user_names[token] = name
            return {"status": "ok"}

    def query(self, token: str) -> Dict[str, Any]:
        rate_limiter.check(f"{token}:query", QUERY_RATE_LIMIT_PER_S)
        with self.lock:
            self._prune_expired_open_tasks()
            queried = self.queried_by_user[token]
            inflight = self.inflight_by_user[token]
            open_ids = list(self.open_tasks.keys())
            if not open_ids:
                raise HTTPException(404, "No tasks")
            start = self.query_cursor_by_user[token] % max(1, len(open_ids))
            selected_task_id = None
            for i in range(len(open_ids)):
                task_id = open_ids[(start + i) % len(open_ids)]
                if task_id in queried or task_id in inflight:
                    continue
                selected_task_id = task_id
                self.query_cursor_by_user[token] = start + i + 1
                break
            if selected_task_id is None:
                raise HTTPException(404, "No suitable task")
            queried.add(selected_task_id)
            return deepcopy(self.open_tasks[selected_task_id])

    def ask(self, token: str, task_id: int, sla: str) -> Dict[str, Any]:
        rate_limiter.check(f"{token}:ask", ASK_RATE_LIMIT_PER_S)
        with self.lock:
            self._prune_expired_open_tasks()
            if task_id not in self.queried_by_user[token]:
                raise HTTPException(400, "Task not queried by user")
            if len(self.inflight_by_user[token]) >= MAX_INFLIGHT_PER_USER:
                raise HTTPException(400, "too_many_inflight")
            if task_id not in self.open_tasks:
                return {"status": "closed"}
            overview = self.open_tasks[task_id]
            if sla != overview["target_sla"]:
                return {"status": "rejected", "reason": "SLA must match target"}
            full_task = deepcopy(self.task_pool[str(task_id)])
            self.task_owner[task_id] = token
            self.task_asked_at[task_id] = now()
            self.tasks_accepted_by_user[token] += 1
            self.inflight_by_user[token].add(task_id)
            self.open_tasks.pop(task_id, None)
            return {"status": "accepted", "task": full_task}

    def score_submit(self, token: str, msg: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            overview = msg["overview"]
            task_id = int(overview["task_id"])
            if task_id in self.task_first_submit_kept:
                return {"status": "ok", "duplicate": True}
            owner = self.task_owner.get(task_id)
            if owner != token:
                raise HTTPException(400, "Task not owned by user")
            ask_t = self.task_asked_at.get(task_id)
            if ask_t is None:
                raise HTTPException(400, "Task not asked")
            submit_t = now()
            self.task_submit_at[task_id] = submit_t
            self.task_first_submit_kept.add(task_id)
            self.inflight_by_user[token].discard(task_id)
            target_sla = overview["target_sla"]
            sla_limit_s = SLA_TTFT[target_sla]
            abs_timeout_s = float(overview["eval_timeout_s"])
            latency_s = submit_t - ask_t
            within_sla = latency_s <= sla_limit_s
            within_abs = latency_s <= abs_timeout_s
            reference = self.task_pool[str(task_id)].get("_local_eval", {})
            req_type = overview["eval_request_type"]
            correctness = self._score_correctness(req_type, msg["messages"], reference)
            reward = float(overview["target_reward"])
            if within_sla:
                score_delta = reward * correctness
                status = "sla_ok"
            elif within_abs:
                score_delta = 0.0
                status = "sla_timeout_but_submitted"
            else:
                score_delta = -2.0 * reward
                status = "absolute_timeout"
            self.score_by_user[token] += score_delta
            self.tasks_completed_by_user[token] += 1
            self.correctness_sum_by_user[token] += correctness
            self.latency_sum_ms_by_user[token] += latency_s * 1000.0
            return {
                "status": "ok",
                "task_id": task_id,
                "latency_ms": round(latency_s * 1000.0, 3),
                "correctness": correctness,
                "score_delta": score_delta,
                "judge_status": status,
            }

    def _score_correctness(self, req_type: str, messages: List[Dict[str, Any]], reference: Dict[str, Any]) -> float:
        if req_type == "loglikelihood":
            vals = []
            for m in messages:
                try:
                    vals.append(float(m.get("accuracy", float("-inf"))))
                except Exception:
                    vals.append(float("-inf"))
            if not vals:
                return 0.0
            pred_idx = max(range(len(vals)), key=lambda i: vals[i])
            gt_idx = reference.get("answer_index", None)
            return 1.0 if gt_idx is not None and pred_idx == gt_idx else 0.0
        elif req_type == "loglikelihood_rolling":
            try:
                _ = [float(m.get("accuracy")) for m in messages]
                return 1.0
            except Exception:
                return 0.0
        elif req_type == "generate_until":
            ref_answer = normalize_text(reference.get("reference_answer", ""))
            if not messages:
                return 0.0
            subscores = []
            for m in messages:
                resp = normalize_text(m.get("response", ""))
                if not resp:
                    subscores.append(0.0)
                    continue
                ref_num = extract_last_number(ref_answer)
                pred_num = extract_last_number(resp)
                if ref_num is not None and pred_num is not None:
                    subscores.append(1.0 if ref_num == pred_num else 0.0)
                else:
                    subscores.append(1.0 if resp == ref_answer else 0.0)
            return sum(subscores) / len(subscores)
        return 0.0

    def leaderboard(self) -> Dict[str, Any]:
        with self.lock:
            rows = []
            for token, name in self.user_names.items():
                completed = self.tasks_completed_by_user[token]
                accepted = self.tasks_accepted_by_user[token]
                avg_corr = self.correctness_sum_by_user[token] / completed if completed > 0 else 0.0
                avg_lat = self.latency_sum_ms_by_user[token] / completed if completed > 0 else 0.0
                rows.append({
                    "name": name,
                    "token": token,
                    "score": self.score_by_user[token],
                    "tasks_completed": completed,
                    "tasks_accepted": accepted,
                    "avg_correctness": avg_corr,
                    "avg_latency_ms": avg_lat,
                })
            rows.sort(key=lambda x: x["score"], reverse=True)
            for i, row in enumerate(rows, start=1):
                row["rank"] = i
                row.pop("token", None)
            return {
                "timestamp": int(now()),
                "round_elapsed_s": now() - START_TIME,
                "leaderboard": rows,
            }


if not STREAM_PATH.exists():
    raise RuntimeError(f"Missing stream file: {STREAM_PATH}")
if not POOL_PATH.exists():
    raise RuntimeError(f"Missing pool file: {POOL_PATH}")

STREAM_ROWS_RAW = load_jsonl(STREAM_PATH)
TASK_POOL_RAW = load_json(POOL_PATH)
STREAM_ROWS, TASK_POOL, FILTER_STATS = build_filtered_dataset(STREAM_ROWS_RAW, TASK_POOL_RAW)

if not STREAM_ROWS:
    raise RuntimeError(
        "Filtered dataset is empty. Relax ALLOWED_TYPES / ALLOWED_SLAS / MAX_GEN_TOKS_FILTER / MIN_REWARD_FILTER."
    )

START_TIME = now()
engine = RealisticMockPlatform(STREAM_ROWS, TASK_POOL, seed=SEED)
app = FastAPI(title="Realistic Ubiquant Mock Platform v2")


@app.on_event("shutdown")
def on_shutdown():
    engine.shutdown()


@app.get("/")
def root():
    return {
        "status": "ok",
        "mode": COMPETITION_MODE,
        "stream_path": str(STREAM_PATH),
        "pool_path": str(POOL_PATH),
        "release_batch_size": RELEASE_BATCH_SIZE,
        "release_interval_s": RELEASE_INTERVAL_S,
        "task_ttl_before_ask_s": TASK_TTL_BEFORE_ASK_S,
        "query_rate_limit_per_s": QUERY_RATE_LIMIT_PER_S,
        "ask_rate_limit_per_s": ASK_RATE_LIMIT_PER_S,
        "max_inflight_per_user": MAX_INFLIGHT_PER_USER,
        "filter_stats": FILTER_STATS,
    }


@app.post("/register")
def register(user: User):
    return engine.register(user.name, user.token)


@app.post("/query")
def query(param: ParamQuery):
    return engine.query(param.token)


@app.post("/ask")
def ask(param: ParamAsk):
    return engine.ask(param.token, param.task_id, param.sla)


@app.post("/submit")
def submit(payload: SubmitPayload):
    return engine.score_submit(payload.user.token, payload.msg)


@app.get("/leaderboard")
def leaderboard():
    return engine.leaderboard()
