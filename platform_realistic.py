#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Realistic local mock platform for Ubiquant final-style bid simulation.

Design goals:
- Protocol shape aligned with official dev doc:
  /register -> /query -> /ask -> /submit
- Supports all three request types:
  generate_until / loglikelihood / loglikelihood_rolling
- Supports preliminary mode:
  ask succeeds only if sla == target_sla
- Supports final bid mode:
  ask.sla is treated as your bid;
  competitors bid equal-or-faster SLA;
  lowest SLA wins.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
from collections import defaultdict, deque
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Set

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from evaluator import evaluate_task


# =========================================================
# Paths / env
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
SIM_DIR = BASE_DIR / "sim_benchmark"

STREAM_PATH = Path(os.environ.get("STREAM_PATH", SIM_DIR / "shuffled_stream.jsonl"))
POOL_PATH_ENV = os.environ.get("POOL_PATH", "")

MOCK_PORT = int(os.environ.get("MOCK_PORT", "8003"))
MOCK_SEED = int(os.environ.get("MOCK_SEED", "42"))
random.seed(MOCK_SEED)

ALLOWED_TYPES_ENV = os.environ.get(
    "ALLOWED_TYPES",
    "generate_until,loglikelihood,loglikelihood_rolling",
)
ALLOWED_TYPES: Set[str] = {x.strip() for x in ALLOWED_TYPES_ENV.split(",") if x.strip()}

TASK_TTL_BEFORE_ASK_S = int(os.environ.get("TASK_TTL_BEFORE_ASK_S", "300"))
QUERY_RATE_LIMIT_PER_S = int(os.environ.get("QUERY_RATE_LIMIT_PER_S", "32"))
ASK_RATE_LIMIT_PER_S = int(os.environ.get("ASK_RATE_LIMIT_PER_S", "32"))
MAX_INFLIGHT_PER_USER = int(os.environ.get("MAX_INFLIGHT_PER_USER", "64"))

RELEASE_BATCH_SIZE = int(os.environ.get("RELEASE_BATCH_SIZE", "8"))
RELEASE_INTERVAL_S = float(os.environ.get("RELEASE_INTERVAL_S", "1.0"))

CONTEST_DURATION_S = float(os.environ.get("CONTEST_DURATION_S", "0"))


# =========================================================
# Official-like SLA map
# =========================================================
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


# =========================================================
# Final bid simulation config
# =========================================================
MOCK_BID_MODE = os.environ.get("MOCK_BID_MODE", "0") == "1"

# Faster / more aggressive SLA has smaller index.
SLA_ORDER = [
    "Supreme",
    "Glorious",
    "Stellar",
    "Diamond",
    "Platinum",
    "Gold",
    "Silver",
    "Bronze",
]
SLA_RANK = {x: i for i, x in enumerate(SLA_ORDER)}

BID_NUM_COMPETITORS = int(os.environ.get("BID_NUM_COMPETITORS", "5"))
BID_MAX_DOWN_SHIFT = int(os.environ.get("BID_MAX_DOWN_SHIFT", "4"))
BID_TIE_RANDOM = os.environ.get("BID_TIE_RANDOM", "1") == "1"
BID_AGGRESSIVENESS_MULT = float(os.environ.get("BID_AGGRESSIVENESS_MULT", "2.0"))

# shift=0 means same as target_sla.
# shift=1 means one level faster.
BID_SHIFT_WEIGHTS_ENV = os.environ.get(
    "BID_SHIFT_WEIGHTS",
    "0:0.45,1:0.30,2:0.15,3:0.07,4:0.03",
)


# =========================================================
# Pydantic models
# =========================================================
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


# =========================================================
# Helpers
# =========================================================
def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pool(path: Path) -> Dict[str, Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = load_jsonl(path)
        pool: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            overview = row.get("overview", {})
            task_id = overview.get("task_id")
            if task_id is not None:
                pool[str(task_id)] = row
        return pool

    obj = load_json(path)
    if isinstance(obj, dict):
        return obj

    if isinstance(obj, list):
        pool: Dict[str, Dict[str, Any]] = {}
        for row in obj:
            overview = row.get("overview", {})
            task_id = overview.get("task_id")
            if task_id is not None:
                pool[str(task_id)] = row
        return pool

    raise RuntimeError(f"Unsupported pool format: {path}")


def resolve_pool_path() -> Path:
    candidates: List[Path] = []

    if POOL_PATH_ENV:
        candidates.append(Path(POOL_PATH_ENV))

    candidates.extend([
        SIM_DIR / "sim_task_pool_with_ref.jsonl",
        SIM_DIR / "sim_task_pool_with_ref.json",
        SIM_DIR / "sim_task_pool.jsonl",
        SIM_DIR / "sim_task_pool.json",
    ])

    for p in candidates:
        if p.exists():
            return p

    raise RuntimeError(
        "Missing task pool file. Tried: "
        + ", ".join(str(x) for x in candidates)
    )


def now() -> float:
    return time.time()


def parse_shift_weights(s: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        out[int(k.strip())] = float(v.strip())
    if 0 not in out:
        out[0] = 1.0
    return out


BID_SHIFT_WEIGHTS = parse_shift_weights(BID_SHIFT_WEIGHTS_ENV)


def weighted_sample(items: List[int], weights: List[float]) -> int:
    total = sum(weights)
    if total <= 0:
        return items[0]
    x = random.random() * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += w
        if x <= acc:
            return item
    return items[-1]


def sample_opponent_bid_sla(target_sla: str) -> str:
    """
    Opponent can only bid equal-or-faster than target_sla.
    Example: target=Gold -> Gold / Platinum / Diamond / Stellar / Glorious / Supreme.
    Never slower.
    """
    target_idx = SLA_RANK[target_sla]

    # Slower target means competitors are more willing to bid aggressively.
    aggressiveness = target_idx / max(len(SLA_ORDER) - 1, 1)

    max_shift = min(BID_MAX_DOWN_SHIFT, target_idx)
    shifts = list(range(0, max_shift + 1))

    weights = []
    for shift in shifts:
        base_w = BID_SHIFT_WEIGHTS.get(shift, 0.0)
        boost = (1.0 + BID_AGGRESSIVENESS_MULT * aggressiveness) ** shift
        weights.append(base_w * boost)

    chosen_shift = weighted_sample(shifts, weights)
    opponent_idx = max(0, target_idx - chosen_shift)
    return SLA_ORDER[opponent_idx]


def bid_is_not_slower_than_target(bid_sla: str, target_sla: str) -> bool:
    return SLA_RANK[bid_sla] <= SLA_RANK[target_sla]


def simulate_bid_win(my_sla: str, target_sla: str) -> Dict[str, Any]:
    if my_sla not in SLA_RANK:
        return {
            "win": False,
            "reason": "unknown_sla",
            "opponent_bids": [],
            "best_sla": None,
        }

    if target_sla not in SLA_RANK:
        return {
            "win": False,
            "reason": "unknown_target_sla",
            "opponent_bids": [],
            "best_sla": None,
        }

    if not bid_is_not_slower_than_target(my_sla, target_sla):
        return {
            "win": False,
            "reason": "bid_slower_than_target",
            "opponent_bids": [],
            "best_sla": None,
        }

    opponent_bids = [
        sample_opponent_bid_sla(target_sla)
        for _ in range(BID_NUM_COMPETITORS)
    ]

    all_bids = opponent_bids + [my_sla]
    best_rank = min(SLA_RANK[x] for x in all_bids)
    best_sla = SLA_ORDER[best_rank]

    my_rank = SLA_RANK[my_sla]

    if my_rank < best_rank:
        win = True
    elif my_rank > best_rank:
        win = False
    else:
        tied_count = sum(1 for x in all_bids if SLA_RANK[x] == best_rank)
        if BID_TIE_RANDOM:
            win = random.random() < (1.0 / tied_count)
        else:
            win = tied_count == 1

    return {
        "win": win,
        "reason": "win" if win else "lost_bid",
        "opponent_bids": opponent_bids,
        "best_sla": best_sla,
    }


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


# =========================================================
# Core platform
# =========================================================
class RealisticMockPlatform:
    def __init__(self, stream_rows: List[Dict[str, Any]], task_pool: Dict[str, Dict[str, Any]]):
        self.start_time = None
        self.started = False

        self.task_pool: Dict[int, Dict[str, Any]] = {}
        self.all_stream: List[Dict[str, Any]] = []

        for ov in stream_rows:
            task_id = int(ov["task_id"])
            req_type = ov.get("eval_request_type", "")

            if req_type not in ALLOWED_TYPES:
                continue

            full_task = task_pool.get(str(task_id))
            if not full_task:
                continue

            msgs = full_task.get("messages", [])
            if not msgs:
                continue

            if any(m.get("eval_request_type") != req_type for m in msgs):
                continue

            local_eval = full_task.get("_local_eval", {})

            items = local_eval.get("items")
            if isinstance(items, list) and items:
                item0 = items[0]
            else:
                item0 = local_eval

            if req_type == "generate_until":
                if (
                    "reference_answer" not in item0
                    and "model_reference_answer" not in item0
                ):
                    continue

            if req_type == "loglikelihood":
                if (
                    "answer_index" not in item0
                    and "model_reference_argmax_index" not in item0
                ):
                    continue

            self.task_pool[task_id] = full_task
            self.all_stream.append(ov)

        self.pending_release = deque(self.all_stream)
        self.open_tasks: Dict[int, Dict[str, Any]] = {}

        self.user_names: Dict[str, str] = {}
        self.queried_by_user = defaultdict(set)
        self.inflight_by_user = defaultdict(set)

        self.task_generated_at: Dict[int, float] = {}
        self.task_asked_at: Dict[int, float] = {}
        self.task_submit_at: Dict[int, float] = {}
        self.task_owner: Dict[int, str] = {}
        self.task_first_submit_kept: Set[int] = set()

        self.score_by_user = defaultdict(float)
        self.tasks_completed_by_user = defaultdict(int)
        self.tasks_accepted_by_user = defaultdict(int)
        self.correctness_sum_by_user = defaultdict(float)
        self.latency_sum_ms_by_user = defaultdict(float)

        self.bid_lost_by_user = defaultdict(int)
        self.bid_win_by_user = defaultdict(int)
        self.bid_history: Dict[int, Dict[str, Any]] = {}

        self.query_cursor_by_user = defaultdict(int)

        self.lock = threading.Lock()
        self._stop = False
        self._release_thread = threading.Thread(target=self._release_loop, daemon=True)
        self._release_thread.start()

    def shutdown(self):
        self._stop = True

    def _contest_time_over(self) -> bool:
        if not self.started or self.start_time is None:
            return False
        return CONTEST_DURATION_S > 0 and (now() - self.start_time) >= CONTEST_DURATION_S

    def _release_loop(self):
        while not self._stop:
            if not self.started:
                time.sleep(0.2)
                continue

            if self._contest_time_over():
                time.sleep(0.5)
                continue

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
        for task_id in list(self.open_tasks.keys()):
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

            self.queried_by_user[token].add(selected_task_id)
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

            overview = deepcopy(self.open_tasks[task_id])
            original_target_sla = overview["target_sla"]

            if MOCK_BID_MODE:
                bid_result = simulate_bid_win(sla, original_target_sla)
                self.bid_history[task_id] = {
                    "my_sla": sla,
                    "target_sla": original_target_sla,
                    **bid_result,
                }

                if not bid_result["win"]:
                    self.bid_lost_by_user[token] += 1
                    self.open_tasks.pop(task_id, None)
                    return {
                        "status": "rejected",
                        "reason": bid_result["reason"],
                        "target_sla": original_target_sla,
                        "my_sla": sla,
                        "best_sla": bid_result["best_sla"],
                        "opponent_bids": bid_result["opponent_bids"],
                    }

                self.bid_win_by_user[token] += 1

                # After winning, scoring latency uses your bid SLA.
                overview["original_target_sla"] = original_target_sla
                overview["target_sla"] = sla
                overview["bid_sla"] = sla
                overview["bid_mode"] = True
                overview["opponent_bids"] = bid_result["opponent_bids"]
                overview["best_sla"] = bid_result["best_sla"]

            else:
                if sla != original_target_sla:
                    return {"status": "rejected", "reason": "SLA must match target"}

            full_task = deepcopy(self.task_pool[task_id])
            full_task["overview"].update(overview)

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
            sla_limit_s = SLA_TTFT.get(target_sla, 600.0)

            raw_timeout = overview.get("eval_timeout_s", 600)
            abs_timeout_s = 600.0 if raw_timeout is None else float(raw_timeout)

            latency_s = submit_t - ask_t
            within_sla = latency_s <= sla_limit_s
            within_abs = latency_s <= abs_timeout_s

            req_type = overview["eval_request_type"]
            reference = self.task_pool[task_id].get("_local_eval", {})
            correctness = evaluate_task(req_type, msg.get("messages", []), reference)
            reward = float(overview["target_reward"])

            if self._contest_time_over():
                score_delta = 0.0
                status = "contest_ended"
            elif within_sla:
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
                "target_sla": target_sla,
                "original_target_sla": overview.get("original_target_sla"),
                "bid_sla": overview.get("bid_sla"),
            }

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
                    "score": self.score_by_user[token],
                    "tasks_completed": completed,
                    "tasks_accepted": accepted,
                    "avg_correctness": avg_corr,
                    "avg_latency_ms": avg_lat,
                    "bid_wins": self.bid_win_by_user[token],
                    "bid_losses": self.bid_lost_by_user[token],
                })

            rows.sort(key=lambda x: x["score"], reverse=True)
            for i, row in enumerate(rows, start=1):
                row["rank"] = i

            round_elapsed_s = 0.0 if self.start_time is None else round(now() - self.start_time, 3)

            return {
                "timestamp": int(now()),
                "round_elapsed_s": round_elapsed_s,
                "leaderboard": rows,
                "open_tasks": len(self.open_tasks),
                "pending_release": len(self.pending_release),
                "allowed_types": sorted(ALLOWED_TYPES),
                "mock_bid_mode": MOCK_BID_MODE,
            }


# =========================================================
# Load benchmark
# =========================================================
if not STREAM_PATH.exists():
    raise RuntimeError(f"Missing stream file: {STREAM_PATH}")

POOL_PATH = resolve_pool_path()

STREAM_ROWS = load_jsonl(STREAM_PATH)
TASK_POOL_RAW = load_pool(POOL_PATH)

engine = RealisticMockPlatform(STREAM_ROWS, TASK_POOL_RAW)

app = FastAPI(title="Realistic Ubiquant Mock Platform with Optional Bid Mode")


@app.on_event("shutdown")
def on_shutdown():
    engine.shutdown()


@app.get("/")
def root():
    return {
        "status": "ok",
        "title": "Realistic Ubiquant Mock Platform with Optional Bid Mode",
        "stream_path": str(STREAM_PATH),
        "pool_path": str(POOL_PATH),
        "allowed_types": sorted(ALLOWED_TYPES),
        "num_stream_rows_kept": len(engine.all_stream),
        "num_tasks_in_pool_kept": len(engine.task_pool),
        "mock_bid_mode": MOCK_BID_MODE,
        "bid_num_competitors": BID_NUM_COMPETITORS,
        "bid_max_down_shift": BID_MAX_DOWN_SHIFT,
        "bid_shift_weights": BID_SHIFT_WEIGHTS,
        "bid_aggressiveness_mult": BID_AGGRESSIVENESS_MULT,
        "bid_tie_random": BID_TIE_RANDOM,
        "sla_order_fast_to_slow": SLA_ORDER,
    }


@app.post("/start")
def start_round():
    with engine.lock:
        if not engine.started:
            engine.started = True
            engine.start_time = now()
    return {"status": "ok", "started": True}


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