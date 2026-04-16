#!/usr/bin/env python3
"""
Generate-only local mock competition client.

Current architecture:
- Platform (mock): http://127.0.0.1:8003
- Inference service (your local Flask): http://127.0.0.1:8000

This client:
- Registers to the mock platform
- Queries / asks / submits
- Only processes generate_until tasks
- Calls local HTTP inference API instead of loading model itself
"""

import os
import time
from dataclasses import dataclass, field
from typing import Any

import requests

# =========================
# Environment / constants
# =========================

PLATFORM_URL = os.environ.get("PLATFORM_URL", "http://127.0.0.1:8003").rstrip("/")
INFERENCE_URL = os.environ.get("INFERENCE_URL", "http://127.0.0.1:8000").rstrip("/")

TEAM_NAME = os.environ.get("TEAM_NAME", "team_baseline")
TEAM_TOKEN = os.environ.get("TEAM_TOKEN", "baseline_token")

HTTP_TIMEOUT = 30
INFERENCE_TIMEOUT = 180
SUBMIT_TIMEOUT = 120
SLEEP_WHEN_EMPTY = 0.5
PRINT_EVERY_N_TASKS = 5
MAX_CONSECUTIVE_ERRORS = int(os.environ.get("MAX_CONSECUTIVE_ERRORS", "20"))

# =========================
# Stats
# =========================

@dataclass
class Stats:
    queried: int = 0
    asked: int = 0
    accepted: int = 0
    submitted: int = 0
    query_404: int = 0
    ask_rejected: int = 0
    ask_closed: int = 0
    errors: int = 0
    start_time: float = field(default_factory=time.time)

    def summary(self) -> str:
        elapsed = time.time() - self.start_time
        rate = self.submitted / elapsed if elapsed > 0 else 0.0
        return (
            f"elapsed={elapsed:.1f}s | queried={self.queried} | asked={self.asked} "
            f"| accepted={self.accepted} | submitted={self.submitted} "
            f"| q404={self.query_404} | rejected={self.ask_rejected} "
            f"| closed={self.ask_closed} | errors={self.errors} "
            f"| submit_rate={rate:.3f}/s"
        )

# =========================
# HTTP helpers
# =========================

platform_session = requests.Session()
inference_session = requests.Session()


def safe_platform_post(path: str, payload: dict[str, Any], timeout: float = HTTP_TIMEOUT):
    url = f"{PLATFORM_URL}{path}"
    try:
        return platform_session.post(url, json=payload, timeout=timeout)
    except requests.RequestException as e:
        print(f"[platform][POST {path}] error: {e}")
        return None


def safe_platform_get(path: str, timeout: float = HTTP_TIMEOUT):
    url = f"{PLATFORM_URL}{path}"
    try:
        return platform_session.get(url, timeout=timeout)
    except requests.RequestException as e:
        print(f"[platform][GET {path}] error: {e}")
        return None


def safe_inference_post(path: str, payload: dict[str, Any], timeout: float = INFERENCE_TIMEOUT):
    url = f"{INFERENCE_URL}{path}"
    try:
        return inference_session.post(url, json=payload, timeout=timeout)
    except requests.RequestException as e:
        print(f"[inference][POST {path}] error: {e}")
        return None


# =========================
# Platform API
# =========================

def register(name: str, token: str) -> bool:
    resp = safe_platform_post("/register", {"name": name, "token": token})
    if resp is None:
        return False
    try:
        resp.raise_for_status()
        print(f"[register] {resp.json()}")
        return True
    except Exception as e:
        print(f"[register] failed: {e} | body={resp.text}")
        return False


def query_task(token: str, stats: Stats):
    stats.queried += 1
    resp = safe_platform_post("/query", {"token": token})
    if resp is None:
        stats.errors += 1
        return None

    if resp.status_code == 404:
        stats.query_404 += 1
        return None

    if resp.status_code == 429:
        print("[query] rate limited, slowing down")
        time.sleep(0.2)
        return None

    try:
        resp.raise_for_status()
        overview = resp.json()
        print(
            f"[query] task={overview.get('task_id')} "
            f"type={overview.get('eval_request_type', 'N/A')} "
            f"sla={overview.get('target_sla', 'N/A')} "
            f"reward={overview.get('target_reward', 'N/A')} "
            f"timeout={overview.get('eval_timeout_s', 'N/A')}"
        )
        return overview
    except Exception as e:
        stats.errors += 1
        print(f"[query] failed: {e} | body={resp.text}")
        return None


def ask_task(token: str, task_id: int, sla: str, stats: Stats):
    stats.asked += 1
    resp = safe_platform_post("/ask", {"token": token, "task_id": task_id, "sla": sla})
    if resp is None:
        stats.errors += 1
        return None

    try:
        resp.raise_for_status()
        result = resp.json()
        status = result.get("status")
        print(f"[ask] task={task_id} status={status}")

        if status == "accepted":
            stats.accepted += 1
        elif status == "rejected":
            stats.ask_rejected += 1
        elif status == "closed":
            stats.ask_closed += 1

        return result
    except Exception as e:
        stats.errors += 1
        print(f"[ask] failed: {e} | body={resp.text}")
        return None


def submit_task(name: str, token: str, task_data: dict[str, Any], stats: Stats) -> bool:
    payload = {
        "user": {"name": name, "token": token},
        "msg": task_data,
    }
    resp = safe_platform_post("/submit", payload, timeout=SUBMIT_TIMEOUT)
    if resp is None:
        stats.errors += 1
        return False

    try:
        resp.raise_for_status()
        print(f"[submit] {resp.json()}")
        stats.submitted += 1
        return True
    except Exception as e:
        stats.errors += 1
        print(f"[submit] failed: {e} | body={resp.text}")
        return False


def print_leaderboard():
    resp = safe_platform_get("/leaderboard")
    if resp is None:
        return
    try:
        resp.raise_for_status()
        lb = resp.json()
        print("=" * 80)
        print("Leaderboard:")
        for entry in lb.get("leaderboard", []):
            print(
                f"  rank={entry['rank']:>2} "
                f"name={entry['name']:<20} "
                f"score={entry['score']:<8} "
                f"completed={entry['tasks_completed']:<4} "
                f"accepted={entry['tasks_accepted']:<4}"
            )
        print("=" * 80)
    except Exception as e:
        print(f"[leaderboard] failed: {e} | body={resp.text}")


# =========================
# Inference-side engine
# =========================

class LocalAPIEngine:
    """
    Calls your local Flask inference service:
    - GET  /v1/models
    - POST /v1/completions
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def healthcheck(self) -> bool:
        try:
            resp = inference_session.get(f"{self.base_url}/v1/models", timeout=20)
            resp.raise_for_status()
            print(f"[engine] models={resp.json()}")
            return True
        except Exception as e:
            print(f"[engine] healthcheck failed: {e}")
            return False

    def generate_until(self, prompt: str, gen_kwargs: dict[str, Any]) -> str:
        max_tokens = int(gen_kwargs.get("max_gen_toks", 64) or 64)
        temperature = float(gen_kwargs.get("temperature", 0.0) or 0.0)

        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        resp = safe_inference_post("/v1/completions", payload, timeout=INFERENCE_TIMEOUT)
        if resp is None:
            return ""

        try:
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["text"]
            return text
        except Exception as e:
            print(f"[engine] completion parse failed: {e} | body={resp.text}")
            return ""

    def score_continuation(self, prompt: str, continuation: str) -> float:
        # Not implemented in current local Flask service.
        return 0.0

    def score_rolling(self, text: str) -> float:
        # Not implemented in current local Flask service.
        return 0.0


# =========================
# Task policy
# =========================

def should_accept_overview(overview: dict[str, Any]) -> tuple[bool, str]:
    """
    Overview-stage filter.
    For now: only accept generate_until tasks because your inference service
    currently supports /v1/completions only.
    """
    task_type = str(overview.get("eval_request_type") or "")
    reward_raw = overview.get("target_reward")
    sla = str(overview.get("target_sla") or "")
    reward = float(reward_raw) if reward_raw is not None else 0.0

    if task_type != "generate_until":
        return False, f"skip non-generate task type={task_type}"

    return True, f"accept generate task (sla={sla}, reward={reward})"


def should_process_task(task: dict[str, Any]) -> tuple[bool, str]:
    messages = task.get("messages", [])
    if not messages:
        return False, "empty task"

    task_type = str(messages[0].get("eval_request_type") or "")

    if task_type == "generate_until":
        return True, "process generate task"

    return False, f"skip unsupported type={task_type}"


# =========================
# Fill responses
# =========================

def fill_responses(task: dict[str, Any], engine: LocalAPIEngine) -> dict[str, Any]:
    for msg in task.get("messages", []):
        req_type = msg.get("eval_request_type", "")

        if req_type == "generate_until":
            gen_kwargs = msg.get("eval_gen_kwargs", {}) or {}
            prompt = msg.get("prompt", "")
            print(
                f"    [fill] generate_until "
                f"prompt_len={len(prompt)} "
                f"max_gen_toks={gen_kwargs.get('max_gen_toks')}"
            )
            msg["response"] = engine.generate_until(prompt, gen_kwargs)
            msg["accuracy"] = None

        elif req_type == "loglikelihood":
            # Placeholder, not used in current mock flow.
            prompt = msg.get("prompt", "")
            continuation = msg.get("eval_continuation", "")
            print(f"    [fill] loglikelihood continuation={continuation!r}")
            msg["response"] = None
            msg["accuracy"] = engine.score_continuation(prompt, continuation)

        elif req_type == "loglikelihood_rolling":
            prompt = msg.get("prompt", "")
            print(f"    [fill] rolling prompt_len={len(prompt)}")
            msg["response"] = None
            msg["accuracy"] = engine.score_rolling(prompt)

        else:
            msg["response"] = ""
            msg["accuracy"] = None

    return task


# =========================
# Main loop
# =========================

def main():
    print("=" * 80)
    print("Generate-only local mock client")
    print("=" * 80)
    print(f"[config] PLATFORM_URL={PLATFORM_URL}")
    print(f"[config] INFERENCE_URL={INFERENCE_URL}")
    print(f"[config] TEAM_NAME={TEAM_NAME}")

    engine = LocalAPIEngine(INFERENCE_URL)
    if not engine.healthcheck():
        print("[fatal] inference service is not ready, exiting.")
        return

    if not register(TEAM_NAME, TEAM_TOKEN):
        print("[fatal] register failed, exiting.")
        return

    stats = Stats()
    consecutive_errors = 0

    while True:
        overview = query_task(TEAM_TOKEN, stats)
        if overview is None:
            time.sleep(SLEEP_WHEN_EMPTY)
            continue

        task_id = overview["task_id"]
        target_sla = overview["target_sla"]

        accept, reason = should_accept_overview(overview)
        if not accept:
            print(f"[policy-overview] skip task={task_id} | {reason}")
            time.sleep(0.05)
            continue

        print(f"[policy-overview] accept task={task_id} | {reason}")

        result = ask_task(TEAM_TOKEN, task_id, target_sla, stats)
        if result is None:
            consecutive_errors += 1
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print("[fatal] too many consecutive errors, exiting.")
                break
            time.sleep(0.2)
            continue

        if result.get("status") != "accepted":
            consecutive_errors = 0
            time.sleep(0.05)
            continue

        task = result["task"]
        process, process_reason = should_process_task(task)
        print(f"[policy-task] {process_reason}")

        if not process:
            print("[policy-task] unsupported task after ask, skipping submit for now.")
            time.sleep(0.1)
            continue

        try:
            t0 = time.time()
            task = fill_responses(task, engine)
            print(f"[inference] task done in {time.time() - t0:.2f}s")
        except Exception as e:
            stats.errors += 1
            consecutive_errors += 1
            print(f"[inference] failed: {e}")
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print("[fatal] too many consecutive errors during inference, exiting.")
                break
            continue

        ok = submit_task(TEAM_NAME, TEAM_TOKEN, task, stats)
        if ok:
            consecutive_errors = 0
        else:
            consecutive_errors += 1

        if stats.submitted > 0 and stats.submitted % PRINT_EVERY_N_TASKS == 0:
            print(stats.summary())
            print_leaderboard()

        time.sleep(0.02)


if __name__ == "__main__":
    main()