#!/usr/bin/env python3
"""
Submission-ready offline evaluation client.

This process is the task scheduler / bidder:
- registers to the platform
- polls /query
- selectively asks for tasks
- calls the local inference service for all supported request types
- submits results back to the platform
"""

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests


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
PLATFORM_URL = os.environ.get("PLATFORM_URL", str(CONFIG.get("platform_url", "http://127.0.0.1:8003"))).rstrip("/")
CONTESTANT_PORT = int(os.environ.get("CONTESTANT_PORT") or CONFIG.get("contestant_port", 9000))
INFERENCE_URL = os.environ.get("INFERENCE_URL", f"http://127.0.0.1:{CONTESTANT_PORT}").rstrip("/")

TEAM_NAME = os.environ.get("TEAM_NAME", "team_baseline")
TEAM_TOKEN = os.environ.get("TEAM_TOKEN", "baseline_token")

HTTP_TIMEOUT = float(os.environ.get("HTTP_TIMEOUT", "30"))
INFERENCE_TIMEOUT = float(os.environ.get("INFERENCE_TIMEOUT", "600"))
SUBMIT_TIMEOUT = float(os.environ.get("SUBMIT_TIMEOUT", "120"))
SLEEP_WHEN_EMPTY = float(os.environ.get("SLEEP_WHEN_EMPTY", "0.5"))
PRINT_EVERY_N_TASKS = int(os.environ.get("PRINT_EVERY_N_TASKS", "5"))
MAX_CONSECUTIVE_ERRORS = int(os.environ.get("MAX_CONSECUTIVE_ERRORS", "20"))
MIN_REWARD_FILTER = float(os.environ.get("MIN_REWARD_FILTER", "0"))


def _parse_set_env(name: str, default: str = "") -> set[str]:
    raw = os.environ.get(name, default).strip()
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


ALLOWED_TYPES = _parse_set_env("ALLOWED_TYPES", "")
ALLOWED_SLAS = _parse_set_env("ALLOWED_SLAS", "")
CONTEST_DURATION_S = float(os.environ.get("CONTEST_DURATION_S") or CONFIG.get("duration_s", 0))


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


platform_session = requests.Session()
inference_session = requests.Session()


def safe_platform_post(path: str, payload: dict[str, Any], timeout: float = HTTP_TIMEOUT):
    url = f"{PLATFORM_URL}{path}"
    try:
        return platform_session.post(url, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        print(f"[platform][POST {path}] error: {exc}", flush=True)
        return None


def safe_platform_get(path: str, timeout: float = HTTP_TIMEOUT):
    url = f"{PLATFORM_URL}{path}"
    try:
        return platform_session.get(url, timeout=timeout)
    except requests.RequestException as exc:
        print(f"[platform][GET {path}] error: {exc}", flush=True)
        return None


def safe_inference_post(path: str, payload: dict[str, Any], timeout: float = INFERENCE_TIMEOUT):
    url = f"{INFERENCE_URL}{path}"
    try:
        return inference_session.post(url, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        print(f"[inference][POST {path}] error: {exc}", flush=True)
        return None


def register(name: str, token: str) -> bool:
    resp = safe_platform_post("/register", {"name": name, "token": token})
    if resp is None:
        return False

    try:
        resp.raise_for_status()
        print(f"[register] {resp.json()}", flush=True)
        return True
    except Exception as exc:
        print(f"[register] failed: {exc} | body={resp.text}", flush=True)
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
        print("[query] rate limited, slowing down", flush=True)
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
            f"timeout={overview.get('eval_timeout_s', 'N/A')}",
            flush=True,
        )
        return overview
    except Exception as exc:
        stats.errors += 1
        print(f"[query] failed: {exc} | body={resp.text}", flush=True)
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
        print(f"[ask] task={task_id} status={status}", flush=True)

        if status == "accepted":
            stats.accepted += 1
        elif status == "rejected":
            stats.ask_rejected += 1
        elif status == "closed":
            stats.ask_closed += 1

        return result
    except Exception as exc:
        stats.errors += 1
        print(f"[ask] failed: {exc} | body={resp.text}", flush=True)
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
        print(f"[submit] {resp.json()}", flush=True)
        stats.submitted += 1
        return True
    except Exception as exc:
        stats.errors += 1
        print(f"[submit] failed: {exc} | body={resp.text}", flush=True)
        return False


def print_leaderboard():
    resp = safe_platform_get("/leaderboard")
    if resp is None:
        return

    try:
        resp.raise_for_status()
        lb = resp.json()
        print("=" * 80, flush=True)
        print("Leaderboard:", flush=True)
        for entry in lb.get("leaderboard", []):
            print(
                f"  rank={entry['rank']:>2} "
                f"name={entry['name']:<20} "
                f"score={entry['score']:<8} "
                f"completed={entry['tasks_completed']:<4} "
                f"accepted={entry['tasks_accepted']:<4}",
                flush=True,
            )
        print("=" * 80, flush=True)
    except Exception as exc:
        print(f"[leaderboard] failed: {exc} | body={resp.text}", flush=True)


class LocalAPIEngine:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def healthcheck(self) -> bool:
        try:
            resp = inference_session.get(f"{self.base_url}/healthz", timeout=20)
            resp.raise_for_status()
            print(f"[engine] health={resp.json()}", flush=True)
            return True
        except Exception as exc:
            print(f"[engine] healthcheck failed: {exc}", flush=True)
            return False

    def generate_until(self, prompt: str, gen_kwargs: dict[str, Any]) -> str:
        payload = {
            "prompt": prompt,
            "max_tokens": int(gen_kwargs.get("max_gen_toks", 256) or 256),
            "temperature": float(gen_kwargs.get("temperature", 0.0) or 0.0),
            "top_p": float(gen_kwargs.get("top_p", 1.0) or 1.0),
            "top_k": int(gen_kwargs.get("top_k", 0) or 0),
            "repetition_penalty": float(gen_kwargs.get("repetition_penalty", 1.0) or 1.0),
            "frequency_penalty": float(gen_kwargs.get("frequency_penalty", 0.0) or 0.0),
            "presence_penalty": float(gen_kwargs.get("presence_penalty", 0.0) or 0.0),
            "stop": gen_kwargs.get("until", []) or [],
        }

        resp = safe_inference_post("/v1/completions", payload, timeout=INFERENCE_TIMEOUT)
        if resp is None:
            return ""

        try:
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["text"])
        except Exception as exc:
            print(f"[engine] completion parse failed: {exc} | body={resp.text}", flush=True)
            return ""

    def score_continuation(self, prompt: str, continuation: str) -> float:
        payload = {
            "prompt": prompt,
            "continuation": continuation,
        }
        resp = safe_inference_post("/v1/loglikelihood", payload, timeout=INFERENCE_TIMEOUT)
        if resp is None:
            return float("-inf")

        try:
            resp.raise_for_status()
            return float(resp.json()["logprob"])
        except Exception as exc:
            print(f"[engine] loglikelihood parse failed: {exc} | body={resp.text}", flush=True)
            return float("-inf")

    def score_rolling(self, text: str) -> float:
        payload = {
            "prompt": text,
        }
        resp = safe_inference_post("/v1/loglikelihood_rolling", payload, timeout=INFERENCE_TIMEOUT)
        if resp is None:
            return float("-inf")

        try:
            resp.raise_for_status()
            return float(resp.json()["logprob"])
        except Exception as exc:
            print(f"[engine] rolling parse failed: {exc} | body={resp.text}", flush=True)
            return float("-inf")


def should_accept_overview(overview: dict[str, Any]) -> tuple[bool, str]:
    task_type = str(overview.get("eval_request_type") or "")
    reward = float(overview.get("target_reward") or 0.0)
    sla = str(overview.get("target_sla") or "")

    if ALLOWED_TYPES and task_type not in ALLOWED_TYPES:
        return False, f"skip disallowed type={task_type}"
    if ALLOWED_SLAS and sla not in ALLOWED_SLAS:
        return False, f"skip disallowed sla={sla}"
    if reward < MIN_REWARD_FILTER:
        return False, f"skip low reward={reward}"

    if task_type not in {"generate_until", "loglikelihood", "loglikelihood_rolling"}:
        return False, f"skip unsupported type={task_type}"

    return True, f"accept type={task_type} sla={sla} reward={reward}"


def should_process_task(task: dict[str, Any]) -> tuple[bool, str]:
    messages = task.get("messages", [])
    if not messages:
        return False, "empty task"

    types = {str(msg.get("eval_request_type") or "") for msg in messages}
    if len(types) != 1:
        return False, f"mixed request types={sorted(types)}"

    task_type = next(iter(types))
    if task_type not in {"generate_until", "loglikelihood", "loglikelihood_rolling"}:
        return False, f"unsupported type={task_type}"

    return True, f"process type={task_type} messages={len(messages)}"


def fill_responses(task: dict[str, Any], engine: LocalAPIEngine) -> dict[str, Any]:
    for msg in task.get("messages", []):
        req_type = msg.get("eval_request_type", "")

        if req_type == "generate_until":
            gen_kwargs = msg.get("eval_gen_kwargs", {}) or {}
            prompt = msg.get("prompt", "")
            print(
                f"    [fill] generate_until prompt_len={len(prompt)} "
                f"max_gen_toks={gen_kwargs.get('max_gen_toks')}",
                flush=True,
            )
            msg["response"] = engine.generate_until(prompt, gen_kwargs)
            msg["accuracy"] = None

        elif req_type == "loglikelihood":
            prompt = msg.get("prompt", "")
            continuation = msg.get("eval_continuation", "")
            print(
                f"    [fill] loglikelihood prompt_len={len(prompt)} "
                f"continuation_len={len(continuation)}",
                flush=True,
            )
            msg["response"] = None
            msg["accuracy"] = engine.score_continuation(prompt, continuation)

        elif req_type == "loglikelihood_rolling":
            prompt = msg.get("prompt", "")
            print(f"    [fill] rolling prompt_len={len(prompt)}", flush=True)
            msg["response"] = None
            msg["accuracy"] = engine.score_rolling(prompt)

        else:
            msg["response"] = None
            msg["accuracy"] = None

    return task


def _contest_time_over(start_time: float) -> bool:
    if CONTEST_DURATION_S <= 0:
        return False
    return (time.time() - start_time) >= CONTEST_DURATION_S


def main():
    print("=" * 80, flush=True)
    print("Submission-ready offline evaluation client", flush=True)
    print("=" * 80, flush=True)
    print(f"[config] PLATFORM_URL={PLATFORM_URL}", flush=True)
    print(f"[config] INFERENCE_URL={INFERENCE_URL}", flush=True)
    print(f"[config] TEAM_NAME={TEAM_NAME}", flush=True)
    print(f"[config] CONTEST_DURATION_S={CONTEST_DURATION_S}", flush=True)

    engine = LocalAPIEngine(INFERENCE_URL)
    if not engine.healthcheck():
        print("[fatal] inference service is not ready, exiting.", flush=True)
        return

    if not register(TEAM_NAME, TEAM_TOKEN):
        print("[fatal] register failed, exiting.", flush=True)
        return

    stats = Stats()
    contest_start = time.time()
    consecutive_errors = 0

    while True:
        if _contest_time_over(contest_start):
            print("[info] contest duration reached, exiting.", flush=True)
            break

        overview = query_task(TEAM_TOKEN, stats)
        if overview is None:
            time.sleep(SLEEP_WHEN_EMPTY)
            continue

        task_id = int(overview["task_id"])
        target_sla = str(overview["target_sla"])

        accept, reason = should_accept_overview(overview)
        if not accept:
            print(f"[policy-overview] skip task={task_id} | {reason}", flush=True)
            time.sleep(0.05)
            continue

        print(f"[policy-overview] accept task={task_id} | {reason}", flush=True)

        result = ask_task(TEAM_TOKEN, task_id, target_sla, stats)
        if result is None:
            consecutive_errors += 1
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print("[fatal] too many consecutive errors, exiting.", flush=True)
                break
            time.sleep(0.2)
            continue

        if result.get("status") != "accepted":
            consecutive_errors = 0
            time.sleep(0.05)
            continue

        task = result["task"]
        process, process_reason = should_process_task(task)
        print(f"[policy-task] {process_reason}", flush=True)

        if not process:
            print("[policy-task] unsupported task after ask, skipping submit.", flush=True)
            time.sleep(0.1)
            continue

        try:
            t0 = time.time()
            task = fill_responses(task, engine)
            print(f"[inference] task done in {time.time() - t0:.2f}s", flush=True)
        except Exception as exc:
            stats.errors += 1
            consecutive_errors += 1
            print(f"[inference] failed: {exc}", flush=True)
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print("[fatal] too many consecutive errors during inference, exiting.", flush=True)
                break
            continue

        ok = submit_task(TEAM_NAME, TEAM_TOKEN, task, stats)
        consecutive_errors = 0 if ok else consecutive_errors + 1

        if stats.submitted > 0 and stats.submitted % PRINT_EVERY_N_TASKS == 0:
            print(stats.summary(), flush=True)
            print_leaderboard()

        time.sleep(0.02)


if __name__ == "__main__":
    main()
