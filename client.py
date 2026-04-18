import argparse
import asyncio
import json
import logging
import math
import os
import signal
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import aiohttp
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ContestClient")

STOP = False
GLOBAL_KEY = ("*", "*", "*")
SLA_DEFAULTS = {
    "Bronze": 10.0,
    "Silver": 8.0,
    "Gold": 6.0,
    "Platinum": 4.0,
    "Diamond": 2.0,
    "Stellar": 1.5,
    "Glorious": 0.8,
    "Supreme": 0.5,
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_text(text: Optional[str]) -> str:
    return " ".join((text or "").strip().split())


def load_sla_seconds() -> Dict[str, float]:
    result = dict(SLA_DEFAULTS)
    path = os.environ.get("CONFIG_PATH")
    if not path or not os.path.exists(path):
        return result

    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        logger.warning("Failed to read CONFIG_PATH=%s: %s", path, exc)
        return result

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            for sla in SLA_DEFAULTS:
                if sla not in node:
                    continue
                value = node[sla]
                if isinstance(value, (int, float)):
                    result[sla] = float(value)
                elif isinstance(value, dict):
                    for key in ("ttft_avg", "ttft", "timeout", "seconds"):
                        if isinstance(value.get(key), (int, float)):
                            result[sla] = float(value[key])
                            break
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(payload)
    return result


@dataclass
class OnlineStats:
    ask_attempts: int = 0
    ask_successes: int = 0
    completed: int = 0
    submit_successes: int = 0
    on_time_successes: int = 0
    reward_ratio_sum: float = 0.0
    latencies: Deque[float] = field(default_factory=lambda: deque(maxlen=256))

    def record_ask(self, success: bool) -> None:
        self.ask_attempts += 1
        if success:
            self.ask_successes += 1

    def record_completion(
        self,
        latency: float,
        *,
        on_time: bool,
        submit_success: bool,
        reward_ratio: float,
    ) -> None:
        self.completed += 1
        self.latencies.append(float(latency))
        if submit_success:
            self.submit_successes += 1
        if on_time:
            self.on_time_successes += 1
        self.reward_ratio_sum += float(reward_ratio)

    @property
    def ask_success_rate(self) -> Optional[float]:
        if self.ask_attempts == 0:
            return None
        return self.ask_successes / self.ask_attempts

    @property
    def on_time_rate(self) -> Optional[float]:
        if self.completed == 0:
            return None
        return self.on_time_successes / self.completed

    @property
    def submit_success_rate(self) -> Optional[float]:
        if self.completed == 0:
            return None
        return self.submit_successes / self.completed

    @property
    def avg_reward_ratio(self) -> Optional[float]:
        if self.completed == 0:
            return None
        return self.reward_ratio_sum / self.completed

    def percentile_latency(self, quantile: float) -> Optional[float]:
        if not self.latencies:
            return None
        values = sorted(self.latencies)
        idx = int((len(values) - 1) * quantile)
        return values[idx]


@dataclass
class StrategyState:
    inflight_count: int
    risk_used: float
    inflight_by_type: Dict[str, int]
    inflight_by_sla: Dict[str, int]
    recent_on_time_rate: float
    recent_submit_failure_rate: float


@dataclass
class StrategyDecision:
    should_ask: bool
    reason: str
    features: Dict[str, Any]
    estimates: Dict[str, float]
    score: float
    threshold: float
    risk_cost: float


class StrategyEngine:
    def __init__(self, max_inflight: int, sla_seconds: Dict[str, float]):
        self.max_inflight = max_inflight
        self.sla_seconds = sla_seconds
        self.risk_budget = 8.0
        self.base_score_threshold = 0.35
        self.type_risk_weights = {
            "generate_until": 3.0,
            "loglikelihood": 1.0,
            "loglikelihood_rolling": 2.0,
        }
        self.sla_risk_multipliers = {
            "Bronze": 1.0,
            "Silver": 1.0,
            "Gold": 1.2,
            "Platinum": 1.5,
            "Diamond": 2.0,
            "Stellar": 2.5,
            "Glorious": 4.0,
            "Supreme": 4.5,
        }
        self.sla_penalties = {
            "Bronze": 0.00,
            "Silver": 0.02,
            "Gold": 0.05,
            "Platinum": 0.15,
            "Diamond": 0.35,
            "Stellar": 0.55,
            "Glorious": 1.00,
            "Supreme": 1.50,
        }
        self.stats: Dict[Tuple[str, str, str], OnlineStats] = defaultdict(OnlineStats)
        self.recent_outcomes: Deque[Tuple[bool, bool]] = deque(maxlen=64)
        self.exploration_counts: Counter[Tuple[str, str, str]] = Counter()

    def snapshot(self, inflight_meta: Dict[int, Dict[str, Any]]) -> StrategyState:
        risk_used = 0.0
        inflight_by_type: Counter[str] = Counter()
        inflight_by_sla: Counter[str] = Counter()
        for meta in inflight_meta.values():
            risk_used += float(meta["risk_cost"])
            inflight_by_type[meta["request_type"]] += 1
            inflight_by_sla[meta["target_sla"]] += 1

        if self.recent_outcomes:
            recent_on_time_rate = sum(1 for on_time, _ in self.recent_outcomes if on_time) / len(self.recent_outcomes)
            recent_submit_failure_rate = sum(1 for _, submit_success in self.recent_outcomes if not submit_success) / len(self.recent_outcomes)
        else:
            recent_on_time_rate = 1.0
            recent_submit_failure_rate = 0.0

        return StrategyState(
            inflight_count=len(inflight_meta),
            risk_used=risk_used,
            inflight_by_type=dict(inflight_by_type),
            inflight_by_sla=dict(inflight_by_sla),
            recent_on_time_rate=recent_on_time_rate,
            recent_submit_failure_rate=recent_submit_failure_rate,
        )

    def extract_overview_features(self, overview: Dict[str, Any], state: StrategyState) -> Dict[str, Any]:
        raw_type = normalize_text(overview.get("eval_request_type")) or "unknown"
        raw_sla = normalize_text(overview.get("target_sla")) or "Bronze"
        raw_sampling = normalize_text(overview.get("eval_sampling_param")) or "NA"
        task_name = normalize_text(overview.get("eval_task_name")) or "unknown"
        reward = float(overview.get("target_reward") or 0.0)
        max_winners = int(overview.get("max_winners") or 1)
        eval_timeout_s = float(overview.get("eval_timeout_s") or 600.0)

        risk_cost = self.type_risk_weights.get(raw_type, 2.0) * self.sla_risk_multipliers.get(raw_sla, 2.0)
        rho = clamp(state.risk_used / max(self.risk_budget, 1.0), 0.0, 2.0)

        return {
            "task_id": overview.get("task_id"),
            "request_type": raw_type,
            "target_sla": raw_sla,
            "sampling_param": raw_sampling,
            "task_name": task_name,
            "target_reward": reward,
            "max_winners": max_winners,
            "eval_timeout_s": eval_timeout_s,
            "risk_cost": risk_cost,
            "rho": rho,
        }

    def stats_keys(self, features: Dict[str, Any]) -> List[Tuple[str, str, str]]:
        req_type = features["request_type"]
        sla = features["target_sla"]
        sampling = features["sampling_param"] if req_type == "generate_until" else "NA"
        keys = [
            (req_type, sla, sampling),
            (req_type, sla, "*"),
            (req_type, "*", "*"),
            GLOBAL_KEY,
        ]
        dedup: List[Tuple[str, str, str]] = []
        seen = set()
        for key in keys:
            if key not in seen:
                seen.add(key)
                dedup.append(key)
        return dedup

    def _best_stats(self, features: Dict[str, Any], attr: str, min_count: int) -> Optional[OnlineStats]:
        for key in self.stats_keys(features):
            stats = self.stats.get(key)
            if stats is None:
                continue
            if getattr(stats, attr) >= min_count:
                return stats
        return None

    def _default_exec_time(self, features: Dict[str, Any]) -> float:
        req_type = features["request_type"]
        sampling = features["sampling_param"]
        reward = features["target_reward"]

        base = {
            "loglikelihood": 1.0,
            "loglikelihood_rolling": 2.2,
            "generate_until": 3.0,
        }.get(req_type, 2.0)
        sampling_mult = {
            "NA": 1.0,
            "Deterministic": 1.0,
            "Normal": 1.15,
            "HighEntropy": 1.35,
            "ExtremePenalty": 1.45,
        }.get(sampling, 1.2)
        reward_mult = math.sqrt(clamp(reward / 2.2, 0.7, 3.0))
        task_mult = 1.15 if req_type == "loglikelihood_rolling" else 1.0
        return base * sampling_mult * reward_mult * task_mult

    def estimate_task_metrics(self, features: Dict[str, Any], state: StrategyState) -> Dict[str, float]:
        req_type = features["request_type"]
        sla = features["target_sla"]
        reward = features["target_reward"]
        sampling = features["sampling_param"]
        rho = features["rho"]

        latency_stats = self._best_stats(features, "completed", 4)
        default_exec = self._default_exec_time(features)
        empirical_exec = latency_stats.percentile_latency(0.75) if latency_stats else None
        if empirical_exec is None:
            t_exec = default_exec
        else:
            weight = clamp(latency_stats.completed / 20.0, 0.2, 0.85)
            t_exec = empirical_exec * weight + default_exec * (1.0 - weight)

        ask_stats = self._best_stats(features, "ask_attempts", 4)
        default_fill = 0.985 if features["max_winners"] <= 1 else 0.995
        default_fill -= 0.05 * rho
        default_fill = clamp(default_fill, 0.55, 0.995)
        empirical_fill = ask_stats.ask_success_rate if ask_stats else None
        if empirical_fill is None:
            p_fill = default_fill
        else:
            p_fill = clamp(0.5 * default_fill + 0.5 * empirical_fill, 0.4, 0.999)

        submit_stats = self._best_stats(features, "completed", 4)
        default_valid = {
            "loglikelihood": 0.97,
            "loglikelihood_rolling": 0.93,
            "generate_until": 0.90,
        }.get(req_type, 0.9)
        if req_type == "generate_until" and sampling not in ("NA", "Deterministic"):
            default_valid -= 0.08
        default_valid = clamp(default_valid - 0.15 * state.recent_submit_failure_rate, 0.25, 0.99)
        empirical_valid = submit_stats.submit_success_rate if submit_stats else None
        if empirical_valid is None:
            p_valid = default_valid
        else:
            w_valid = clamp(submit_stats.completed / 20.0, 0.2, 0.8)
            p_valid = clamp(default_valid * (1.0 - w_valid) + empirical_valid * w_valid, 0.2, 0.999)

        sla_seconds = self.sla_seconds.get(sla, 6.0)
        ratio = t_exec / max(sla_seconds, 0.25)
        if ratio <= 0.50:
            default_on_time = 0.96
        elif ratio <= 0.75:
            default_on_time = 0.88
        elif ratio <= 1.00:
            default_on_time = 0.72
        elif ratio <= 1.20:
            default_on_time = 0.45
        else:
            default_on_time = 0.12
        empirical_on_time = submit_stats.on_time_rate if submit_stats else None
        if empirical_on_time is None:
            p_on_time = default_on_time
        else:
            w_on_time = clamp(submit_stats.completed / 20.0, 0.2, 0.8)
            p_on_time = clamp(default_on_time * (1.0 - w_on_time) + empirical_on_time * w_on_time, 0.05, 0.995)

        penalty = self.sla_penalties.get(sla, 0.5)
        penalty += 0.12 * rho
        penalty += 0.05 * features["risk_cost"]
        if req_type == "generate_until":
            penalty += 0.18
            if sampling not in ("NA", "Deterministic"):
                penalty += 0.15
        elif req_type == "loglikelihood_rolling":
            penalty += 0.10
        penalty += 0.40 * state.recent_submit_failure_rate
        penalty += max(0.0, 0.8 - state.recent_on_time_rate) * 0.30
        if reward < 2.0:
            penalty += 0.05

        return {
            "p_fill": p_fill,
            "p_valid": p_valid,
            "p_on_time": p_on_time,
            "t_exec": max(t_exec, 0.25),
            "penalty": penalty,
        }

    def score_task(self, features: Dict[str, Any], estimates: Dict[str, float]) -> float:
        reward = features["target_reward"]
        raw = reward * estimates["p_fill"] * estimates["p_on_time"] * estimates["p_valid"] / estimates["t_exec"]
        return raw - estimates["penalty"]

    def _current_threshold(self, features: Dict[str, Any], state: StrategyState) -> float:
        threshold = self.base_score_threshold
        req_type = features["request_type"]
        sampling = features["sampling_param"]
        reward = features["target_reward"]
        rho = clamp(state.risk_used / max(self.risk_budget, 1.0), 0.0, 1.5)

        if req_type == "generate_until":
            threshold += 0.15
            if sampling not in ("NA", "Deterministic"):
                threshold += 0.10
        elif req_type == "loglikelihood_rolling":
            threshold += 0.08

        threshold += 0.20 * rho
        threshold += 0.10 * (state.inflight_count / max(self.max_inflight, 1))
        threshold += 0.40 * state.recent_submit_failure_rate
        threshold += max(0.0, 0.8 - state.recent_on_time_rate) * 0.20
        if reward >= 4.0:
            threshold -= 0.08
        return clamp(threshold, 0.15, 1.5)

    def _has_stable_record(self, features: Dict[str, Any], min_completed: int = 6) -> bool:
        stats = self._best_stats(features, "completed", min_completed)
        if stats is None:
            return False
        on_time = stats.on_time_rate or 0.0
        valid = stats.submit_success_rate or 0.0
        return on_time >= 0.70 and valid >= 0.90

    def _allow_exploration(self, features: Dict[str, Any], state: StrategyState) -> bool:
        key = self.stats_keys(features)[0]
        if self.exploration_counts[key] >= 1:
            return False
        if state.inflight_count > 0:
            return False
        if state.risk_used > self.risk_budget * 0.20:
            return False
        return features["request_type"] == "loglikelihood"

    def should_ask(self, overview: Dict[str, Any], state: StrategyState) -> StrategyDecision:
        features = self.extract_overview_features(overview, state)
        req_type = features["request_type"]
        sla = features["target_sla"]
        risk_cost = features["risk_cost"]

        if state.inflight_count >= self.max_inflight:
            return StrategyDecision(False, "max_inflight", features, {}, float("-inf"), 0.0, risk_cost)
        if state.risk_used + risk_cost > self.risk_budget:
            return StrategyDecision(False, "risk_budget", features, {}, float("-inf"), 0.0, risk_cost)

        if sla in {"Glorious", "Supreme"}:
            return StrategyDecision(False, "sla_disabled", features, {}, float("-inf"), 0.0, risk_cost)
        if req_type == "generate_until" and state.inflight_by_type.get(req_type, 0) >= 1:
            return StrategyDecision(False, "generate_inventory_cap", features, {}, float("-inf"), 0.0, risk_cost)
        if req_type == "loglikelihood_rolling" and state.inflight_by_type.get(req_type, 0) >= 1:
            return StrategyDecision(False, "rolling_inventory_cap", features, {}, float("-inf"), 0.0, risk_cost)
        if sla == "Platinum" and state.risk_used > self.risk_budget * 0.60 and req_type != "loglikelihood":
            return StrategyDecision(False, "platinum_under_load", features, {}, float("-inf"), 0.0, risk_cost)

        if sla in {"Diamond", "Stellar"} and not self._has_stable_record(features):
            if not self._allow_exploration(features, state):
                return StrategyDecision(False, "high_sla_not_proven", features, {}, float("-inf"), 0.0, risk_cost)

        estimates = self.estimate_task_metrics(features, state)
        score = self.score_task(features, estimates)
        threshold = self._current_threshold(features, state)
        if score < threshold:
            return StrategyDecision(False, "score_below_threshold", features, estimates, score, threshold, risk_cost)

        return StrategyDecision(True, "accept", features, estimates, score, threshold, risk_cost)

    def record_ask_result(self, features: Dict[str, Any], success: bool) -> None:
        for key in self.stats_keys(features):
            self.stats[key].record_ask(success)

    def register_accepted(self, decision: StrategyDecision) -> Dict[str, Any]:
        key = self.stats_keys(decision.features)[0]
        self.exploration_counts[key] += 1
        return {
            "task_id": decision.features["task_id"],
            "accepted_at": time.monotonic(),
            "request_type": decision.features["request_type"],
            "target_sla": decision.features["target_sla"],
            "risk_cost": decision.risk_cost,
            "features": decision.features,
            "score": decision.score,
            "threshold": decision.threshold,
        }

    def record_task_outcome(
        self,
        features: Dict[str, Any],
        *,
        latency: float,
        on_time: bool,
        submit_success: bool,
        reward_ratio: float,
    ) -> None:
        for key in self.stats_keys(features):
            self.stats[key].record_completion(
                latency,
                on_time=on_time,
                submit_success=submit_success,
                reward_ratio=reward_ratio,
            )
        self.recent_outcomes.append((on_time, submit_success))


class ContestClient:
    def __init__(self, args: argparse.Namespace):
        self.platform_url = args.platform_url.rstrip("/")
        self.inference_url = f"http://127.0.0.1:{args.contestant_port}"
        self.token = args.token
        self.team_name = args.team_name
        self.max_inflight = args.max_inflight
        self.query_interval = args.query_interval
        self.request_timeout = aiohttp.ClientTimeout(total=args.http_timeout)
        self.sem = asyncio.Semaphore(self.max_inflight)
        self.session: aiohttp.ClientSession | None = None
        model_path = os.environ.get("MODEL_PATH")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path) if model_path else None
        self.sla_seconds = load_sla_seconds()
        self.strategy = StrategyEngine(max_inflight=self.max_inflight, sla_seconds=self.sla_seconds)
        self.inflight_meta: Dict[int, Dict[str, Any]] = {}

    async def start(self):
        connector = aiohttp.TCPConnector(limit=100, ttl_dns_cache=60)
        self.session = aiohttp.ClientSession(timeout=self.request_timeout, connector=connector)
        logger.info("⚡ Async HTTP Pool initialized. [Limit: 100]")
        logger.info("Loaded SLA seconds: %s", self.sla_seconds)
        await self.register()
        await self.wait_inference_ready()
        logger.info("✅ System registered and inference server ready. Starting Dispatcher...")
        await self.dispatch_loop()

    async def close(self):
        if self.session is not None:
            await self.session.close()
            logger.info("🛑 Async HTTP Pool safely closed.")

    async def register(self):
        assert self.session is not None
        payload = {"name": self.team_name, "token": self.token}
        for _ in range(30):
            try:
                async with self.session.post(f"{self.platform_url}/register", json=payload) as resp:
                    data = await resp.json()
                    if resp.status == 200 and data.get("status") == "ok":
                        logger.info("✅ Successfully registered team: %s", self.team_name)
                        return
                    logger.warning("register failed: status=%s body=%s", resp.status, data)
            except Exception as exc:
                logger.warning("register exception: %s", exc)
            await asyncio.sleep(1)
        raise RuntimeError("register failed")

    async def wait_inference_ready(self):
        assert self.session is not None
        url = f"{self.inference_url}/v1/models"
        logger.info("Waiting for inference engine readiness: %s", url)
        while not STOP:
            try:
                async with self.session.get(url) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            await asyncio.sleep(0.5)
        raise RuntimeError("stopped while waiting inference ready")

    async def query_task(self) -> Optional[Dict[str, Any]]:
        assert self.session is not None
        async with self.session.post(f"{self.platform_url}/query", json={"token": self.token}) as resp:
            if resp.status == 404:
                return None
            resp.raise_for_status()
            payload = await resp.json()
            if isinstance(payload, dict) and isinstance(payload.get("overview"), dict):
                return payload["overview"]
            return payload

    async def ask_task(self, overview: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        assert self.session is not None
        payload = {
            "token": self.token,
            "task_id": overview["task_id"],
            "sla": overview["target_sla"],
        }
        async with self.session.post(f"{self.platform_url}/ask", json=payload) as resp:
            resp.raise_for_status()
            data = await resp.json()
            if data.get("status") != "accepted":
                return None
            return data["task"]

    async def submit_task(self, task: Dict[str, Any]) -> None:
        assert self.session is not None
        payload = {
            "user": {"name": self.team_name, "token": self.token},
            "msg": task,
        }
        async with self.session.post(f"{self.platform_url}/submit", json=payload) as resp:
            text = await resp.text()
            if resp.status != 200:
                raise RuntimeError(f"submit failed: {resp.status} {text}")

    async def dispatch_loop(self):
        logger.info("🔥 Task Dispatcher entering loop. max_inflight=%s", self.max_inflight)
        background: set[asyncio.Task] = set()
        while not STOP:
            await self.sem.acquire()
            try:
                overview = await self.query_task()
                if overview is None:
                    self.sem.release()
                    await asyncio.sleep(self.query_interval)
                    continue

                state = self.strategy.snapshot(self.inflight_meta)
                decision = self.strategy.should_ask(overview, state)
                if not decision.should_ask:
                    if decision.features["target_reward"] >= 3.0 or decision.features["target_sla"] not in {"Bronze", "Silver"}:
                        logger.info(
                            "⏭️ [SKIP] Task %s (%s %s) reason=%s score=%.3f threshold=%.3f reward=%.3f",
                            decision.features["task_id"],
                            decision.features["request_type"],
                            decision.features["target_sla"],
                            decision.reason,
                            decision.score,
                            decision.threshold,
                            decision.features["target_reward"],
                        )
                    self.sem.release()
                    await asyncio.sleep(self.query_interval)
                    continue

                task = await self.ask_task(overview)
                self.strategy.record_ask_result(decision.features, task is not None)
                if task is None:
                    logger.info(
                        "⛔ [REJECTED] Task %s (%s %s) by platform after ask",
                        decision.features["task_id"],
                        decision.features["request_type"],
                        decision.features["target_sla"],
                    )
                    self.sem.release()
                    await asyncio.sleep(self.query_interval)
                    continue

                task.setdefault("overview", overview)
                meta = self.strategy.register_accepted(decision)
                task_id = int(decision.features["task_id"])
                self.inflight_meta[task_id] = meta
                logger.info(
                    "📥 [ACCEPT] Task %s (%s %s) score=%.3f threshold=%.3f risk=%.2f",
                    task_id,
                    decision.features["request_type"],
                    decision.features["target_sla"],
                    decision.score,
                    decision.threshold,
                    state.risk_used + decision.risk_cost,
                )
                task_future = asyncio.create_task(self.handle_task(task, meta))
                background.add(task_future)
                task_future.add_done_callback(background.discard)
            except Exception as exc:
                logger.error("Dispatcher error: %s", exc)
                self.sem.release()
                await asyncio.sleep(0.5)

        if background:
            await asyncio.gather(*background, return_exceptions=True)

    async def handle_task(self, task: Dict[str, Any], meta: Dict[str, Any]):
        task_id = int(meta["task_id"])
        processing_success = True
        submit_success = False
        try:
            for msg in task.get("messages", []):
                await self.process_message(msg)
        except Exception as exc:
            processing_success = False
            logger.error("Task-level failure for %s: %s", task_id, exc)
            for msg in task.get("messages", []):
                self.fill_failure(msg)
        finally:
            try:
                await self.submit_task(task)
                submit_success = True
                logger.info("📤 [SUBMIT] Task %s", task_id)
            except Exception as exc:
                logger.error("Submit failed for task %s: %s", task_id, exc)

            latency = time.monotonic() - meta["accepted_at"]
            sla_limit = self.sla_seconds.get(meta["target_sla"], float("inf"))
            on_time = submit_success and latency <= sla_limit
            reward_ratio = 1.0 if submit_success and on_time and processing_success else 0.0
            self.strategy.record_task_outcome(
                meta["features"],
                latency=latency,
                on_time=on_time,
                submit_success=submit_success,
                reward_ratio=reward_ratio,
            )
            self.inflight_meta.pop(task_id, None)
            self.sem.release()

    def fill_failure(self, msg: Dict[str, Any]):
        rt = msg.get("eval_request_type")
        if rt == "generate_until":
            msg["response"] = ""
            msg["accuracy"] = None
        else:
            msg["response"] = None
            msg["accuracy"] = float(-1e30)

    async def process_message(self, msg: Dict[str, Any]):
        rt = msg.get("eval_request_type")
        if rt == "generate_until":
            msg["response"] = await self.generate(msg["prompt"], msg.get("eval_gen_kwargs") or {})
            msg["accuracy"] = None
        elif rt == "loglikelihood":
            msg["response"] = None
            msg["accuracy"] = await self.loglikelihood(msg["prompt"], msg.get("eval_continuation", ""))
        elif rt == "loglikelihood_rolling":
            msg["response"] = None
            msg["accuracy"] = await self.rolling_loglikelihood(msg["prompt"])
        else:
            raise RuntimeError(f"unknown request type: {rt}")

    async def generate(self, prompt: str, gen_kwargs: Dict[str, Any]) -> str:
        assert self.session is not None
        payload = {
            "model": os.environ.get("MODEL_NAME", "Qwen3-32B"),
            "prompt": prompt,
            "max_tokens": int(gen_kwargs.get("max_gen_toks", 256) or 256),
            "temperature": float(gen_kwargs.get("temperature", 0.0) or 0.0),
            "top_p": float(gen_kwargs.get("top_p", 1.0) or 1.0),
            "top_k": int(gen_kwargs.get("top_k", -1) or -1),
            "stop": gen_kwargs.get("until") or [],
        }
        async with self.session.post(f"{self.inference_url}/v1/completions", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"generate failed: {resp.status} {await resp.text()}")
            data = await resp.json()
            return data["choices"][0]["text"]

    async def echoed_logprobs(self, text: str) -> List[Optional[float]]:
        assert self.session is not None
        payload = {
            "model": os.environ.get("MODEL_NAME", "Qwen3-32B"),
            "prompt": text,
            "max_tokens": 0,
            "logprobs": 1,
            "echo": True,
        }
        async with self.session.post(f"{self.inference_url}/v1/completions", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"logprobs failed: {resp.status} {await resp.text()}")
            data = await resp.json()
            return data["choices"][0]["logprobs"]["token_logprobs"]

    def encode(self, text: str) -> List[int]:
        if self.tokenizer is None:
            raise RuntimeError("tokenizer is not available")
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, token_ids: List[int]) -> str:
        if self.tokenizer is None:
            raise RuntimeError("tokenizer is not available")
        return self.tokenizer.decode(token_ids)

    async def loglikelihood(self, prompt: str, continuation: str) -> float:
        prompt_ids = self.encode(prompt)
        full = prompt + continuation
        lps = await self.echoed_logprobs(full)
        cont_lps = lps[len(prompt_ids):]
        return float(sum(lp for lp in cont_lps if lp is not None))

    async def rolling_loglikelihood(self, text: str, max_len: int = 2048, stride: int = 512) -> float:
        token_ids = self.encode(text)
        if not token_ids:
            return 0.0
        total = 0.0
        for i in range(0, len(token_ids), stride):
            begin = max(i + stride - max_len, 0)
            end = min(i + stride, len(token_ids))
            trg_len = end - i
            window_ids = token_ids[begin:end]
            window_text = self.decode(window_ids)
            lps = await self.echoed_logprobs(window_text)
            tail = lps[-trg_len:]
            total += sum(lp for lp in tail if lp is not None)
            if end == len(token_ids):
                break
        return float(total)


def make_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform-url", type=str, required=True)
    parser.add_argument("--contestant-port", type=int, required=True)
    parser.add_argument("--token", type=str, required=True)
    parser.add_argument("--team-name", type=str, required=True)
    parser.add_argument("--max-inflight", type=int, default=2)
    parser.add_argument("--query-interval", type=float, default=0.1)
    parser.add_argument("--http-timeout", type=float, default=60.0)
    return parser.parse_args()


def _signal_handler(signum, _frame):
    global STOP
    STOP = True
    logger.warning("⚠️ Received exit signal %s...", signal.Signals(signum).name)


async def main_async():
    args = make_args()
    client = ContestClient(args)
    await client.start()
    await client.close()


def main():
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    try:
        import uvloop

        uvloop.install()
    except Exception:
        pass
    try:
        asyncio.run(main_async())
    finally:
        logger.info("Client cleanly exited. Good luck!")


if __name__ == "__main__":
    main()
