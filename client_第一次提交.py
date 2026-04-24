import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import re
import signal
import time
from collections import defaultdict, deque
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

DEFAULT_SLA_SECONDS = {
    "Bronze": 10.0,
    "Silver": 8.0,
    "Gold": 6.0,
    "Platinum": 4.0,
    "Diamond": 2.0,
    "Stellar": 1.5,
    "Glorious": 0.8,
    "Supreme": 0.5,
}


def build_sla_seconds(runtime_cfg: Dict[str, Any]) -> Dict[str, float]:
    sla_seconds = dict(DEFAULT_SLA_SECONDS)
    raw_levels = runtime_cfg.get("sla_levels") or {}
    if not isinstance(raw_levels, dict):
        return sla_seconds

    for level, cfg in raw_levels.items():
        if not isinstance(cfg, dict):
            continue

        raw_val = (
            cfg.get("max_latency")
            or cfg.get("latency_max")
            or cfg.get("ttft_avg")
        )

        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue

        if val > 0:
            sla_seconds[level] = val

    return sla_seconds

SLA_RISK = {
    "Bronze": 1.0,
    "Silver": 1.0,
    "Gold": 1.2,
    "Platinum": 1.5,
    "Diamond": 2.0,
    "Stellar": 2.8,
    "Glorious": 4.0,
    "Supreme": 5.0,
}

TYPE_RISK = {
    "loglikelihood": 1.0,
    "loglikelihood_rolling": 1.2,
    "generate_until": 1.5,
}

SAMPLING_RISK = {
    "Deterministic": 1.0,
    "Normal": 1.08,
    "HighEntropy": 1.25,
    "ExtremePenalty": 1.35,
}


def normalize_text(text: Optional[str]) -> str:
    return " ".join((text or "").strip().split())


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def load_runtime_config() -> Dict[str, Any]:
    path = os.environ.get("CONFIG_PATH")
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Failed to load config %s: %s", path, exc)
        return {}


@dataclass
class BucketStats:
    count: int = 0
    on_sla_count: int = 0
    before_timeout_count: int = 0
    miss_timeout_count: int = 0
    submit_success_count: int = 0
    protocol_failure_count: int = 0
    empty_response_count: int = 0
    ewma_latency_s: Optional[float] = None
    latencies: Deque[float] = field(default_factory=lambda: deque(maxlen=256))

    def update(
        self,
        latency_s: float,
        on_sla: bool,
        before_timeout: bool,
        miss_timeout: bool,
        submit_success: bool,
        protocol_failure: bool,
        empty_response: bool,
    ) -> None:
        self.count += 1
        self.latencies.append(float(latency_s))
        alpha = 0.30
        if self.ewma_latency_s is None:
            self.ewma_latency_s = float(latency_s)
        else:
            self.ewma_latency_s = alpha * float(latency_s) + (1.0 - alpha) * self.ewma_latency_s
        if on_sla:
            self.on_sla_count += 1
        if before_timeout:
            self.before_timeout_count += 1
        if miss_timeout:
            self.miss_timeout_count += 1
        if submit_success:
            self.submit_success_count += 1
        if protocol_failure:
            self.protocol_failure_count += 1
        if empty_response:
            self.empty_response_count += 1

    def rate(self, attr: str, default: float = 0.0) -> float:
        if self.count <= 0:
            return default
        return getattr(self, attr) / self.count

    def quantile(self, q: float) -> Optional[float]:
        if not self.latencies:
            return None
        values = sorted(self.latencies)
        idx = int(round((len(values) - 1) * q))
        return values[max(0, min(len(values) - 1, idx))]


class OnlineStats:
    def __init__(self):
        self.pre: Dict[Tuple[Any, ...], BucketStats] = defaultdict(BucketStats)
        self.post: Dict[Tuple[Any, ...], BucketStats] = defaultdict(BucketStats)

    def _pick(
        self, store: Dict[Tuple[Any, ...], BucketStats], keys: List[Tuple[Any, ...]]
    ) -> Tuple[Optional[Tuple[Any, ...]], Optional[BucketStats]]:
        for key in keys:
            stats = store.get(key)
            if stats and stats.count > 0:
                return key, stats
        return None, None

    def get_pre(self, keys: List[Tuple[Any, ...]]) -> Tuple[Optional[Tuple[Any, ...]], Optional[BucketStats]]:
        return self._pick(self.pre, keys)

    def get_post(self, keys: List[Tuple[Any, ...]]) -> Tuple[Optional[Tuple[Any, ...]], Optional[BucketStats]]:
        return self._pick(self.post, keys)

    def update_pre(self, key: Tuple[Any, ...], **kwargs: Any) -> None:
        self.pre[key].update(**kwargs)

    def update_post(self, key: Tuple[Any, ...], **kwargs: Any) -> None:
        self.post[key].update(**kwargs)


@dataclass
class StrategyConfig:
    admission_inventory_cap: int
    execution_slots: int
    max_queue_backlog: int
    total_risk_budget: float = 15.0
    negative_reward_multiplier: float = 1.0
    base_threshold: float = 0.05
    submit_buffer_s: float = 0.8
    endgame_margin_s: float = 3.0
    freeze_window_s: float = 2.5
    backend_poll_interval_s: float = 0.5
    probe_reject_threshold: int = 6
    probe_min_gap_s: float = 15.0
    backend_waiting_hard_cap_factor: float = 2.0
    beta_queue: float = 0.8
    beta_kv_cache: float = 0.7
    gamma_queue: float = 0.35
    delta_queue: float = 0.08


@dataclass
class StrategyState:
    now: float
    contest_elapsed_s: float
    contest_remaining_s: Optional[float]
    active_count: int
    queued_count: int
    executing_count: int
    risk_used: float
    type_active: Dict[str, int]
    recent_protocol_fail_rate: float
    recent_timeout_rate: float
    recent_submit_fail_rate: float
    admission_frozen: bool
    backend_running: float
    backend_waiting: float
    backend_kv_cache_usage: float
    backend_state_fresh: bool
    backend_queue_factor: float


@dataclass
class BackendState:
    running: float = 0.0
    waiting: float = 0.0
    kv_cache_usage: float = 0.0
    last_ok_ts: float = 0.0
    last_error: str = ""

    @property
    def fresh(self) -> bool:
        return self.last_ok_ts > 0.0 and (time.time() - self.last_ok_ts) <= 3.0

    @property
    def queue_factor(self) -> float:
        return self.waiting / max(self.running, 1.0)


@dataclass
class TaskRecord:
    task_id: int
    overview: Dict[str, Any]
    task: Dict[str, Any]
    pre_key: Tuple[Any, ...]
    pre_score: float
    pre_t_guard: float
    pre_p_on_sla: float
    pre_p_miss_timeout: float
    pre_risk_cost: float
    post_key: Optional[Tuple[Any, ...]] = None
    post_score: float = 0.0
    post_t_guard: float = 0.0
    post_p_on_sla: float = 0.0
    post_p_miss_timeout: float = 0.0
    post_priority: float = 0.0
    post_risk_cost: float = 0.0
    query_ts: float = 0.0
    ask_ts: float = 0.0
    start_exec_ts: Optional[float] = None
    submit_ts: Optional[float] = None
    state: str = "asked"
    protocol_failure: bool = False
    submit_success: bool = False
    empty_response: bool = False
    submit_result: Dict[str, Any] | None = None


class TemplateEngine:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer

    def get_messages(self, overview: Dict[str, Any], task_msg: Dict[str, Any]) -> List[Dict[str, str]]:
        req_type = str(task_msg.get("eval_request_type") or overview.get("eval_request_type") or "")
        raw_prompt = task_msg.get("prompt", "")
        target_sla = str(overview.get("target_sla", ""))
        gen_kwargs = task_msg.get("eval_gen_kwargs") or {}
        temperature = float(gen_kwargs.get("temperature", 0.0) or 0.0)

        if "loglikelihood" in req_type:
            return [
                {"role": "system", "content": "You are a precise expert. Choose the correct option immediately. NO explanation."},
                {"role": "user", "content": raw_prompt},
            ]

        if req_type == "generate_until" and target_sla in {"Supreme", "Glorious", "Stellar"}:
            return [
                {"role": "system", "content": "You are an exact answering system. Output ONLY the final answer. NO reasoning. NO <think> tags. NO extra words."},
                {"role": "user", "content": raw_prompt},
            ]

        if req_type == "generate_until" and target_sla not in {"Supreme", "Glorious", "Stellar"} and temperature > 0.3:
            return [
                {"role": "system", "content": "You are a helpful, creative assistant. Provide a direct response. Do NOT use <think> tags."},
                {"role": "user", "content": raw_prompt},
            ]

        if req_type == "generate_until" and target_sla in {"Diamond", "Platinum"} and temperature <= 0.3:
            return [
                {"role": "system", "content": "You are a concise mathematician. State exactly ONE core equation or key logical step, then provide the final answer."},
                {"role": "user", "content": raw_prompt},
            ]

        if req_type == "generate_until" and target_sla in {"Gold", "Silver", "Bronze"} and temperature <= 0.3:
            return [
                {"role": "system", "content": "You are an elite logical solver. You MUST think step-by-step deeply before providing the final answer."},
                {"role": "user", "content": raw_prompt},
            ]

        return [
            {"role": "system", "content": "You are a helpful assistant. Provide a direct response."},
            {"role": "user", "content": raw_prompt},
        ]

    def render_prompt(self, messages: List[Dict[str, str]], add_generation_prompt: bool = False) -> str:
        if self.tokenizer is not None and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            except Exception:
                pass

        parts: List[str] = []
        for msg in messages:
            parts.append(f"{msg.get('role', 'user').upper()}: {msg.get('content', '')}")
        if add_generation_prompt:
            parts.append("ASSISTANT:")
        return "\n".join(parts)


class BackendStateMonitor:
    METRIC_PATTERNS = {
        "running": [
            re.compile(r"vllm:num_requests_running\s+([0-9eE+.\-]+)"),
            re.compile(r"vllm_num_requests_running\s+([0-9eE+.\-]+)"),
        ],
        "waiting": [
            re.compile(r"vllm:num_requests_waiting\s+([0-9eE+.\-]+)"),
            re.compile(r"vllm_num_requests_waiting\s+([0-9eE+.\-]+)"),
        ],
        "kv_cache_usage": [
            re.compile(r"vllm:gpu_cache_usage_perc\s+([0-9eE+.\-]+)"),
            re.compile(r"vllm_gpu_cache_usage_perc\s+([0-9eE+.\-]+)"),
        ],
    }

    def __init__(self, session: aiohttp.ClientSession, metrics_url: str, poll_interval_s: float):
        self.session = session
        self.metrics_url = metrics_url
        self.poll_interval_s = max(0.2, poll_interval_s)
        self.state = BackendState()
        self.task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        self.task = asyncio.create_task(self._run())

    async def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task

    def snapshot(self) -> BackendState:
        return BackendState(
            running=self.state.running,
            waiting=self.state.waiting,
            kv_cache_usage=self.state.kv_cache_usage,
            last_ok_ts=self.state.last_ok_ts,
            last_error=self.state.last_error,
        )

    def _extract_metric(self, body: str, name: str) -> Optional[float]:
        for pattern in self.METRIC_PATTERNS[name]:
            match = pattern.search(body)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    return None
        return None

    async def _run(self) -> None:
        while not STOP:
            try:
                async with self.session.get(self.metrics_url) as resp:
                    if resp.status != 200:
                        self.state.last_error = f"metrics status={resp.status}"
                    else:
                        body = await resp.text()
                        running = self._extract_metric(body, "running")
                        waiting = self._extract_metric(body, "waiting")
                        kv_cache = self._extract_metric(body, "kv_cache_usage")
                        if running is not None:
                            self.state.running = running
                        if waiting is not None:
                            self.state.waiting = waiting
                        if kv_cache is not None:
                            self.state.kv_cache_usage = kv_cache
                        self.state.last_ok_ts = time.time()
                        self.state.last_error = ""
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.state.last_error = str(exc)
            await asyncio.sleep(self.poll_interval_s)


class StrategyEngine:
    def __init__(self, config: StrategyConfig, stats: OnlineStats, tokenizer: Any, contest_duration_s: Optional[float]):
        self.config = config
        self.stats = stats
        self.tokenizer = tokenizer
        self.contest_duration_s = contest_duration_s
        self.reject_streaks: Dict[Tuple[Any, ...], int] = defaultdict(int)
        self.last_probe_ts: Dict[Tuple[Any, ...], float] = {}

    def build_state(
        self,
        records: Dict[int, TaskRecord],
        started_at: float,
        admission_frozen_until: float,
        backend: Optional[BackendState],
    ) -> StrategyState:
        now = time.time()
        active = [r for r in records.values() if r.state in {"asked", "queued", "executing"}]
        type_active: Dict[str, int] = defaultdict(int)
        risk_used = 0.0
        queued = 0
        executing = 0
        for record in active:
            req_type = record.overview.get("eval_request_type", "")
            type_active[req_type] += 1
            risk_used += record.post_risk_cost or record.pre_risk_cost
            if record.state == "queued":
                queued += 1
            elif record.state == "executing":
                executing += 1

        _, global_stats = self.stats.get_pre([("global",)])
        protocol_fail_rate = global_stats.rate("protocol_failure_count", 0.0) if global_stats else 0.0
        timeout_rate = global_stats.rate("miss_timeout_count", 0.0) if global_stats else 0.0
        submit_fail_rate = 1.0 - global_stats.rate("submit_success_count", 1.0) if global_stats else 0.0

        elapsed = now - started_at
        remaining = None if self.contest_duration_s is None else max(0.0, self.contest_duration_s - elapsed)
        backend_running = backend.running if backend else 0.0
        backend_waiting = backend.waiting if backend else 0.0
        backend_kv_cache_usage = backend.kv_cache_usage if backend else 0.0
        backend_state_fresh = backend.fresh if backend else False
        local_queue_factor = queued / max(1, self.config.execution_slots) + 0.5 * executing / max(1, self.config.execution_slots)
        backend_queue_factor = backend.queue_factor if backend_state_fresh else local_queue_factor
        return StrategyState(
            now=now,
            contest_elapsed_s=elapsed,
            contest_remaining_s=remaining,
            active_count=len(active),
            queued_count=queued,
            executing_count=executing,
            risk_used=risk_used,
            type_active=dict(type_active),
            recent_protocol_fail_rate=protocol_fail_rate,
            recent_timeout_rate=timeout_rate,
            recent_submit_fail_rate=submit_fail_rate,
            admission_frozen=now < admission_frozen_until,
            backend_running=backend_running,
            backend_waiting=backend_waiting,
            backend_kv_cache_usage=backend_kv_cache_usage,
            backend_state_fresh=backend_state_fresh,
            backend_queue_factor=backend_queue_factor,
        )

    def stop_taking_new_tasks(self, state: StrategyState) -> bool:
        if state.contest_remaining_s is None:
            return False
        dynamic_margin = self.config.endgame_margin_s + 0.8 * state.queued_count + 0.5 * state.executing_count
        return state.contest_remaining_s <= dynamic_margin

    def _sampling_name(self, overview: Dict[str, Any]) -> str:
        return normalize_text(overview.get("eval_sampling_param", "") or "Deterministic") or "Deterministic"

    def _overview_keys(self, overview: Dict[str, Any]) -> List[Tuple[Any, ...]]:
        req_type = overview.get("eval_request_type", "")
        sla = overview.get("target_sla", "")
        sampling = self._sampling_name(overview)
        task_name = overview.get("eval_task_name") or overview.get("eval_task_name", "") or ""
        return [
            (req_type, sla, sampling, task_name),
            (req_type, sla, sampling),
            (req_type, sla),
            (req_type,),
            ("global",),
        ]

    def _post_keys(self, overview: Dict[str, Any], complexity_bucket: str) -> List[Tuple[Any, ...]]:
        req_type = overview.get("eval_request_type", "")
        sla = overview.get("target_sla", "")
        sampling = self._sampling_name(overview)
        task_name = overview.get("eval_task_name") or ""
        return [
            (req_type, sla, sampling, task_name, complexity_bucket),
            (req_type, sla, sampling, complexity_bucket),
            (req_type, sla, complexity_bucket),
            (req_type, complexity_bucket),
            (req_type, sla, sampling),
            (req_type, sla),
            (req_type,),
            ("global",),
        ]

    def _risk_cost_overview(self, overview: Dict[str, Any]) -> float:
        req_type = overview.get("eval_request_type", "")
        sla = overview.get("target_sla", "Bronze")
        sampling = self._sampling_name(overview)
        cost = TYPE_RISK.get(req_type, 2.0) * SLA_RISK.get(sla, 2.0)
        if req_type == "generate_until":
            cost *= SAMPLING_RISK.get(sampling, 1.15)
        return cost

    def _type_whitelist(self, overview: Dict[str, Any], state: StrategyState) -> Tuple[bool, str]:
        req_type = overview.get("eval_request_type", "")
        sla = overview.get("target_sla", "")
        if sla in {"Glorious", "Supreme"}:
            return False, "cold_block_high_sla"
        if req_type == "loglikelihood":
            return True, "ok"
        if req_type == "loglikelihood_rolling":
            if sla in {"Diamond", "Stellar", "Glorious", "Supreme"}:
                return False, "rolling_high_sla"
            if state.type_active.get(req_type, 0) >= 1 and state.queued_count > 0:
                return False, "rolling_backlog"
            return True, "ok"
        if req_type == "generate_until":
            if sla in {"Diamond", "Stellar", "Glorious", "Supreme"}:
                return False, "generate_high_sla"
            if state.type_active.get(req_type, 0) >= 1:
                return False, "generate_inventory_cap"
            return True, "ok"
        return False, "unknown_type"

    def _default_preask_time(self, overview: Dict[str, Any]) -> float:
        req_type = overview.get("eval_request_type", "")
        reward = float(overview.get("target_reward", 1.0) or 1.0)
        sampling = self._sampling_name(overview)
        base = {
            "loglikelihood": 1.0,
            "loglikelihood_rolling": 2.2,
            "generate_until": 3.2,
        }.get(req_type, 2.5)
        reward_scale = max(0.8, math.sqrt(max(reward, 0.1) / 2.2))
        sampling_scale = 1.0
        if req_type == "generate_until":
            sampling_scale = SAMPLING_RISK.get(sampling, 1.15)
        return base * reward_scale * sampling_scale

    def _prior_on_sla(self, overview: Dict[str, Any]) -> float:
        req_type = overview.get("eval_request_type", "")
        sla = overview.get("target_sla", "Bronze")
        sampling = self._sampling_name(overview)
        base = {
            "Bronze": 0.96,
            "Silver": 0.93,
            "Gold": 0.89,
            "Platinum": 0.80,
            "Diamond": 0.66,
            "Stellar": 0.54,
            "Glorious": 0.28,
            "Supreme": 0.16,
        }.get(sla, 0.7)
        base += {
            "loglikelihood": 0.07,
            "loglikelihood_rolling": -0.01,
            "generate_until": -0.08,
        }.get(req_type, 0.0)
        if req_type == "generate_until":
            base += {
                "Deterministic": 0.02,
                "Normal": -0.02,
                "HighEntropy": -0.07,
                "ExtremePenalty": -0.10,
            }.get(sampling, -0.03)
        return clamp01(base)

    def _prior_miss_timeout(self, overview: Dict[str, Any], state: StrategyState) -> float:
        req_type = overview.get("eval_request_type", "")
        sla = overview.get("target_sla", "Bronze")
        base = {
            "Bronze": 0.01,
            "Silver": 0.015,
            "Gold": 0.025,
            "Platinum": 0.04,
            "Diamond": 0.07,
            "Stellar": 0.09,
            "Glorious": 0.14,
            "Supreme": 0.18,
        }.get(sla, 0.05)
        base += {
            "loglikelihood": 0.0,
            "loglikelihood_rolling": 0.015,
            "generate_until": 0.03,
        }.get(req_type, 0.02)
        base += 0.02 * state.queued_count + 0.015 * state.executing_count
        return clamp01(base)

    def _mix_with_stats(
        self,
        prior_on: float,
        prior_miss: float,
        stats: Optional[BucketStats],
    ) -> Tuple[float, float, Optional[float]]:
        if not stats or stats.count <= 0:
            return prior_on, prior_miss, None
        weight = min(0.75, stats.count / 20.0)
        on_rate = (1.0 - weight) * prior_on + weight * stats.rate("on_sla_count", prior_on)
        miss_rate = (1.0 - weight) * prior_miss + weight * stats.rate("miss_timeout_count", prior_miss)
        return clamp01(on_rate), clamp01(miss_rate), stats.quantile(0.75)

    def _dynamic_threshold(self, state: StrategyState) -> float:
        load = state.active_count / max(1, self.config.admission_inventory_cap)
        threshold = self.config.base_threshold
        threshold += 0.06 * load
        threshold += 0.04 * min(state.backend_queue_factor, 3.0)
        threshold += 0.4 * state.recent_timeout_rate
        threshold += 0.25 * state.recent_submit_fail_rate
        threshold += 0.25 * state.recent_protocol_fail_rate
        return threshold

    def _latency_multiplier(self, state: StrategyState) -> float:
        kv_excess = max(0.0, state.backend_kv_cache_usage - 0.7)
        return 1.0 + self.config.beta_queue * min(state.backend_queue_factor, 4.0) + self.config.beta_kv_cache * kv_excess

    def _should_force_probe(
        self,
        key: Tuple[Any, ...],
        stats: Optional[BucketStats],
        state: StrategyState,
    ) -> bool:
        now = time.time()
        if state.backend_queue_factor >= 2.5:
            return False
        if state.queued_count >= self.config.max_queue_backlog:
            return False
        if state.executing_count >= self.config.execution_slots:
            return False
        last_probe = self.last_probe_ts.get(key, 0.0)
        if now - last_probe < self.config.probe_min_gap_s:
            return False
        if stats is None or stats.count <= 0:
            return True
        return self.reject_streaks.get(key, 0) >= self.config.probe_reject_threshold

    def pre_ask_decision(self, overview: Dict[str, Any], state: StrategyState) -> Dict[str, Any]:
        primary_key = self._overview_keys(overview)[0]
        if state.admission_frozen:
            return {"accept": False, "reason": "admission_frozen"}
        if self.stop_taking_new_tasks(state):
            return {"accept": False, "reason": "stop_taking"}
        if state.active_count >= self.config.admission_inventory_cap:
            return {"accept": False, "reason": "inventory_full"}
        if state.queued_count >= self.config.max_queue_backlog:
            return {"accept": False, "reason": "queue_full"}

        whitelist_ok, whitelist_reason = self._type_whitelist(overview, state)
        if not whitelist_ok:
            return {"accept": False, "reason": whitelist_reason}

        risk_cost = self._risk_cost_overview(overview)
        if state.risk_used + risk_cost > self.config.total_risk_budget:
            return {"accept": False, "reason": "risk_budget_exceeded"}

        default_time = self._default_preask_time(overview)
        if state.contest_remaining_s is not None:
            required = default_time + self.config.submit_buffer_s + self.config.endgame_margin_s
            if state.contest_remaining_s <= required:
                return {"accept": False, "reason": "contest_time_too_short"}

        _, stats = self.stats.get_pre(self._overview_keys(overview))
        prior_on = self._prior_on_sla(overview)
        prior_miss = self._prior_miss_timeout(overview, state)
        p_on, p_miss, p75 = self._mix_with_stats(prior_on, prior_miss, stats)
        ewma = stats.ewma_latency_s if stats and stats.ewma_latency_s is not None else None
        t_guard = max(default_time, p75 or 0.0, ewma or 0.0, 0.35)
        t_guard *= self._latency_multiplier(state)
        p_on = clamp01(p_on * math.exp(-self.config.gamma_queue * min(state.backend_queue_factor, 4.0)))
        p_miss = clamp01(p_miss + self.config.delta_queue * min(state.backend_queue_factor, 4.0))
        reward = float(overview.get("target_reward", 0.0) or 0.0)
        penalty = 0.01 * risk_cost + 0.02 * state.queued_count + 0.05 * min(state.backend_queue_factor, 3.0) + 0.4 * state.recent_protocol_fail_rate
        score = (reward * p_on - self.config.negative_reward_multiplier * reward * p_miss) / max(t_guard, 0.25)
        score -= penalty
        threshold = self._dynamic_threshold(state)
        accept = score >= threshold
        probe = False
        if not accept and self._should_force_probe(primary_key, stats, state):
            probe = True
            accept = True
        if accept:
            self.reject_streaks[primary_key] = 0
            if probe:
                self.last_probe_ts[primary_key] = time.time()
        else:
            self.reject_streaks[primary_key] += 1
        return {
            "accept": accept,
            "reason": "probe" if probe else ("score_ok" if score >= threshold else "score_too_low"),
            "score": score,
            "threshold": threshold,
            "t_guard": t_guard,
            "p_on_sla": p_on,
            "p_miss_timeout": p_miss,
            "risk_cost": risk_cost,
            "pre_key": primary_key,
            "probe": probe,
        }

    def _token_count(self, text: str) -> int:
        if self.tokenizer is None:
            return max(1, len(text or "") // 4)
        try:
            return len(self.tokenizer.encode(text or "", add_special_tokens=False))
        except Exception:
            return max(1, len(text or "") // 4)

    def _post_features(self, task: Dict[str, Any]) -> Dict[str, Any]:
        messages = task.get("messages", [])
        overview = task.get("overview", {})
        req_type = overview.get("eval_request_type", "")
        message_count = len(messages)
        prompt_tokens = sum(self._token_count(m.get("prompt", "")) for m in messages)
        continuation_tokens = sum(self._token_count(m.get("eval_continuation", "")) for m in messages)
        max_gen_toks = 0
        for msg in messages:
            gen_kwargs = msg.get("eval_gen_kwargs") or {}
            max_gen_toks = max(max_gen_toks, int(gen_kwargs.get("max_gen_toks", 0) or 0))

        if req_type == "generate_until":
            bucket = "gen"
            bucket += "_m1" if message_count <= 1 else "_m2"
            bucket += "_short" if max_gen_toks <= 64 else "_mid" if max_gen_toks <= 256 else "_long"
            bucket += "_p_small" if prompt_tokens <= 512 else "_p_mid" if prompt_tokens <= 2048 else "_p_large"
        elif req_type == "loglikelihood":
            bucket = "ll"
            bucket += "_m1" if message_count <= 2 else "_m2"
            bucket += "_c_short" if continuation_tokens <= 64 else "_c_mid" if continuation_tokens <= 256 else "_c_long"
            bucket += "_p_small" if prompt_tokens <= 512 else "_p_mid" if prompt_tokens <= 2048 else "_p_large"
        else:
            bucket = "rolling"
            bucket += "_m1" if message_count <= 1 else "_m2"
            bucket += "_p_small" if prompt_tokens <= 1024 else "_p_mid" if prompt_tokens <= 4096 else "_p_large"
        return {
            "message_count": message_count,
            "prompt_tokens": prompt_tokens,
            "continuation_tokens": continuation_tokens,
            "max_gen_toks": max_gen_toks,
            "complexity_bucket": bucket,
        }

    def _default_post_time(self, overview: Dict[str, Any], post_features: Dict[str, Any]) -> float:
        req_type = overview.get("eval_request_type", "")
        msg_n = post_features["message_count"]
        prompt_tokens = post_features["prompt_tokens"]
        cont_tokens = post_features["continuation_tokens"]
        max_gen_toks = post_features["max_gen_toks"]
        if req_type == "loglikelihood":
            return 0.55 + 0.0008 * (prompt_tokens + cont_tokens) + 0.12 * msg_n
        if req_type == "loglikelihood_rolling":
            return 1.1 + 0.0010 * prompt_tokens + 0.18 * msg_n
        return 0.9 + 0.0005 * prompt_tokens + 0.0025 * max(16, max_gen_toks) * max(1, msg_n)

    def _postask_risk_cost(self, overview: Dict[str, Any], post_features: Dict[str, Any]) -> float:
        cost = self._risk_cost_overview(overview)
        cost *= 1.0 + 0.1 * max(0, post_features["message_count"] - 1)
        if post_features["prompt_tokens"] > 2048:
            cost *= 1.15
        if overview.get("eval_request_type") == "generate_until" and post_features["max_gen_toks"] > 256:
            cost *= 1.25
        return cost

    def post_ask_reprice(self, record: TaskRecord, state: StrategyState) -> Dict[str, Any]:
        overview = record.overview
        post_features = self._post_features(record.task)
        post_keys = self._post_keys(overview, post_features["complexity_bucket"])
        _, stats = self.stats.get_post(post_keys)
        default_time = self._default_post_time(overview, post_features)
        prior_on = self._prior_on_sla(overview)
        prior_miss = self._prior_miss_timeout(overview, state)
        p_on, p_miss, p75 = self._mix_with_stats(prior_on, prior_miss, stats)
        ewma = stats.ewma_latency_s if stats and stats.ewma_latency_s is not None else None
        t_guard = max(default_time, p75 or 0.0, ewma or 0.0, 0.35)
        t_guard *= self._latency_multiplier(state)
        p_on = clamp01(p_on * math.exp(-self.config.gamma_queue * min(state.backend_queue_factor, 4.0)))
        p_miss = clamp01(p_miss + self.config.delta_queue * min(state.backend_queue_factor, 4.0))
        reward = float(overview.get("target_reward", 0.0) or 0.0)
        post_risk_cost = self._postask_risk_cost(overview, post_features)
        backend_cost = min(state.backend_queue_factor, 4.0) * TYPE_RISK.get(overview.get("eval_request_type", ""), 2.0)
        penalty = 0.04 * post_risk_cost + 0.08 * state.queued_count + 0.10 * min(state.backend_queue_factor, 4.0) + 0.6 * state.recent_protocol_fail_rate
        score = (reward * p_on - self.config.negative_reward_multiplier * reward * p_miss) / max(t_guard, 0.25)
        score -= penalty

        if state.contest_remaining_s is not None and state.contest_remaining_s <= (t_guard + self.config.submit_buffer_s):
            score -= 1.0
            p_miss = max(p_miss, 0.45)

        sla_s = self.sla_seconds.get(overview.get("target_sla", "Bronze"), 6.0)
        time_to_sla = max(0.0, sla_s - (time.time() - record.ask_ts))
        urgency = 1.0 if time_to_sla <= 0 else min(1.0, 1.0 - time_to_sla / max(sla_s, 1e-3))
        priority = 1.0 * score + 1.8 * urgency - 0.25 * backend_cost + 0.15 * reward
        return {
            "post_key": post_keys[0],
            "score": score,
            "t_guard": t_guard,
            "p_on_sla": p_on,
            "p_miss_timeout": p_miss,
            "priority": priority,
            "risk_cost": post_risk_cost,
            "freeze_admission": p_miss >= 0.25 or state.queued_count >= self.config.max_queue_backlog,
        }

    def queue_priority(self, record: TaskRecord, now: float, state: StrategyState) -> float:
        sla_s = self.sla_seconds.get(record.overview.get("target_sla", "Bronze"), 6.0)
        elapsed = max(0.0, now - record.ask_ts)
        time_to_sla = max(0.0, sla_s - elapsed)
        urgency = 1.0 if time_to_sla <= 0 else min(1.0, 1.0 - time_to_sla / max(sla_s, 1e-3))
        backend_cost = min(state.backend_queue_factor, 4.0) * TYPE_RISK.get(record.overview.get("eval_request_type", ""), 2.0)
        return 1.0 * record.post_priority + 1.8 * urgency - 0.25 * backend_cost


class ContestClient:
    def __init__(self, args: argparse.Namespace):
        runtime_cfg = load_runtime_config()
        self.sla_seconds = build_sla_seconds(runtime_cfg)
        self.platform_url = args.platform_url.rstrip("/")
        self.inference_url = f"http://127.0.0.1:{args.contestant_port}"
        self.token = args.token
        self.team_name = args.team_name
        self.max_inflight = args.max_inflight
        self.query_interval = args.query_interval
        self.request_timeout = aiohttp.ClientTimeout(total=args.http_timeout)
        self.session: aiohttp.ClientSession | None = None
        self.backend_monitor: Optional[BackendStateMonitor] = None
        model_path = os.environ.get("MODEL_PATH") or runtime_cfg.get("model_path")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path) if model_path else None
        self.template_engine = TemplateEngine(self.tokenizer)
        duration_s = runtime_cfg.get("duration_s")
        self.contest_duration_s = float(duration_s) if duration_s else None
        execution_slots = max(1, min(self.max_inflight, int(os.environ.get("CLIENT_EXECUTION_SLOTS", "15"))))
        queue_cap = int(os.environ.get("CLIENT_MAX_QUEUE_BACKLOG", "15"))
        backend_poll_interval = float(os.environ.get("CLIENT_BACKEND_POLL_INTERVAL", "0.5"))
        self.stats = OnlineStats()
        self.strategy = StrategyEngine(
            StrategyConfig(
                admission_inventory_cap=self.max_inflight,
                execution_slots=execution_slots,
                max_queue_backlog=queue_cap,
                backend_poll_interval_s=backend_poll_interval,
            ),
            self.stats,
            self.tokenizer,
            self.contest_duration_s,
        )
        self.strategy.sla_seconds = self.sla_seconds
        self.execution_sem = asyncio.Semaphore(execution_slots)
        self.records: Dict[int, TaskRecord] = {}
        self.queue: List[int] = []
        self.background: set[asyncio.Task] = set()
        self.scheduler_task: asyncio.Task | None = None
        self.started_at = time.time()
        self.admission_frozen_until = 0.0

    async def start(self):
        connector = aiohttp.TCPConnector(limit=100, ttl_dns_cache=60)
        self.session = aiohttp.ClientSession(timeout=self.request_timeout, connector=connector)
        logger.info("Async HTTP Pool initialized. limit=100")
        await self.register()
        await self.wait_inference_ready()
        metrics_url = os.environ.get("CLIENT_BACKEND_METRICS_URL", f"{self.inference_url}/metrics")
        self.backend_monitor = BackendStateMonitor(
            self.session,
            metrics_url,
            self.strategy.config.backend_poll_interval_s,
        )
        await self.backend_monitor.start()
        self.scheduler_task = asyncio.create_task(self.scheduler_loop())
        logger.info(
            "System registered and inference ready. admission_cap=%s execution_slots=%s queue_cap=%s metrics=%s",
            self.strategy.config.admission_inventory_cap,
            self.strategy.config.execution_slots,
            self.strategy.config.max_queue_backlog,
            metrics_url,
        )
        await self.dispatch_loop()

    async def close(self):
        if self.scheduler_task is not None:
            self.scheduler_task.cancel()
            with contextlib.suppress(Exception):
                await self.scheduler_task
        if self.backend_monitor is not None:
            await self.backend_monitor.close()
        if self.background:
            await asyncio.gather(*self.background, return_exceptions=True)
        if self.session is not None:
            await self.session.close()
            logger.info("Async HTTP Pool safely closed.")

    def current_state(self) -> StrategyState:
        backend = self.backend_monitor.snapshot() if self.backend_monitor is not None else None
        return self.strategy.build_state(self.records, self.started_at, self.admission_frozen_until, backend)

    async def register(self):
        assert self.session is not None
        payload = {"name": self.team_name, "token": self.token}
        for _ in range(30):
            try:
                async with self.session.post(f"{self.platform_url}/register", json=payload) as resp:
                    data = await resp.json()
                    if resp.status == 200 and data.get("status") == "ok":
                        logger.info("Successfully registered team: %s", self.team_name)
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
            return await resp.json()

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

    async def submit_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        assert self.session is not None
        payload = {
            "user": {"name": self.team_name, "token": self.token},
            "msg": task,
        }
        async with self.session.post(f"{self.platform_url}/submit", json=payload) as resp:
            text = await resp.text()
            if resp.status != 200:
                raise RuntimeError(f"submit failed: {resp.status} {text}")
            try:
                return json.loads(text)
            except Exception:
                return {"status": "ok", "raw": text}

    async def dispatch_loop(self):
        logger.info("Task Dispatcher entering loop.")
        while not STOP:
            try:
                state = self.current_state()
                if self.strategy.stop_taking_new_tasks(state):
                    await asyncio.sleep(max(self.query_interval, 0.2))
                    continue
                overview = await self.query_task()
                if overview is None:
                    await asyncio.sleep(self.query_interval)
                    continue
                decision = self.strategy.pre_ask_decision(overview, state)
                if not decision.get("accept"):
                    logger.info(
                        "[SKIP] task=%s type=%s sla=%s reason=%s backend_q=%.2f",
                        overview.get("task_id"),
                        overview.get("eval_request_type"),
                        overview.get("target_sla"),
                        decision.get("reason"),
                        state.backend_queue_factor,
                    )
                    await asyncio.sleep(self.query_interval)
                    continue
                task = await self.ask_task(overview)
                if task is None:
                    await asyncio.sleep(self.query_interval)
                    continue
                record = TaskRecord(
                    task_id=int(overview["task_id"]),
                    overview=overview,
                    task=task,
                    pre_key=decision["pre_key"],
                    pre_score=float(decision["score"]),
                    pre_t_guard=float(decision["t_guard"]),
                    pre_p_on_sla=float(decision["p_on_sla"]),
                    pre_p_miss_timeout=float(decision["p_miss_timeout"]),
                    pre_risk_cost=float(decision["risk_cost"]),
                    query_ts=time.time(),
                    ask_ts=time.time(),
                    state="asked",
                )
                self.records[record.task_id] = record
                post = self.strategy.post_ask_reprice(record, self.current_state())
                record.post_key = post["post_key"]
                record.post_score = float(post["score"])
                record.post_t_guard = float(post["t_guard"])
                record.post_p_on_sla = float(post["p_on_sla"])
                record.post_p_miss_timeout = float(post["p_miss_timeout"])
                record.post_priority = float(post["priority"])
                record.post_risk_cost = float(post["risk_cost"])
                record.state = "queued"
                if post["freeze_admission"]:
                    self.admission_frozen_until = max(
                        self.admission_frozen_until,
                        time.time() + self.strategy.config.freeze_window_s,
                    )
                self.queue.append(record.task_id)
                logger.info(
                    "[ACCEPT] task=%s type=%s sla=%s pre=%.3f post=%.3f q=%s risk=%.2f probe=%s backend_q=%.2f",
                    record.task_id,
                    overview.get("eval_request_type"),
                    overview.get("target_sla"),
                    record.pre_score,
                    record.post_score,
                    len(self.queue),
                    record.post_risk_cost,
                    decision.get("probe", False),
                    self.current_state().backend_queue_factor,
                )
            except Exception as exc:
                logger.error("Dispatcher error: %s", exc)
                await asyncio.sleep(0.5)
            else:
                await asyncio.sleep(self.query_interval)

    async def scheduler_loop(self):
        while not STOP:
            if not self.queue:
                await asyncio.sleep(0.05)
                continue
            if self.execution_sem.locked():
                await asyncio.sleep(0.05)
                continue
            state = self.current_state()
            hard_cap = self.strategy.config.backend_waiting_hard_cap_factor * max(1, self.strategy.config.execution_slots)
            if state.backend_state_fresh and state.backend_waiting >= hard_cap:
                await asyncio.sleep(0.05)
                continue
            record = self.pick_next_record(state)
            if record is None:
                await asyncio.sleep(0.05)
                continue
            await self.execution_sem.acquire()
            task = asyncio.create_task(self.handle_task(record))
            self.background.add(task)
            task.add_done_callback(self.background.discard)

    def pick_next_record(self, state: StrategyState) -> Optional[TaskRecord]:
        if not self.queue:
            return None
        now = time.time()
        best_index = None
        best_priority = None
        for idx, task_id in enumerate(self.queue):
            record = self.records.get(task_id)
            if record is None or record.state != "queued":
                continue
            priority = self.strategy.queue_priority(record, now, state)
            if best_priority is None or priority > best_priority:
                best_priority = priority
                best_index = idx
        if best_index is None:
            return None
        task_id = self.queue.pop(best_index)
        return self.records.get(task_id)

    async def handle_task(self, record: TaskRecord):
        record.state = "executing"
        record.start_exec_ts = time.time()
        try:
            for msg in record.task.get("messages", []):
                await self.process_message(msg)
            record.empty_response = self.is_empty_submission(record.task)
        except Exception as exc:
            logger.error("Task-level failure for %s: %s", record.task_id, exc)
            record.protocol_failure = True
            for msg in record.task.get("messages", []):
                self.fill_failure(msg)
            record.empty_response = True
        finally:
            record.submit_ts = time.time()
            try:
                record.submit_result = await self.submit_task(record.task)
                record.submit_success = True
                record.state = "submitted"
                logger.info(
                    "[SUBMIT] task=%s judge=%s latency_ms=%s",
                    record.task_id,
                    record.submit_result.get("judge_status"),
                    record.submit_result.get("latency_ms"),
                )
            except Exception as exc:
                record.submit_success = False
                record.submit_result = {"status": "submit_failed", "error": str(exc)}
                record.state = "failed"
                logger.error("Submit failed for task %s: %s", record.task_id, exc)
            self.update_stats(record)
            self.execution_sem.release()

    def is_empty_submission(self, task: Dict[str, Any]) -> bool:
        for msg in task.get("messages", []):
            if msg.get("eval_request_type") == "generate_until":
                if normalize_text(msg.get("response")):
                    return False
            else:
                if msg.get("accuracy") not in (None, float(-1e30)):
                    return False
        return True

    def update_stats(self, record: TaskRecord) -> None:
        latency_s = (
            float(record.submit_result.get("latency_ms", 0.0)) / 1000.0
            if record.submit_result and "latency_ms" in record.submit_result
            else max(0.0, (record.submit_ts or time.time()) - record.ask_ts)
        )
        judge = (record.submit_result or {}).get("judge_status", "")
        on_sla = judge == "sla_ok"
        before_timeout = judge in {"sla_ok", "sla_timeout_but_submitted"}
        miss_timeout = judge == "absolute_timeout"
        submit_success = record.submit_success
        protocol_failure = record.protocol_failure
        empty_response = record.empty_response

        self.stats.update_pre(
            record.pre_key,
            latency_s=latency_s,
            on_sla=on_sla,
            before_timeout=before_timeout,
            miss_timeout=miss_timeout,
            submit_success=submit_success,
            protocol_failure=protocol_failure,
            empty_response=empty_response,
        )
        self.stats.update_pre(
            ("global",),
            latency_s=latency_s,
            on_sla=on_sla,
            before_timeout=before_timeout,
            miss_timeout=miss_timeout,
            submit_success=submit_success,
            protocol_failure=protocol_failure,
            empty_response=empty_response,
        )
        if record.post_key is not None:
            self.stats.update_post(
                record.post_key,
                latency_s=latency_s,
                on_sla=on_sla,
                before_timeout=before_timeout,
                miss_timeout=miss_timeout,
                submit_success=submit_success,
                protocol_failure=protocol_failure,
                empty_response=empty_response,
            )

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
        def safe_float(name: str, default: float) -> float:
            value = gen_kwargs.get(name, default)
            if value is None:
                return default
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        def safe_int(name: str, default: int) -> int:
            value = gen_kwargs.get(name, default)
            if value is None:
                return default
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        def safe_stop_list() -> List[str]:
            value = gen_kwargs.get("until", [])
            if value is None:
                return []
            if isinstance(value, str):
                return [value] if value else []
            if isinstance(value, (list, tuple)):
                stops: List[str] = []
                for item in value:
                    if item is None:
                        continue
                    try:
                        stop = str(item)
                    except Exception:
                        continue
                    if stop:
                        stops.append(stop)
                return stops
            return []

        def strip_trailing_stop(text: str, stops: List[str]) -> str:
            best_match: Optional[str] = None
            for stop in stops:
                if text.endswith(stop) and (best_match is None or len(stop) > len(best_match)):
                    best_match = stop
            if best_match is None:
                return text
            return text[: -len(best_match)]

        stop = safe_stop_list()

        payload = {
            "model": os.environ.get("MODEL_NAME", "Qwen3-32B"),
            "prompt": prompt,
            "max_tokens": safe_int("max_gen_toks", 256),
            "temperature": safe_float("temperature", 0.0),
            "top_p": safe_float("top_p", 1.0),
            "top_k": safe_int("top_k", -1),
            "repetition_penalty": safe_float("repetition_penalty", 1.0),
            "frequency_penalty": safe_float("frequency_penalty", 0.0),
            "presence_penalty": safe_float("presence_penalty", 0.0),
            "stop": stop,
        }
        async with self.session.post(f"{self.inference_url}/v1/completions", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"generate failed: {resp.status} {await resp.text()}")
            data = await resp.json()
            text = data["choices"][0]["text"]
            return strip_trailing_stop(text, stop)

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
    parser.add_argument("--max-inflight", type=int, default=15)
    parser.add_argument("--query-interval", type=float, default=0.05)
    parser.add_argument("--http-timeout", type=float, default=60.0)
    return parser.parse_args()


def _signal_handler(signum, _frame):
    global STOP
    STOP = True
    logger.warning("Received exit signal %s...", signal.Signals(signum).name)


async def main_async():
    args = make_args()
    client = ContestClient(args)
    try:
        await client.start()
    finally:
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

