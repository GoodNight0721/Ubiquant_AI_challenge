import argparse
import asyncio
import json
import logging
import math
import os
import signal
from typing import Any, Dict, List, Optional

import aiohttp
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ContestClient")

STOP = False


def normalize_text(text: Optional[str]) -> str:
    return " ".join((text or "").strip().split())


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

    async def start(self):
        connector = aiohttp.TCPConnector(limit=100, ttl_dns_cache=60)
        self.session = aiohttp.ClientSession(timeout=self.request_timeout, connector=connector)
        logger.info("⚡ Async HTTP Pool initialized. [Limit: 100]")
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
                task = await self.ask_task(overview)
                if task is None:
                    self.sem.release()
                    await asyncio.sleep(self.query_interval)
                    continue
                logger.info("📥 [ACCEPT] Task %s (%s)", overview.get("task_id"), overview.get("target_sla"))
                t = asyncio.create_task(self.handle_task(task))
                background.add(t)
                t.add_done_callback(background.discard)
            except Exception as exc:
                logger.error("Dispatcher error: %s", exc)
                self.sem.release()
                await asyncio.sleep(0.5)

        if background:
            await asyncio.gather(*background, return_exceptions=True)

    async def handle_task(self, task: Dict[str, Any]):
        try:
            for msg in task.get("messages", []):
                await self.process_message(msg)
        except Exception as exc:
            logger.error("Task-level failure for %s: %s", task.get("overview", {}).get("task_id"), exc)
            for msg in task.get("messages", []):
                self.fill_failure(msg)
        finally:
            try:
                await self.submit_task(task)
                logger.info("📤 [SUBMIT] Task %s", task.get("overview", {}).get("task_id"))
            except Exception as exc:
                logger.error("Submit failed for task %s: %s", task.get("overview", {}).get("task_id"), exc)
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

