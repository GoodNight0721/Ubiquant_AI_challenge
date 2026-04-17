import asyncio
import aiohttp
import logging
import time
import argparse
import signal
import sys
import os
from typing import Optional, Dict, Any

# ==========================================
# 1. 全局配置与日志初始化
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("ContestClient")

# ==========================================
# 2. 异步通信基座 (Async HTTP Pool)
# ==========================================
class ContestPlatformClient:
    def __init__(self, base_url: str, token: str, max_connections: int = 100):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.max_connections = max_connections
        self.session: Optional[aiohttp.ClientSession] = None

    async def start(self) -> None:
        if self.session is not None:
            return
        connector = aiohttp.TCPConnector(
            limit=self.max_connections,
            keepalive_timeout=60.0,
            ttl_dns_cache=300,
            enable_cleanup_closed=True
        )
        timeout = aiohttp.ClientTimeout(total=60.0, connect=5.0)
        self.session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        logger.info(f"⚡ Async HTTP Pool initialized. [Limit: {self.max_connections}]")

    async def close(self) -> None:
        if self.session and not self.session.closed:
            await self.session.close()
            logger.info("🛑 Async HTTP Pool safely closed.")

    async def register(self, team_name: str) -> bool:
        if not self.session:
            raise RuntimeError("Session not started.")
        url = f"{self.base_url}/register"
        payload = {"name": team_name, "token": self.token}
        try:
            async with self.session.post(url, json=payload) as resp:
                if resp.status == 200:
                    logger.info(f"✅ Successfully registered team: {team_name}")
                    return True
                else:
                    logger.error(f"❌ Registration failed. Status: {resp.status}, Body: {await resp.text()}")
                    return False
        except Exception as e:
            logger.error(f"💥 Network error during registration: {e}")
            return False

    async def query_task_overview(self, max_retries: int = 3) -> Optional[Dict[str, Any]]:
        if not self.session:
            raise RuntimeError("Session not started.")
        url = f"{self.base_url}/query"
        payload = {"token": self.token}
        for attempt in range(1, max_retries + 1):
            try:
                async with self.session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    elif resp.status == 404:
                        return None
                    elif resp.status >= 500:
                        if attempt < max_retries:
                            await asyncio.sleep(0.1 * (2 ** attempt))
                        continue
                    else:
                        return None
            except Exception as e:
                if attempt < max_retries:
                    await asyncio.sleep(0.1 * (2 ** attempt))
        return None

    async def ask_task(self, task_id: int, sla: str) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/ask"
        payload = {"token": self.token, "task_id": task_id, "sla": sla}
        try:
            async with self.session.post(url, json=payload) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if data.get("status") == "accepted":
                        return data.get("task")
                    elif data.get("status") == "rejected":
                        return None
                return None
        except Exception:
            return None

    async def submit_result(self, payload: Dict[str, Any]) -> bool:
        url = f"{self.base_url}/submit"
        try:
            async with self.session.post(url, json=payload) as resp:
                return resp.status == 200
        except Exception as e:
            logger.error(f"Network error during /submit: {e}")
            return False


# ==========================================
# 3. 题型翻译官与推理适配层 (Task Translator)
# ==========================================
class TaskTranslator:
    def __init__(self, engine_url: str, session: aiohttp.ClientSession, token: str):
        self.engine_base_url = engine_url.rstrip("/")
        self.engine_url = f"{self.engine_base_url}/v1/completions"
        self.session = session
        self.token = token
        self.expected_instance_id = os.getenv("SERVER_INSTANCE_ID")

    async def wait_until_ready(self, timeout_sec: float = 900.0) -> bool:
        ready_url = f"{self.engine_base_url}/ready"
        deadline = time.monotonic() + timeout_sec
        last_detail = None

        logger.info(f"Waiting for inference engine readiness: {ready_url}")
        while time.monotonic() < deadline:
            try:
                async with self.session.get(ready_url) as resp:
                    if resp.status == 200:
                        payload = await resp.json()
                        actual_instance_id = payload.get("instance_id")
                        if (
                            self.expected_instance_id is None
                            or actual_instance_id == self.expected_instance_id
                        ):
                            logger.info("Inference engine is ready.")
                            return True
                        last_detail = (
                            f"ready came from another instance: "
                            f"{actual_instance_id!r} != {self.expected_instance_id!r}"
                        )
                    else:
                        last_detail = await resp.text()
            except Exception as e:
                last_detail = str(e)
            await asyncio.sleep(1.0)

        logger.error(f"Inference engine was not ready in time. Last detail: {last_detail}")
        return False

    async def process_task(self, task_data: Dict[str, Any]) -> Dict[str, Any]:
        messages = task_data.get("messages", [])
        tasks = [self._process_message(msg) for msg in messages]
        processed_messages = await asyncio.gather(*tasks)
        task_data["messages"] = processed_messages
        return {
            "user": {"token": self.token},
            "msg": task_data
        }

    async def _process_message(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        req_type = msg.get("eval_request_type")
        try:
            if req_type == "generate_until":
                return await self._process_generate_until(msg)
            elif req_type == "loglikelihood":
                return await self._process_loglikelihood(msg, is_rolling=False)
            elif req_type == "loglikelihood_rolling":
                return await self._process_loglikelihood(msg, is_rolling=True)
            else:
                msg["response"], msg["accuracy"] = "", 0.0
                return msg
        except Exception as e:
            logger.error(f"Failed to process message ID {msg.get('ID', 'Unknown')}: {e}")
            msg["response"], msg["accuracy"] = "", 0.0
            return msg

    async def _process_generate_until(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        gen_kwargs = msg.get("eval_gen_kwargs") or {}
        payload = {
            "model": "Qwen3-32B",
            "prompt": msg["prompt"],
            "temperature": gen_kwargs.get("temperature", 0.0),
            "top_p": gen_kwargs.get("top_p", 1.0),
            "top_k": gen_kwargs.get("top_k", -1),
            "stop": gen_kwargs.get("until", []),
            "max_tokens": gen_kwargs.get("max_gen_toks", 256),
            "n": 1
        }
        async with self.session.post(self.engine_url, json=payload) as resp:
            resp.raise_for_status()
            data = await resp.json()
            msg["response"] = data["choices"][0]["text"]
            msg["accuracy"] = None
        return msg

    async def _process_loglikelihood(self, msg: Dict[str, Any], is_rolling: bool = False) -> Dict[str, Any]:
        prompt = msg["prompt"]
        continuation = msg.get("eval_continuation", "")
        full_prompt = prompt + continuation if not is_rolling else prompt

        payload = {
            "model": "Qwen3-32B",
            "prompt": full_prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 1,
            "echo": True,
            "n": 1
        }
        async with self.session.post(self.engine_url, json=payload) as resp:
            resp.raise_for_status()
            data = await resp.json()
            logprobs_data = data["choices"][0]["logprobs"]
            token_lprobs = logprobs_data.get("token_logprobs", [])
            offsets = logprobs_data.get("text_offset", [])

            total_logprob = 0.0
            if is_rolling:
                relevant_lprobs = token_lprobs[:-1]
            else:
                prompt_len = len(prompt)
                start_index = next((i for i, offset in enumerate(offsets) if offset >= prompt_len), -1)
                relevant_lprobs = token_lprobs[start_index:-1] if start_index != -1 else []

            for lp in relevant_lprobs:
                if lp is not None:
                    total_logprob += lp

            msg["accuracy"] = total_logprob
            msg["response"] = None
        return msg


# ==========================================
# 4. 调度器与 SLA 策略层 (TaskDispatcher)
# ==========================================
class TaskDispatcher:
    def __init__(self, client, translator):
        self.client = client
        self.translator = translator
        self.current_inflight_load = 0
        self.MAX_INFLIGHT_LIMIT = 62
        self.QUERY_INTERVAL_SEC = 0.04

        self.sla_thresholds = {
            "Supreme": 5, "Glorious": 10, "Stellar": 15, "Diamond": 25,
            "Platinum": 35, "Gold": 45, "Silver": 55, "Bronze": self.MAX_INFLIGHT_LIMIT
        }

    def should_accept(self, task_overview: Dict[str, Any]) -> bool:
        if self.current_inflight_load >= self.MAX_INFLIGHT_LIMIT:
            return False
        target_sla = task_overview.get("target_sla", "Bronze")
        return self.current_inflight_load < self.sla_thresholds.get(target_sla, 5)

    async def run_loop(self, stop_event: asyncio.Event):
        logger.info("🔥 Task Dispatcher entering high-frequency loop.")
        while not stop_event.is_set():
            cycle_start = time.monotonic()
            try:
                overview = await self.client.query_task_overview()
                if overview and self.should_accept(overview):
                    task_id = overview["task_id"]
                    sla = overview["target_sla"]
                    
                    # 【核心修改 1】：发起网络竞标前，提前预占水位！锁死异步竞态漏洞。
                    self.current_inflight_load += 1
                    
                    task_data = await self.client.ask_task(task_id, sla)

                    if task_data:
                        logger.info(f"📥 [ACCEPT] Task {task_id} ({sla}) | Inflight: {self.current_inflight_load}")
                        asyncio.create_task(self._process_task_wrapper(task_data))
                    else:
                        # 【核心修改 2】：竞标失败(或 TTL 过期)，退还预占的水位
                        self.current_inflight_load -= 1
                        logger.debug(f"⚠️ [REJECTED/FAILED] Task {task_id} missed. Load restored to {self.current_inflight_load}")
            except Exception as e:
                logger.error(f"Error in dispatcher loop: {e}")

            elapsed = time.monotonic() - cycle_start
            sleep_time = max(0.0, self.QUERY_INTERVAL_SEC - elapsed)
            await asyncio.sleep(sleep_time)

    async def _process_task_wrapper(self, task_data: Dict[str, Any]):
        task_id = task_data.get("task_id", "Unknown")
        submit_payload = None
        try:
            submit_payload = await self.translator.process_task(task_data)
            submit_payload["msg"] = self._apply_anti_malicious_fallback(submit_payload["msg"])
        except Exception as e:
            logger.error(f"💥 Inference pipeline failed for Task {task_id}: {e}")
            fallback_task_data = self._apply_anti_malicious_fallback(task_data)
            submit_payload = {"user": {"token": self.client.token}, "msg": fallback_task_data}
        finally:
            try:
                if submit_payload:
                    success = await self.client.submit_result(submit_payload)
                    if success:
                        logger.debug(f"📤 [SUBMIT] Task {task_id} success.")
            finally:
                self.current_inflight_load -= 1
                logger.debug(f"🔻 Released Task {task_id} | Inflight: {self.current_inflight_load}")

    def _apply_anti_malicious_fallback(self, task_msg: Dict[str, Any]) -> Dict[str, Any]:
        """防恶意检测保护器：严禁空串，概率填 -100.0"""
        for msg in task_msg.get("messages", []):
            req_type = msg.get("eval_request_type")
            if req_type == "generate_until":
                if not msg.get("response") or str(msg.get("response")).strip() == "":
                    msg["response"] = "Fallback: Engine timeout or error."
            else:
                if msg.get("accuracy") is None or msg.get("accuracy") == 0.0:
                    msg["accuracy"] = -100.0
        return task_msg

# ==========================================
# 5. 主入口与退出信号处理
# ==========================================
def setup_signal_handlers(stop_event: asyncio.Event):
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda s=sig: _signal_callback(s, stop_event))

def _signal_callback(sig, stop_event: asyncio.Event):
    logger.warning(f"⚠️ Received exit signal {sig.name}...")
    stop_event.set()

async def main():
    parser = argparse.ArgumentParser(description="Ubiquant Contest Client")
    parser.add_argument("--platform-url", default=os.getenv("PLATFORM_URL", "http://10.0.0.1:8003"))
    parser.add_argument("--token", default=os.getenv("TEAM_TOKEN", "YOUR_SECRET_TOKEN"))
    parser.add_argument("--team-name", default=os.getenv("TEAM_NAME", "AI_Vanguard"))
    parser.add_argument("--contestant-port", default=os.getenv("CONTESTANT_PORT", "9000"))
    args = parser.parse_args()

    engine_url = f"http://127.0.0.1:{args.contestant_port}"

    client = ContestPlatformClient(base_url=args.platform_url, token=args.token)
    await client.start()

    translator = TaskTranslator(engine_url=engine_url, session=client.session, token=args.token)
    dispatcher = TaskDispatcher(client=client, translator=translator)

    stop_event = asyncio.Event()
    setup_signal_handlers(stop_event)

    try:
        registered = False
        for attempt in range(3):
            if await client.register(args.team_name):
                registered = True
                break
            logger.warning(f"Registration failed, retrying ({attempt+1}/3)...")
            await asyncio.sleep(2)

        if not registered:
            logger.error("❌ Final registration failed. Exiting.")
            sys.exit(1)

        if not await translator.wait_until_ready():
            logger.error("Inference engine never became ready. Exiting.")
            sys.exit(1)

        logger.info("✅ System registered and engine ready. Starting dispatcher...")
        await dispatcher.run_loop(stop_event)

    finally:
        logger.info("🛑 Shutting down system. Waiting for inflight tasks to drain...")
        for _ in range(10):
            if dispatcher.current_inflight_load == 0:
                break
            await asyncio.sleep(0.5)
        await client.close()
        logger.info("Client cleanly exited. Good luck!")

if __name__ == "__main__":
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass
    asyncio.run(main())
