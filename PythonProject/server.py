

import argparse
import asyncio
import logging
import sys
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.sampling_params import SamplingParams

# ==========================================
# 1. 全局配置与日志初始化
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("VLLM-Server")

engine: AsyncLLMEngine | None = None
parsed_args: argparse.Namespace | None = None

# ==========================================
# 2. Pydantic 请求模型 (严格对齐 OpenAI)
# ==========================================
class CompletionRequest(BaseModel):
    model: str = "Qwen3-32B"
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    stop: Optional[List[str]] = None
    logprobs: Optional[int] = None
    echo: bool = False
    n: int = 1

# ==========================================
# 3. 异步引擎加载逻辑 (防 60s 强杀 & 硬件压榨)
# ==========================================
async def initialize_engine(args: argparse.Namespace):
    global engine
    try:
        logger.info(f"⏳ Background Engine Initialization Started...")

        # 融合 PCIe 极限压榨与防超时配置
        engine_args = AsyncEngineArgs(
            model=args.model_path,
            tensor_parallel_size=1,
            pipeline_parallel_size=args.pipeline_parallel_size,
            gpu_memory_utilization=0.92, # 为 5090 预留 8% 安全缓冲
            enable_chunked_prefill=args.enable_chunked_prefill,
            enforce_eager=True,          # 【生死攸关】禁用 CUDA Graph 编译，极大缩短启动时间
            disable_log_requests=True,
            trust_remote_code=True,

            # 物理漏斗配置
            max_model_len=4096,          # 限制上下文长度，防 OOM
            max_num_seqs=32,             # 压制并发，防 TTFT 爆炸
            max_num_batched_tokens=4096  # 保持推理流平滑
        )

        engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info("🔥 vLLM Engine is now FULLY LOADED and READY.")

    except Exception as e:
        logger.error(f"💥 Failed to initialize vLLM engine: {e}", exc_info=True)
        # 引擎加载失败，退出进程
        sys.exit(1)

# ==========================================
# 4. FastAPI 生命周期与探活路由
# ==========================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 后台异步加载模型，不阻塞主进程
    if parsed_args:
        asyncio.create_task(initialize_engine(parsed_args))
    yield
    logger.info("🛑 Shutting down server...")

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health_check():
    """生存优先：平台 run.sh 的探活接口"""
    return {"status": "healthy"}

# ==========================================
# 5. 标准 OpenAI 推理接口实现
# ==========================================
@app.post("/v1/completions")
async def create_completion(request: CompletionRequest, raw_request: Request):
    """承接 client.py 的 generate_until 和 loglikelihood 任务"""
    # 状态拦截：保护加载期的主线程
    if engine is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Engine is still loading, please wait."}
        )

    request_id = f"cmpl-{uuid.uuid4().hex}"

    try:
        # 黑科技处理：请求对数概率且 echo=True 时，开启 prompt_logprobs
        prompt_logprobs = request.logprobs if request.echo and request.logprobs else None

        sampling_params = SamplingParams(
            n=request.n,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop=request.stop,
            max_tokens=request.max_tokens,
            logprobs=request.logprobs,
            prompt_logprobs=prompt_logprobs
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        results_generator = engine.generate(request.prompt, sampling_params, request_id)
        final_output = None

        async for request_output in results_generator:
            if await raw_request.is_disconnected():
                logger.warning(f"⚠️ Client disconnected. Aborting request: {request_id}")
                await engine.abort(request_id)
                return JSONResponse(status_code=499, content={"error": "Client Closed Request"})
            final_output = request_output

        if final_output is None:
            raise RuntimeError("Engine returned no output.")

        # ==========================================
        # 结果封装与概率处理 (核心)
        # ==========================================
        choices = []
        for output in final_output.outputs:
            choice_data = {
                "text": output.text,
                "index": output.index,
                "finish_reason": output.finish_reason,
                "logprobs": None
            }

            if request.logprobs is not None:
                token_logprobs_list = []
                text_offset_list = []
                tokens_list = []

                # 1. 拼接 prompt 的 logprobs
                if request.echo and final_output.prompt_logprobs is not None:
                    current_offset = 0
                    for prompt_token_id, logprob_dict in zip(final_output.prompt_token_ids, final_output.prompt_logprobs):
                        if logprob_dict is None:
                            token_logprobs_list.append(None)
                            text_offset_list.append(current_offset)
                            tokens_list.append("")
                        else:
                            token_info = logprob_dict.get(prompt_token_id)
                            if token_info:
                                token_logprobs_list.append(token_info.logprob)
                                tokens_list.append(token_info.decoded_token)
                                text_offset_list.append(current_offset)
                                current_offset += len(token_info.decoded_token)
                            else:
                                token_logprobs_list.append(None)
                                text_offset_list.append(current_offset)
                                tokens_list.append("")

                # 2. 拼接生成部分的 logprobs
                if output.logprobs is not None:
                    current_offset = len(request.prompt) if request.echo else 0
                    for token_id, logprob_dict in zip(output.token_ids, output.logprobs):
                        token_info = logprob_dict.get(token_id)
                        if token_info:
                            token_logprobs_list.append(token_info.logprob)
                            tokens_list.append(token_info.decoded_token)
                            text_offset_list.append(current_offset)
                            current_offset += len(token_info.decoded_token)
                        else:
                            token_logprobs_list.append(None)
                            text_offset_list.append(current_offset)
                            tokens_list.append("")

                choice_data["logprobs"] = {
                    "tokens": tokens_list,
                    "token_logprobs": token_logprobs_list,
                    "text_offset": text_offset_list
                }

            choices.append(choice_data)

        response_data = {
            "id": request_id,
            "object": "text_completion",
            "model": request.model,
            "choices": choices
        }

        if request.echo:
            for c in response_data["choices"]:
                c["text"] = request.prompt + c["text"]

        return response_data

    except Exception as e:
        logger.error(f"💥 Inference error for request {request_id}: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal Engine Error", "details": str(e)}
        )

# ==========================================
# 6. CLI 解析入口
# ==========================================
def main():
    global parsed_args
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pipeline-parallel-size", type=int, default=4)
    parser.add_argument("--enable-chunked-prefill", action="store_true")

    parsed_args = parser.parse_args()
    logger.info(f"🚀 Booting Server on port {parsed_args.port}...")

    # Uvicorn 绑定本机，屏蔽刷屏日志
    uvicorn.run(app, host="127.0.0.1", port=parsed_args.port, log_level="warning")

if __name__ == "__main__":
    main()
