import argparse
import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.sampling_params import SamplingParams


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("VLLM-Server")

engine: AsyncLLMEngine | None = None
parsed_args: argparse.Namespace | None = None
engine_init_error: str | None = None
server_instance_id = os.getenv("SERVER_INSTANCE_ID", "unknown")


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


async def initialize_engine(args: argparse.Namespace):
    global engine, engine_init_error
    try:
        logger.info(
            "Background engine initialization started. instance_id=%s backend=%s tp=%s pp=%s gpu_memory_utilization=%s chunked_prefill=%s",
            server_instance_id,
            args.attention_backend,
            args.tensor_parallel_size,
            1,
            args.gpu_memory_utilization,
            args.enable_chunked_prefill,
        )

        engine_args = AsyncEngineArgs(
            model=args.model_path,
            tensor_parallel_size=args.tensor_parallel_size,
            pipeline_parallel_size=1,
            attention_backend=args.attention_backend,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_chunked_prefill=args.enable_chunked_prefill,
            enforce_eager=True,
            trust_remote_code=True,
            max_model_len=4096,
            max_num_seqs=32,
            max_num_batched_tokens=4096,
            disable_custom_all_reduce=True,
        )

        engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info("vLLM Engine is now FULLY LOADED and READY.")

    except Exception as exc:
        engine_init_error = str(exc)
        logger.error("Failed to initialize vLLM engine: %s", exc, exc_info=True)
        return


@asynccontextmanager
async def lifespan(_: FastAPI):
    if parsed_args:
        asyncio.create_task(initialize_engine(parsed_args))
    yield
    logger.info("Shutting down server...")


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "instance_id": server_instance_id}


@app.get("/ready")
async def ready_check():
    if engine_init_error is not None:
        raise HTTPException(status_code=503, detail=engine_init_error)
    if engine is None:
        raise HTTPException(status_code=503, detail="engine not ready")
    return {"status": "ready", "instance_id": server_instance_id}


@app.post("/v1/completions")
async def create_completion(request: CompletionRequest, raw_request: Request):
    if engine_init_error is not None:
        return JSONResponse(
            status_code=503,
            content={"error": engine_init_error},
        )

    if engine is None:
        return JSONResponse(
            status_code=503,
            content={"error": "Engine is still loading, please wait."},
        )

    request_id = f"cmpl-{uuid.uuid4().hex}"

    try:
        prompt_logprobs = request.logprobs if request.echo and request.logprobs else None

        sampling_params = SamplingParams(
            n=request.n,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop=request.stop,
            max_tokens=request.max_tokens,
            logprobs=request.logprobs,
            prompt_logprobs=prompt_logprobs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        results_generator = engine.generate(request.prompt, sampling_params, request_id)
        final_output = None

        async for request_output in results_generator:
            if await raw_request.is_disconnected():
                logger.warning("Client disconnected. Aborting request: %s", request_id)
                await engine.abort(request_id)
                return JSONResponse(status_code=499, content={"error": "Client Closed Request"})
            final_output = request_output

        if final_output is None:
            raise RuntimeError("Engine returned no output.")

        choices = []
        for output in final_output.outputs:
            choice_data = {
                "text": output.text,
                "index": output.index,
                "finish_reason": output.finish_reason,
                "logprobs": None,
            }

            if request.logprobs is not None:
                token_logprobs_list = []
                text_offset_list = []
                tokens_list = []

                if request.echo and final_output.prompt_logprobs is not None:
                    current_offset = 0
                    for prompt_token_id, logprob_dict in zip(
                        final_output.prompt_token_ids,
                        final_output.prompt_logprobs,
                    ):
                        if logprob_dict is None:
                            token_logprobs_list.append(None)
                            text_offset_list.append(current_offset)
                            tokens_list.append("")
                            continue

                        token_info = logprob_dict.get(prompt_token_id)
                        if token_info is None:
                            token_logprobs_list.append(None)
                            text_offset_list.append(current_offset)
                            tokens_list.append("")
                            continue

                        token_logprobs_list.append(token_info.logprob)
                        tokens_list.append(token_info.decoded_token)
                        text_offset_list.append(current_offset)
                        current_offset += len(token_info.decoded_token)

                if output.logprobs is not None:
                    current_offset = len(request.prompt) if request.echo else 0
                    for token_id, logprob_dict in zip(output.token_ids, output.logprobs):
                        token_info = logprob_dict.get(token_id)
                        if token_info is None:
                            token_logprobs_list.append(None)
                            text_offset_list.append(current_offset)
                            tokens_list.append("")
                            continue

                        token_logprobs_list.append(token_info.logprob)
                        tokens_list.append(token_info.decoded_token)
                        text_offset_list.append(current_offset)
                        current_offset += len(token_info.decoded_token)

                choice_data["logprobs"] = {
                    "tokens": tokens_list,
                    "token_logprobs": token_logprobs_list,
                    "text_offset": text_offset_list,
                }

            choices.append(choice_data)

        response_data = {
            "id": request_id,
            "object": "text_completion",
            "model": request.model,
            "choices": choices,
        }

        if request.echo:
            for choice in response_data["choices"]:
                choice["text"] = request.prompt + choice["text"]

        return response_data

    except Exception as exc:
        logger.error("Inference error for request %s: %s", request_id, exc, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal Engine Error", "details": str(exc)},
        )


def main():
    global parsed_args
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument(
        "--attention-backend",
        type=str,
        default=os.getenv("ATTENTION_BACKEND", os.getenv("VLLM_ATTENTION_BACKEND", "TRITON_ATTN")),
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--enable-chunked-prefill", action="store_true")

    parsed_args = parser.parse_args()
    logger.info("Booting Server on port %s...", parsed_args.port)

    uvicorn.run(app, host="127.0.0.1", port=parsed_args.port, log_level="warning")


if __name__ == "__main__":
    main()
