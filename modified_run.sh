#!/bin/bash

# ==========================================
# 第一步：激活环境 (使用你在 setup.sh 里建好的环境)
# ==========================================
source /tmp/contestant_env/bin/activate

# ==========================================
# 第二步：注入系统级优化环境变量 (瞬间完成)
# ==========================================
# 针对 PCIe 互联的优化，防止 NCCL 卡死
export NCCL_IGNORE_DISABLED_P2P=1
export NCCL_P2P_DISABLE=1  # 如果主板 P2P 有 bug，这行能救命
# 优化 vLLM 在多卡间的调度
export VLLM_WORKER_MULTIPROC_METHOD=spawn 

# ==========================================
# 第三步：后台极速拉起推理引擎 (PP=4 策略)
# ==========================================
echo "Starting vLLM engine in background..."

python3 -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --port 8080 \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 4 \
    --enable-chunked-prefill \
    --max-model-len 16384 \
    --disable-log-requests &  # 结尾的 & 非常重要，让它在后台跑，不阻塞后续代码

# 记录引擎的进程号，如果后面出问题可以杀掉它
ENGINE_PID=$!

# ==========================================
# 第四步：探活 (最长等 50 秒，留 10 秒给客户端启动)
# ==========================================
echo "Waiting for vLLM to load weights and initialize..."
for i in {1..50}; do
    # 尝试访问 vLLM 的 health 接口
    if curl -s http://localhost:8080/health > /dev/null; then
        echo "vLLM Engine is ready!"
        break
    fi
    echo "Waiting... $i/50 seconds"
    sleep 1
done

# ==========================================
# 第五步：启动你们团队自己写的选手调度 Client
# ==========================================
echo "Starting Contestant Client..."
# CONTESTANT_PORT 和 PLATFORM_URL 都是官方传入的环境变量
python3 client_main.py \
    --platform-url $PLATFORM_URL \
    --contestant-port ${CONTESTANT_PORT:-9000} \
    --engine-url "http://localhost:8080"
