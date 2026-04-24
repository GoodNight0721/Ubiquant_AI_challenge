#!/usr/bin/env python3
import os, json, time, asyncio, httpx

PLATFORM_URL = os.environ.get(
    "PLATFORM_URL",
    "http://generalsvc-warmup-v1.t-competition-admin.svc.cluster.local:8003",
).rstrip("/")

TEAM_NAME = os.environ.get("TEAM_NAME", "啊对对对队")
TEAM_TOKEN = os.environ["TEAM_TOKEN"]

OUT_DIR = os.environ.get("OUT_DIR", "sim_benchmark")
POOL_PATH = os.path.join(OUT_DIR, "official_task_pool.jsonl")
STREAM_PATH = os.path.join(OUT_DIR, "official_stream.jsonl")

DURATION_S = int(os.environ.get("DURATION_S", "21600"))
QUERY_INTERVAL = 1.0 / 32.0
MAX_CONCURRENT_ASKS = 64
BID_SLA = float(os.environ.get("BID_SLA", "0.1"))

seen = set()
saved = 0
query_count = 0 # 记录雷达扫描次数

def load_seen(path):
    global seen
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                tid = row.get("overview", {}).get("task_id")
                if tid is not None:
                    seen.add(tid)
            except Exception:
                pass

def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

async def ask_task(client, task_id, overview, sem):
    global saved
    async with sem:
        try:
            target_sla = overview.get("target_sla")
            if isinstance(target_sla, list) and len(target_sla) > 0:
                best_sla = float(min(target_sla))
            else:
                best_sla = BID_SLA

            ar = await client.post(
                f"{PLATFORM_URL}/ask",
                json={"token": TEAM_TOKEN, "task_id": task_id, "sla": best_sla}
            )

            if ar.status_code != 200:
                return

            data = ar.json()
            if data.get("status") != "accepted":
                print(f"\n[抢单失败] 被别人秒了或SLA不够! task_id={task_id}")
                return

            task = data["task"]
            pool_row = {
                "overview": task.get("overview", overview),
                "messages": task.get("messages", []),
            }
            pool_row["overview"].update(overview)

            append_jsonl(POOL_PATH, pool_row)
            append_jsonl(STREAM_PATH, pool_row["overview"])

            saved += 1
            print(f"\n[进货成功!] new={saved} task_id={task_id} 中标SLA={best_sla}s")

        except Exception:
            pass

async def main_loop():
    global query_count
    os.makedirs(OUT_DIR, exist_ok=True)
    load_seen(POOL_PATH)
    start_time = time.time()

    print(f"[info] platform={PLATFORM_URL}")
    print(f"[info] loaded seen={len(seen)}")

    sem = asyncio.Semaphore(MAX_CONCURRENT_ASKS)
    limits = httpx.Limits(max_connections=150, max_keepalive_connections=50)

    async with httpx.AsyncClient(timeout=10.0, limits=limits) as client:
        r = await client.post(f"{PLATFORM_URL}/register", json={"name": TEAM_NAME, "token": TEAM_TOKEN})
        print(f"[register] {r.status_code} {r.text[:100]}")

        tasks = set()

        while time.time() - start_time < DURATION_S:
            loop_start = time.time()

            try:
                qr = await client.post(f"{PLATFORM_URL}/query", json={"token": TEAM_TOKEN})
                query_count += 1

                # ------ 新增心跳与调试监控 ------
                if qr.status_code == 404:
                    # 404代表官方当前没发新题，每扫100次在屏幕打印一个点，证明自己活着
                    if query_count % 100 == 0:
                        print(".", end="", flush=True)
                elif qr.status_code == 429:
                    print("\n[警告] 请求太快被官方限流了 (Rate Limit)！")
                    await asyncio.sleep(1.0) # 被限流就睡1秒
                elif qr.status_code == 200:
                    overview = qr.json()
                    task_id = overview.get("task_id")

                    if task_id and task_id not in seen:
                        seen.add(task_id)
                        t = asyncio.create_task(ask_task(client, task_id, overview, sem))
                        tasks.add(t)
                        t.add_done_callback(tasks.discard)
                else:
                    # 其他未知错误
                    print(f"\n[状态] Query返回码: {qr.status_code}")
                # -------------------------------

            except Exception as e:
                pass

            elapsed = time.time() - loop_start
            sleep_time = QUERY_INTERVAL - elapsed
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
            else:
                await asyncio.sleep(0.001)

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

if __name__ == "__main__":
    try:
        asyncio.run(main_loop())
    except KeyboardInterrupt:
        print("\n[stop] interrupted")
    print(f"[done] total_seen={len(seen)}, new_saved={saved}")
