from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_PATH = r"C:\Users\Administrator\Qwen3-32B"

app = Flask(__name__)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)

@app.route("/v1/models", methods=["GET"])
def models():
    return jsonify({
        "object": "list",
        "data": [
            {"id": "Qwen3-32B", "object": "model"}
        ]
    })

@app.route("/v1/completions", methods=["POST"])
def completions():
    data = request.get_json(force=True)
    prompt = data.get("prompt", "")
    max_tokens = int(data.get("max_tokens", 64))
    temperature = float(data.get("temperature", 0.0))

    print(f"[REQ] prompt_len={len(prompt)}, max_tokens={max_tokens}, temperature={temperature}", flush=True)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    print("[REQ] tokenized", flush=True)

    do_sample = temperature > 0

    gen_kwargs = {
        "max_new_tokens": max_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    print("[REQ] generating...", flush=True)
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)
    print("[REQ] generation finished", flush=True)

    input_len = inputs["input_ids"].shape[1]
    text = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

    print(f"[REQ] response_len={len(text)}", flush=True)

    return jsonify({
        "id": "cmpl-local",
        "object": "text_completion",
        "choices": [
            {
                "index": 0,
                "text": text,
                "finish_reason": "stop"
            }
        ]
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)