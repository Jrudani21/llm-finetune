"""Generate base and tuned answers with the same 4-bit model, adapter on/off.
Usage: python gen_hf.py --adapter lora_model --data held_out.jsonl --out answers.json
Greedy decoding, Qwen chat template (what the Ollama deployment used). Then:
python run_eval.py --base base --tuned tuned --data held_out.jsonl --answers answers.json"""
import argparse, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit")
ap.add_argument("--adapter", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-new", type=int, default=1024)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.base, padding_side="left")
m = AutoModelForCausalLM.from_pretrained(a.base, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))
m = PeftModel.from_pretrained(m, a.adapter).eval()
qs = [json.loads(l)["question"] for l in open(a.data, encoding="utf-8") if l.strip()]

def gen(batch):
    p = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) for q in batch]
    x = tok(p, return_tensors="pt", padding=True).to(0)
    with torch.no_grad():
        y = m.generate(**x, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
    return [tok.decode(r[x.input_ids.shape[1]:], skip_special_tokens=True) for r in y]

def run(tag):
    out = []
    for i in range(0, len(qs), a.batch):
        out += gen(qs[i:i + a.batch])
        print(tag, len(out), "/", len(qs), flush=True)
    return out

tuned = run("tuned")
json.dump({"tuned": tuned}, open(a.out + ".tuned", "w", encoding="utf-8"), indent=1)
with m.disable_adapter():
    base = run("base")
json.dump({"base": base, "tuned": tuned}, open(a.out, "w", encoding="utf-8"), indent=1)
print("done", len(qs))
