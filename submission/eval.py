import json, re, sys, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftConfig, PeftModel

BASE = "Qwen/Qwen3-4B-Instruct-2507"
TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

adapter_path = sys.argv[1] if len(sys.argv) > 1 else None

with open(Path(__file__).resolve().parent / "test" / "eval_test.jsonl") as f:
    rows = [json.loads(line) for line in f][:100]
if not rows:
    raise SystemExit("eval_test.jsonl is empty - run prep.py first.")

base_model = PeftConfig.from_pretrained(adapter_path).base_model_name_or_path if adapter_path else BASE
tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="auto")
if adapter_path:
    model = PeftModel.from_pretrained(model, adapter_path)
model.eval()


def parse_names(text):
    bodies = TOOL_RE.findall(text) or [text]
    return [json.loads(body)["name"] for body in bodies]


clean = valid_json = exact_tool = 0

for i, r in enumerate(rows, 1):
    print(f"eval {i}/{len(rows)}", flush=True)
    text = tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    pred = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    clean += bool(TOOL_RE.search(pred)) and not TOOL_RE.sub("", pred).strip()
    try:
        names = parse_names(pred)
    except (json.JSONDecodeError, KeyError, TypeError):
        continue
    valid_json += 1
    exact_tool += names == parse_names(r["expected"])

n = len(rows)
print(f"Checkpoint: {adapter_path or 'BASE'}")
print(f"Clean Format (tool calls only): {clean}/{n} ({clean / n:.1%})")
print(f"Strict JSON Parse Rate:         {valid_json}/{n} ({valid_json / n:.1%})")
print(f"Tool Name Exact Match:          {exact_tool}/{n} ({exact_tool / n:.1%})")
