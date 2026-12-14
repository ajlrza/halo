import ast, json, random, re
from pathlib import Path
from datasets import load_dataset

random.seed(42)
ROOT = Path(__file__).resolve().parent
N_EVAL, N_SMPO = 150, 400
TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


class JsonNames(ast.NodeTransformer):
    """Let literal_eval read dicts that mix single quotes with true/false/null."""
    def visit_Name(self, node):
        values = {"true": True, "false": False, "null": None}
        return ast.Constant(values[node.id]) if node.id in values else node


def normalize_tool_calls(text):
    """Rewrite every tool call as strict JSON. Returns None if there is no usable call."""
    calls = []
    for body in TOOL_RE.findall(text):
        body = body.strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            try:
                tree = JsonNames().visit(ast.parse(body, mode="eval"))
                obj = ast.literal_eval(tree)  # Python-style single quotes
            except (ValueError, SyntaxError):
                return None
        if not isinstance(obj, dict) or "name" not in obj:
            return None
        calls.append("<tool_call>\n" + json.dumps(obj) + "\n</tool_call>")
    return "\n".join(calls) or None


def corrupt_response(text):
    mode = random.choice(["fence", "preamble", "trailing_chat"])
    if mode == "fence":
        return f"```json\n{text}\n```"
    if mode == "preamble":
        return f"Sure! Here is the tool call you requested:\n{text}"
    return f"{text}\nLet me know if you need anything else!"


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


ds = load_dataset("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", split="train")
roles = {"system": "system", "human": "user", "gpt": "assistant"}
rows = []

for row in ds:
    convos = row.get("conversations", [])
    if len(convos) < 3 or convos[-1]["from"] != "gpt" or any(c["from"] not in roles for c in convos):
        continue
    answer = normalize_tool_calls(convos[-1]["value"])
    if answer is None:
        continue
    msgs = [{"role": roles[c["from"]], "content": c["value"]} for c in convos]
    msgs[-1]["content"] = answer
    rows.append(msgs)

print(f"{len(ds)} rows loaded, {len(rows)} usable")
if len(rows) < N_EVAL + N_SMPO + 500:
    raise SystemExit("Too few usable rows - not writing any files.")

random.shuffle(rows)
eval_data = rows[:N_EVAL]
smpo_src = rows[N_EVAL:N_EVAL + N_SMPO]
sft_data = rows[N_EVAL + N_SMPO:]

write_jsonl(ROOT / "dataset" / "sft_train.jsonl", [{"prompt": m} for m in sft_data])

write_jsonl(ROOT / "dataset" / "smpo_train.jsonl", [
    {
        "prompt": m[:-1],
        "chosen": [m[-1]],
        "rejected": [{"role": "assistant", "content": corrupt_response(m[-1]["content"])}],
    }
    for m in smpo_src
])
write_jsonl(ROOT / "test" / "eval_test.jsonl",
            [{"prompt": m[:-1], "expected": m[-1]["content"]} for m in eval_data])

print(f"Saved: {len(sft_data)} SFT | {len(smpo_src)} SMPO | {len(eval_data)} Eval")
