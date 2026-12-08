"""Build the SFT dataset: implement rows from the specs' gold solutions, plus explain and general rows if given.

  python pipeline/build_sft.py -o /tmp/sft.jsonl
  python pipeline/build_sft.py -o sft.jsonl --explain data/explain.jsonl --general general.jsonl --general-frac 0.3

Every row is {"messages": [...]} (the SFT config's conversation_field). Implement rows use the eval's own prompt
(prompts.implement_messages) plus paraphrased instructions, and answer with the spec's notes and a single code block.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.build_item import build  # noqa: E402
from prompts import SYSTEM_IMPLEMENT, implement_messages  # noqa: E402

PARAPHRASES = [
    None,  # the eval prompt itself
    "Here is a section of {title}.\n\n{excerpt}\n\nWrite this function so that it matches the paper exactly:\n"
    "```python\n{signature}\n    \"\"\"{docstring}\"\"\"\n```\nYou can use: {prelude}",
    "I'm reproducing {title}. Can you implement the method below as `{entry}`?\n\n---\n{excerpt}\n---\n\n"
    "Signature:\n```python\n{signature}\n```\nContract: {docstring}\nImports available: {prelude}",
]


def implement_answer(spec: dict) -> str:
    prelude = spec.get("prelude", "").strip()
    code = (prelude + "\n\n\n" if prelude else "") + spec["solution"].strip()
    return f"{spec['notes'].strip()}\n\n```python\n{code}\n```"


def implement_rows(spec: dict) -> list[dict]:
    item = build(dict(spec, n_cases=1))  # prompts need no test cases
    prelude = spec.get("prelude", "").strip().replace("\n", "; ") or "standard library only"
    rows = []
    for template in PARAPHRASES:
        if template is None:
            messages = implement_messages(item)
        else:
            user = template.format(title=spec["paper"]["title"], excerpt=spec["excerpt"].strip(),
                                   signature=spec["signature"].strip(), docstring=spec.get("docstring", "").strip(),
                                   entry=spec["entry_point"], prelude=prelude)
            messages = [{"role": "system", "content": SYSTEM_IMPLEMENT}, {"role": "user", "content": user}]
        rows.append({"messages": messages + [{"role": "assistant", "content": implement_answer(spec)}],
                     "source": f"implement:{spec['id']}"})
    return rows


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--specs", default=str(ROOT / "data/specs"))
    ap.add_argument("--explain", help="jsonl of explain-mode rows with a messages column")
    ap.add_argument("--general", help="jsonl of general chat rows with a messages column")
    ap.add_argument("--general-frac", type=float, default=0.3, help="general rows as a fraction of the final mix")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    specs = [yaml.safe_load(p.read_text()) for p in sorted(Path(a.specs).glob("*.yaml")) if not p.stem.startswith("example-")]
    rows = [r for s in specs if s.get("solution") for r in implement_rows(s)]
    n_impl = len(rows)
    if a.explain:
        rows += [dict(messages=r["messages"], source=r.get("source", "explain")) for r in read_jsonl(a.explain)]
    task_rows = len(rows)
    if a.general:
        general = read_jsonl(a.general)
        want = int(round(task_rows * a.general_frac / (1 - a.general_frac)))
        random.Random(a.seed).shuffle(general)
        rows += [dict(messages=r["messages"], source="general") for r in general[:want]]
    random.Random(a.seed).shuffle(rows)
    Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(json.dumps({"specs": len(specs), "implement_rows": n_impl, "explain_rows": task_rows - n_impl,
                      "general_rows": len(rows) - task_rows, "total": len(rows)}))


if __name__ == "__main__":
    main()
