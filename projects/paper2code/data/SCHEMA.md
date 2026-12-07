# Data formats

Nothing in `data/` except specs and tiny fixtures is committed: the competition refuses files over 10 MB and
asks for datasets on HuggingFace. Built items and generated data go to HF datasets (private until the final
submission).

## 1. Spec (`data/specs/<id>.yaml`, committed)
One per reference function. Fields are documented in `pipeline/build_item.py`. Rules:
- `reference` is the authors' code at a pinned `repo.commit`; record the repo licence in `paper.license`.
- `excerpt` is paper text only. `docstring` describes the interface, never the method.
- `make_inputs(rng)` must exercise edge cases the paper cares about (shapes, large values, masks, etc.).
- Keep the reference CPU-only and fast (milliseconds per call).

## 2. Implement item (built from a spec)
```json
{"id": "...", "mode": "implement", "paper": {...}, "repo": {...},
 "excerpt": "...", "signature": "...", "docstring": "...", "entry_point": "...",
 "tests": {"prelude": "import numpy as np", "cases": [{"args": [...], "kwargs": {}, "expected": ...}],
           "rtol": 1e-5, "atol": 1e-6}}
```
Arrays are stored as `{"__ndarray__": [...], "dtype": "float32"}`. Fresh items: same spec, new `--fresh-seed`.

## 3. SFT row (HF dataset `paper2code-sft`)
`{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`
System prompts come from `prompts.py` (`[mode: implement]` / `[mode: explain]`).

## 4. Offline GRPO row (HF dataset `paper2code-grpo`)
`{"prompt": [...messages...], "completions": ["...", "..."], "rewards": [0.0, 1.0]}`
Implement rewards: fraction of tests passed (harness). Explain rewards: White Circle policies (no leak, grounded).

## Splits
- **train**: older papers, any year.
- **eval**: papers released after 2026-11-20 (Inkling 2 Mini's release), never seen in training.
- Contamination check: no eval paper or repo appears in train; n-gram overlap check on excerpts.
