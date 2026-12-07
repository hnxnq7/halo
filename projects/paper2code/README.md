# paper2code (working name)

Halo Competition, track **ft-inkling**. Team: Rachel (lead) + Eric (@ericluap).

A small local model that helps people **understand research papers and reproduce them in code**:
- **implement** mode turns a paper's algorithm or equation into code that passes hidden tests built from the
  authors' own implementation;
- **explain** mode tutors: grounded explanations and guiding questions, without dumping the solution.

Base model: `thinkingmachines/Inkling-2-Mini`, trained with Halo 1.3.0 (LoRA SFT, then offline GRPO).
Online RL is not available for Mini in Halo (no adapter-sync backend), so RL is offline.

## Layout
```
projects/paper2code/
  harness/        sandboxed test runner (bwrap when available) for model-written code
  pipeline/       build_item.py: spec (paper excerpt + reference fn + input generator) -> test item
  data/specs/     one YAML spec per reference function (committed); built data goes to HuggingFace
  eval/           run_eval.py: pass@1 on hidden tests against a vLLM (OpenAI-compatible) server
  configs/        Halo configs (SFT; offline GRPO to come)
  launch/         Modal launchers (smoke test; training and serving to come)
  prompts.py      shared prompt formats for both modes
  tests/          CPU tests
```

## Quick start (laptop, CPU only)
```
pip install numpy pyyaml pytest
python -m pytest -q projects/paper2code/tests
python projects/paper2code/pipeline/build_item.py projects/paper2code/data/specs/example-softmax.yaml
```

## GPU work (Modal)
```
modal run projects/paper2code/launch/smoke_test.py
```
Mini at EP1 needs a 96 GB+ card (H200/B200/RTX 6000 PRO); an 80 GB H100 does not fit.

## Adding a paper function
1. Copy `data/specs/example-softmax.yaml` to `data/specs/<id>.yaml`.
2. Fill in paper, pinned repo commit, excerpt, signature, reference code and `make_inputs`.
3. `python pipeline/build_item.py data/specs/<id>.yaml -o /tmp/<id>.json` and check the cases look sane.
4. Sanity-check the item: the reference code itself must pass (`harness.sandbox.run_candidate`).

## Competition rules that affect this folder
- No file over 10 MB; don't commit checkpoints or datasets (link HF instead). No symlinks or submodules.
- Push to the private repo often: the competition app logs pushes every ~30 min (idea timing).
- Save agent session logs (trajectories) for the submission.
- The eval must run in <= 2 h on vLLM per model and seed; everything except training and eval in 30 min.
