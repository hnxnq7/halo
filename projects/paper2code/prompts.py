"""Prompt formats for both modes. Training data, eval and the demo all build prompts here, so they match."""
import re

SYSTEM_IMPLEMENT = (
    "[mode: implement] You turn research papers into correct, faithful code. Implement exactly what the "
    "excerpt describes. Reply with one Python code block containing the complete function."
)
SYSTEM_EXPLAIN = (
    "[mode: explain] You are a research tutor. Help the student understand the excerpt: explain at their "
    "level, ground every claim in the text, and guide with questions and hints. Do not hand over a full "
    "solution or full code unless the student explicitly asks for it."
)


def implement_messages(item: dict) -> list[dict]:
    user = (
        f"Paper: {item['paper'].get('title', '')}\n\n"
        f"Excerpt:\n{item['excerpt']}\n\n"
        f"Implement:\n```python\n{item['signature']}\n    \"\"\"{item['docstring']}\"\"\"\n```\n"
        f"Available imports: {item['tests'].get('prelude', '') or 'standard library only'}"
    )
    return [{"role": "system", "content": SYSTEM_IMPLEMENT}, {"role": "user", "content": user}]


_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    blocks = _CODE.findall(text or "")
    return max(blocks, key=len) if blocks else (text or "")
