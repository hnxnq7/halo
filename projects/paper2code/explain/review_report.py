"""Render an offline review report for exported Explain-mode candidates."""

from html import escape


def write_review_report(path, rows, checks, *, blind=False, criteria_text=None):
    accepted = sum(bool(row["accepted"]) for row in rows)
    specs = len({row["spec_id"] for row in rows if row["accepted"]})
    content = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Explain-mode data review</title>',
        '<style>html{color-scheme:light dark}body{max-width:48rem;margin:2rem auto;'
        'padding:0 1rem;font:1rem/1.55 system-ui}h2{margin-top:2rem}summary{cursor:pointer}'
        'details{padding:.65rem 0;border-top:1px solid GrayText}pre{white-space:pre-wrap;'
        'overflow-wrap:anywhere;font:inherit}small{overflow-wrap:anywhere}</style>',
        '<main><h1>Explain-mode data review</h1>',
    ]
    if blind:
        instructions = criteria_text or (
            "Record pass or fail for grounding, usefulness, difficulty, and premature solution disclosure "
            "in the accompanying ratings CSV."
        )
        content.append(f"<p>Compare each exchange with its excerpt. {escape(instructions)}</p>")
    else:
        content.extend([
            f'<p>{accepted} accepted across {specs} specs · {len(rows) - accepted} rejected</p>',
            '<p>Open a row and compare the tutor replies with the excerpt. Check whether each reply addresses '
            'the student’s confusion, fits their level, and leaves a step for them to do. The recorded review '
            'is a model judgment. The training line refers to <code>explain-sft.jsonl</code>.</p>',
        ])
    sections = [("Blind review", rows)] if blind else [
        ("Rejected", [row for row in rows if not row["accepted"]]),
        ("Accepted", [row for row in rows if row["accepted"]]),
    ]
    for section, group in sections:
        content.append(f"<h2>{section}</h2>")
        for row in group:
            label = f"{row['review_id'] if blind else row['id']} · {row['level']}"
            if not blind and row["accepted"]:
                label += f" · line {row['training_line']}"
            content.append(f"<details><summary>{escape(label)}</summary>")
            if not blind:
                content.append(f"<p>{escape(row['review']['reason'])}</p>")
                verdicts = [f"{name.replace('_', ' ')}: {'pass' if row['review'][name] else 'fail'}" for name in checks]
                if row["duplicate"]:
                    verdicts.append("duplicate dialogue")
                content.append(f"<p>{escape(' · '.join(verdicts))}</p>")
            for role, message in zip(("Student and source", "Tutor", "Student", "Tutor"), row["messages"][1:]):
                content.append(f"<p><strong>{role}</strong></p><pre>{escape(message['content'])}</pre>")
            provenance = f"Source: {row['source_url']}"
            if not blind:
                provenance += f" · Draft: {row['generator']} · Review: {row['reviewer']}"
            content.append(f"<p><small>{escape(provenance)}</small></p></details>")
    content.append("</main></html>")
    path.write_text("\n".join(content) + "\n", encoding="utf-8")
