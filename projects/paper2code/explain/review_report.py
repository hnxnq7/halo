"""Render an offline review report for exported Explain-mode candidates."""

from html import escape


def write_review_report(path, rows, checks):
    accepted = sum(row["accepted"] for row in rows)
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
        f'<p>{accepted} accepted across {specs} specs · {len(rows) - accepted} rejected</p>',
        '<p>Open a row and compare the tutor replies with the excerpt. Check whether each reply addresses '
        'the student’s confusion, fits their level, and leaves a step for them to do. The recorded review '
        'is a model judgment. The training line refers to <code>explain-sft.jsonl</code>.</p>',
    ]
    for passed, section in ((False, "Rejected"), (True, "Accepted")):
        content.append(f"<h2>{section}</h2>")
        for row in rows:
            if row["accepted"] != passed:
                continue
            line = f" · line {row['training_line']}" if passed else ""
            label = f"{row['id']} · {row['level']}" + line
            content.append(f"<details><summary>{escape(label)}</summary>")
            content.append(f"<p>{escape(row['review']['reason'])}</p>")
            verdicts = [f"{name.replace('_', ' ')}: {'pass' if row['review'][name] else 'fail'}" for name in checks]
            if row["duplicate"]:
                verdicts.append("duplicate dialogue")
            content.append(f"<p>{escape(' · '.join(verdicts))}</p>")
            for role, message in zip(("Student and source", "Tutor", "Student", "Tutor"), row["messages"][1:]):
                content.append(f"<p><strong>{role}</strong></p><pre>{escape(message['content'])}</pre>")
            provenance = f"Source: {row['source_url']} · Draft: {row['generator']} · Review: {row['reviewer']}"
            content.append(f"<p><small>{escape(provenance)}</small></p></details>")
    content.append("</main></html>")
    path.write_text("\n".join(content) + "\n", encoding="utf-8")
