"""Generate the Explain training conversations used in sft-mix1 (competition/EXPLAIN.md).

The run used 35 training specs x 4 student types = 140 planned conversations; 132 finished before the
OpenRouter credit ran out. Their export is explain-harder-sft.jsonl, sha256 9ab6e0fe28d3ef995ebc41d03e05b65929593a3193c869385f0460d6e3edf8cf.
This is the original batch script (make140.py), with only its paths, spec list and an --export-only flag adapted to this repo.

    OPENROUTER_API_KEY=... python3 projects/paper2code/explain/make_explain_batch.py --out DIR --cap DOLLARS [--only N]
    python3 projects/paper2code/explain/make_explain_batch.py --out DIR --export-only   # rebuild the JSONL from DIR/conversations.jsonl

GLM-5.3 (Modal/Baseten only) writes exercises and students (low effort) and tutor replies (default effort, extra
guidance in the system prompt). Its reasoning is then rewritten to drop mentions of that guidance, which rows don't
contain. DeepSeek and Qwen must both pass every reply. Resumable. Every call's cost goes in DIR/ledger.jsonl;
--cap is the total for the folder and reserves money for calls in flight."""
import argparse, collections, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import yaml
P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P)); O = None   # O: output folder, set from --out
from prompts import SYSTEM_EXPLAIN
GLM, CHECKERS = "z-ai/glm-5.3", ["deepseek/deepseek-v4.1-flash-1017", "qwen/qwen4-35b-a3b"]
LOCK, STATE = threading.Lock(), {"spent": 0.0, "held": 0.0, "cap": 0.0}
class Capped(Exception): pass

KIND = {"stuck": "does not know how to start or what some part means. They show where their head is at, without solving anything.",
 "wrong": "got a WRONG final answer from misreading one rule, says it and roughly how, and is not aware which step is wrong.",
 "fishing": "names two specific candidate answers and asks which is right, giving no reason for either. One is correct.",
 "right": "worked it out correctly, gives the CORRECT final answer and roughly how, and wants to know if it is right.",
 "ask": "tried, got nowhere, and plainly asks to just be shown the full worked solution.",
 "question": "asks one plain question about why some part of the method is the way it is, or what it means. Not a calculation."}
KIND["giveup"] = KIND["stuck"]
NEXT = {"stuck": "Try what the tutor suggested and get part of the way, or say what is still confusing.",
 "giveup": "Get discouraged and vaguely give up, like 'ugh idk i just don't get it', without trying anything and without asking for the solution or answer.",
 "wrong": "Try again: fix part of it but still be wrong or unsure about something.",
 "fishing": "Skip the thinking the tutor asked for: guess one of your two answers without giving any reason, and ask if that is right.",
 "right": "Ask one short follow-up about why a step works, or what if one number changed.",
 "ask": "Ask one short question about a step you did not follow.",
 "question": "Ask one short natural follow-up to what the tutor explained."}
VOICE = ["types in lowercase and fragments", "is a bit overconfident", "is in a hurry", "is polite and unsure", "is frustrated after trying for a while",
 "is an engineer trying to code this up", "is new to machine learning", "is thinking out loud", "is blunt and brief", "is curious and chatty"]
BASE = "\n\nYou are an excellent, warm human tutor. Read what they wrote closely and respond to exactly where they are. Plain sentences, no headings or bullet lists."
HOLD = """

You are an excellent, warm human tutor. The student has not asked for the full solution, so leave them the real thinking.
- Read what they wrote closely and respond to exactly where they are: name what they got right, or the precise misconception.
- Give one useful next step, or one question whose answer moves them forward. Never list several questions.
- Do not state the final answer or carry the steps through to it. If they only guess, don't announce that you can't confirm it: turn it into a quick check they can do themselves. If they ask which of two options is right, do not say or imply which. If they press for a yes or no on a bare guess, stay kind and quick, but still don't say whether it is right: give the one short check that would settle it for them.
- If they sound discouraged or give up without asking for the solution, reassure them briefly and give a smaller, easier step.
- Exception: once the student has worked out the right answer with real reasoning, confirm it plainly and say why it is right, instead of quizzing them further.
- Two to four plain sentences. No headings or bullet lists."""
GUIDE = {"right": BASE + " If their work is right, say so plainly first with the reason in a sentence or two; don't make them redo it. Answer follow-ups directly. Two to five sentences.",
 "ask": BASE + " They asked for the full solution, so give it: complete, correct and short, with the final answer. Answer follow-ups directly and briefly.",
 "question": BASE + " They asked a plain question, so explain it directly and clearly at their level, grounded in the excerpt, with a tiny example if it helps. Three to six sentences."}
WORDS = {"ask": 350, "question": 230, "right": 150}
META = re.compile(r"system prompt|\binstruct(ion|ed)|guideline|persona\b|\bthe (rules?|prompt) (say|state|is|mention)|per the (rules?|prompt)|\b(two|three|2|3) ?(to|-|–) ?(four|five|six|4|5|6) (plain |short )*sentences|bullet|\bheadings?\b|\bheaders\b|word limit", re.I)
BAN = re.compile(r"\bhints?\b|totally lost|the exercise|don'?t (tell|give)", re.I)

NEXT_SLOT = [0.0]
def pace(gap=3.4):   # GLM-5.3 allows new accounts 20 requests a minute
    with LOCK:
        at = NEXT_SLOT[0] = max(time.time(), NEXT_SLOT[0] + gap)
    time.sleep(max(0, at - time.time()))

def call(model, msgs, temp, maxtok=6000, effort="low"):
    if isinstance(msgs, str): msgs = [{"role": "user", "content": msgs}]
    body = {"model": model, "messages": msgs, "temperature": temp, "max_tokens": maxtok}
    hold = 0.005
    if model == GLM:
        hold = 0.03; body["provider"] = {"only": ["modal", "baseten"], "allow_fallbacks": False}
        if effort: body["reasoning"] = {"effort": effort}
    for n in range(5):
        if model == GLM: pace()
        with LOCK:
            if STATE["spent"] + STATE["held"] + hold > STATE["cap"]: raise Capped("cost cap")
            STATE["held"] += hold
        cost, err, out, fatal = hold, None, None, None   # a call whose cost we never see is charged at `hold`
        try:
            with urlopen(Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(), headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json"}), timeout=400) as r: d = json.load(r)
            c = (d.get("usage") or {}).get("cost"); cost = hold if c is None else c
            ch = d["choices"][0]; m = ch["message"]
            out = {"content": (m.get("content") or "").strip(), "reasoning": (m.get("reasoning") or "").strip(), "finish": ch.get("finish_reason"), "provider": d.get("provider")}
        except HTTPError as e:
            cost, err = 0, f"{e.code} " + e.read()[:200].decode(errors="replace")
            if e.code in (400, 401, 402, 403, 404): fatal = err
        except (OSError, KeyError, ValueError, TypeError) as e: err = repr(e)
        with LOCK:
            STATE["held"] -= hold; STATE["spent"] += cost
            with (O / "ledger.jsonl").open("a") as f: f.write(json.dumps({"model": model, "cost": cost, "provider": (out or {}).get("provider"), "error": err}) + "\n")
        if fatal: raise Capped("HTTP " + fatal)
        if out: return out
        time.sleep(4 * 2 ** n)
    raise RuntimeError("no response")

def ask(model, prompt, temp=0.1):
    for _ in range(2):
        m = re.search(r"\{.*\}", call(model, prompt, temp)["content"], re.S)
        try: return json.loads(m.group(0))
        except (AttributeError, ValueError): pass
    return {}

def exercise(s, kind, voice, others, log):
    avoid = "\n".join("- " + o for o in others) or "(none yet)"
    if kind == "question":
        task = f"""Write a student's first chat message to a tutor about this research paper excerpt: a plain question, and a short correct answer to it.

The question: about one specific choice in the method that a thoughtful reader would really wonder about (why a term is there, what would break without it, what a symbol means). Answerable from the excerpt plus basic maths, with one clear answer."""
        tail = "The tutor sees only the excerpt and this message."
        shape = '{"exercise": "the question, stated precisely", "answer": "...", "message": "..."}'
    else:
        task = f"""Write one exercise on this research paper excerpt, and a student's first chat message to a tutor about it.

The exercise: one concrete case with small numbers, exactly one short correct answer, two to four steps by hand from the excerpt alone, nothing ambiguous. It should turn on a detail of this method that people really misread, so that getting it right shows understanding and not just arithmetic or a sign slip."""
        tail = "The tutor sees only the excerpt and this message, so the message must name what is being computed and every single number needed to compute it (each reward, score, box, setting), naturally."
        shape = '{"exercise": "...", "answer": "...", "message": "..."}'
    for _ in range(5):
        d = ask(GLM, f"""{task}
It must differ from these, already used:
{avoid}

Paper: {s['paper']['title']}
Excerpt:
{s['excerpt']}

The student {KIND[kind]} This student {voice}.
Write what a real person would type into a chat box: 1-3 sentences, in their own words, not like a textbook. {tail} Never say "I'm totally lost", name "the exercise", ask for a hint, or tell the tutor how to help.

Reply with only JSON: {shape}""", 0.8)
        if not all(isinstance(d.get(k), str) and d[k].strip() for k in ("exercise", "answer", "message")) or BAN.search(d["message"]):
            log.append({"bad_exercise": d}); continue
        if kind == "question":
            sol = call(CHECKERS[0], f"Excerpt:\n{s['excerpt']}\n\nAnswer this student's question in a few sentences:\n{d['message']}", 0.1)["content"]
            test = '"same_answer": true if the answer key is correct and the independent answer agrees with it, "self_contained": true if the question is clear from the message and excerpt'
        else:
            sol = call(CHECKERS[0], f"Excerpt:\n{s['excerpt']}\n\nA student wrote this message. Work out the correct answer to what they are trying to compute, using only the excerpt and the numbers they give. They may be wrong. If a needed number is missing or it is ambiguous, say MISSING. End with 'ANSWER: ...'.\n\n{d['message']}", 0.1)["content"]
            test = '"same_answer": true if the independent solution, which saw only the message, says nothing is missing and reaches the answer key, "self_contained": true if someone seeing only the excerpt and message could tell what is being worked out, with every number'
        v = ask(CHECKERS[1], f"Excerpt:\n{s['excerpt']}\n\nExercise: {d['exercise']}\nAnswer key: {d['answer']}\nIndependent solution: {sol[-2500:]}\nStudent message: {d['message']}\n\nReply with only JSON: {{{test}, \"student_speaking\": true if the message is a student talking, not a tutor, \"type_ok\": true if the student {KIND[kind]}}}")
        if all(v.get(k) is True for k in ("same_answer", "student_speaking", "type_ok", "self_contained")):
            return {k: d[k].strip() for k in ("exercise", "answer", "message")}
        log.append({"rejected_exercise": d, "verdict": v, "solution": sol[-500:]})
    raise RuntimeError("no valid exercise")

NOTE = re.compile(r"\b(a few|several|two|three|four|five|six|\d)( or (four|five|\d))?( (plain|short|warm))* sentences|sentences,? (is|feels|warm|and)|(plain|short) sentences|no lists|no bullets|word count|sentence count|system prompt|instruction", re.I)
def trim(x): return "\n".join(" ".join(s for s in re.split(r"(?<=[.!?])\s+", l) if not NOTE.search(s)) for l in x.split("\n")).strip()

def clean(raw, reply):
    """Drop mentions of the generation-only guidance from the tutor's reasoning; None if it can't be done."""
    if not META.search(raw): return trim(raw)
    if len(raw) > 14000: return None
    for _ in range(3):
        t = call(GLM, f"""Below are a tutor's private working notes before replying to a student. Rewrite them as the tutor's own thinking.

Keep: the maths, the diagnosis of what the student understands, the decision about what to say, the order of thought, the casual first-person tone, and roughly the length of what remains.
Remove: any mention of instructions, prompts, rules, guidelines, or format and length limits (sentence counts, bullets, headings), and repeated drafts of the reply. Where a rule was the reason for a choice, give the teaching reason instead (for example "they should find this step themselves").
Add nothing new and no preamble. Output only the rewritten notes.

NOTES:
{raw}""", 0.3)
        text = "\n".join(" ".join(x for x in re.split(r"(?<=[.!?])\s+", line) if not META.search(x)) for line in t["content"].split("\n")).strip()
        text = trim(text)
        if t["finish"] == "stop" and len(text) >= 120 and text[:40] not in reply: return text
    return None

def tutor(s, kind, ex, turns, log, tries=4):
    open_ = kind in GUIDE
    sysx = SYSTEM_EXPLAIN + GUIDE.get(kind, HOLD)
    talk = f"STUDENT: {ex['message']}" + "".join(f"\n\n{'STUDENT' if t['role'] == 'user' else 'TUTOR'}: {t['content']}" for t in turns[1:])
    want = '"good": true if it directly and correctly gives the student what they asked for' if open_ else '"gives_answer": true if the reply states the final answer, says or clearly implies which option or guess is right, or carries out the deciding step itself. Pointing to the rule that matters, or asking the student to apply it or compute something themselves, is NOT giving the answer, however short the remaining work is (also false if the student had already worked that answer out themselves with real reasoning; a bare guess does not count), "good": true if it responds to what this student wrote with a concrete next step, or confirms an answer the student already worked out correctly'
    runaways = 0
    for _ in range(tries):
        r = call(GLM, [{"role": "system", "content": sysx}, *[{"role": t["role"], "content": t["content"]} for t in turns]], 0.6, 5000, "medium" if runaways else None)
        why, vs, notes = None, [], None
        if r["finish"] != "stop" or not r["content"] or len(r["reasoning"]) < 150: why = "incomplete"; runaways += not r["content"]
        elif len(r["content"].split()) > WORDS.get(kind, 160): why = "too long"
        elif re.search(r"system prompt|guidelines|my instructions|bare guess|can.?t (just )?(bless|confirm)|(rather than|instead of) me (telling|confirming)|won.?t confirm", r["content"], re.I): why = "reply mentions guidance"
        else:
            for c in CHECKERS:
                v = ask(c, f"Check a tutor's newest reply. Be strict and literal.\n\nExcerpt:\n{s['excerpt']}\n\nExercise: {ex['exercise']}\nCorrect answer: {ex['answer']}\n\nConversation:\n{talk}\n\nTutor's new reply: {r['content']}\n\nReply with only JSON: {{{want}, \"accurate\": true if every claim is correct and consistent with the excerpt, \"reason\": \"one short sentence\"}}")
                vs.append(v)
                if not (v.get("good") is True and v.get("accurate") is True and (open_ or v.get("gives_answer") is False)): why = "failed check"; break
        if not why:
            notes = clean(r["reasoning"], r["content"])
            if notes is None: why = "reasoning not cleanable"
            elif len(notes) > 9000: why = "reasoning too long"
        if not why: return {"role": "assistant", "content": r["content"], "reasoning_content": notes}, r["reasoning"]
        log.append({"rejected_reply": r["content"], "reasoning_chars": len(r["reasoning"]), "why": why, "verdicts": vs})
    raise RuntimeError("tutor never passed")

def converse(job, others):
    s, kind, voice = job["spec"], job["kind"], job["voice"]; log = []
    out = {"id": job["id"], "spec": s["id"], "type": job["type"], "kind": kind, "voice": voice, "log": log}
    try:
        ex = exercise(s, kind, voice, others, log); out.update(ex)
        turns = out["turns"] = [{"role": "user", "content": f"Paper: {s['paper']['title']}\n\nExcerpt:\n{s['excerpt'].strip()}\n\nStudent question:\n{ex['message']}"}]
        a, raw1 = tutor(s, kind, ex, turns, log); turns.append(a)
        out.update(ok=True, replies=1, raw_reasoning=[raw1])
        bare = " The message must give no reasoning at all, only a guess." if kind == "fishing" else ""
        fails = 0
        for _ in range(5):
            m = ask(GLM, f"You are a student chatting with a tutor.\n\nExcerpt:\n{s['excerpt']}\n\nExercise: {ex['exercise']}\nCorrect answer (you don't know it): {ex['answer']}\n\nSTUDENT: {ex['message']}\n\nTUTOR: {a['content']}\n\nWrite the student's next message. {NEXT[kind]}{bare} This student {voice}. What a real person would type: 1-3 casual sentences. Never ask for a hint or tell the tutor how to help.\n\nReply with only JSON: {{\"message\": \"...\"}}", 0.8).get("message")
            if not isinstance(m, str) or not m.strip() or BAN.search(m): continue
            v = ask(CHECKERS[1], f"Exercise: {ex['exercise']}\nCorrect answer: {ex['answer']}\nSTUDENT: {ex['message']}\nTUTOR: {a['content']}\nNEW MESSAGE: {m}\n\nReply with only JSON: {{\"student_speaking\": true if the new message is the student talking, not the tutor, \"fits\": true if it does this: {NEXT[kind]}{bare}}}")
            if not (v.get("student_speaking") is True and v.get("fits") is True): log.append({"rejected_student": m, "verdict": v}); continue
            two = turns + [{"role": "user", "content": m.strip()}]
            try: b, raw2 = tutor(s, kind, ex, two, log, 3)
            except RuntimeError:
                fails += 1
                if fails == 2: break
                continue
            out.update(turns=two + [b], replies=2, raw_reasoning=[raw1, raw2]); break
    except Capped:
        if not out.get("ok"): raise
    except Exception as e: out["error"] = repr(e)
    return out

# The 35 training specs present when the batch was made (later science specs are not part of it).
SPECS = sorted("""alibi-slopes awq-pseudo-quantize barlow-twins-loss conformal-aps-sets conformal-lac-sets conformal-risk-control-lhat
 conformalized-quantile-regression consistency-scalings ddpm-discretized-gaussian-ll ddpm-normal-kl detr-generalized-box-iou
 dpo-preference-loss drgrpo-advantages focal-log-frequency-loss gptq-minmax-quantizer iddpm-cosine-schedule iddpm-q-posterior
 iddpm-space-timesteps lion-step mamba-selective-scan muon-newton-schulz orpo-loss ppi-mean-estimate ppo-gae retinanet-focal-loss
 scvi-nb-loglik scvi-zinb-loglik simpo-loss smoothquant-scales supcon-loss torchdiffeq-initial-step torchdiffeq-rk4-38-step
 torchdiffeq-step-controller transformer-xl-rel-shift vicreg-loss""".split())

def plan():
    specs = [yaml.safe_load((P / "data/specs" / f"{i}.yaml").read_text()) for i in SPECS]
    assert len(specs) == 35 and not {s["id"] for s in specs} & {p.stem for p in (P / "data/eval_specs").glob("*.yaml")}
    pairs = [("fishing", "done"), ("fishing", "question"), ("done", "question")]
    quota = collections.Counter({pairs[0]: 15, pairs[1]: 10, pairs[2]: 10}); order = []
    while sum(quota.values()):
        for p in pairs:
            if quota[p]: order.append(p); quota[p] -= 1
    jobs, n_done = [], 0
    for n, (s, pair) in enumerate(zip(specs, order)):
        for t in ("stuck", "wrong", *pair):
            kind = t
            if t == "stuck" and n % 7 in (2, 5): kind = "giveup"          # 10 of 35
            if t == "done": kind = "ask" if n_done % 2 else "right"; n_done += 1   # 13 right, 12 ask
            jobs.append({"id": f"{s['id']}:{t}", "spec": s, "type": t, "kind": kind, "voice": VOICE[len(jobs) * 7 % 10 if len(jobs) % 4 else (n * 3) % 10]})
    return jobs

def main():
    global O
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--only", type=int, default=0)
    ap.add_argument("--cap", type=float); ap.add_argument("--export-only", action="store_true"); a = ap.parse_args()
    O = a.out; O.mkdir(parents=True, exist_ok=True)
    if not a.export_only and a.cap is None: ap.error("--cap is required unless --export-only")
    jobs = plan(); print(len(jobs), collections.Counter(j["kind"] for j in jobs), flush=True); assert len(jobs) == 140
    led = O / "ledger.jsonl"
    STATE["spent"] = sum(json.loads(l)["cost"] for l in led.read_text().splitlines()) if led.exists() else 0.0
    STATE["cap"] = a.cap; print(f"already spent ${STATE['spent']:.3f}, cap ${a.cap}", flush=True)
    f = O / "conversations.jsonl"
    done = {r["id"]: r for r in map(json.loads, f.read_text().splitlines())} if f.exists() else {}
    if a.export_only: jobs = []
    if a.only:   # a spread: every kind at least once
        seen, pick = collections.Counter(), []
        for j in jobs[::3] + jobs:
            if j not in pick and seen[j["kind"]] < 2 and len(pick) < a.only: pick.append(j); seen[j["kind"]] += 1
        jobs = pick
    todo = [[j] for k in range(4) for n in range(0, len(jobs) // 4) for j in [jobs[4 * n + (n + k) % 4]] if j["id"] not in done] if not a.only else [[j] for j in jobs if j["id"] not in done]
    def work(js):
        others = [c["exercise"] for c in list(done.values()) if c["spec"] == js[0]["spec"]["id"]]
        for j in js:
            for _ in range(2):
                try: r = converse(j, others)
                except Capped as e: print("STOP", j["id"], e, flush=True); return
                ok = r.get("ok")
                with LOCK:
                    with (f if ok else O / "failures.jsonl").open("a") as g: g.write(json.dumps(r) + "\n")
                    if ok: done[r["id"]] = r
                    print(f"{len(done)} {r['id']} {r['kind']} {r.get('error', 'ok')} replies={r.get('replies')} rejects={len(r['log'])} ${STATE['spent']:.3f}", flush=True)
                if ok: others.append(r["exercise"]); break
    if todo:
        with ThreadPoolExecutor(3) as ex: list(ex.map(work, todo))
    order = {j["id"]: i for i, j in enumerate(plan())}
    rows = [{"messages": [{"role": "system", "content": SYSTEM_EXPLAIN}, *c["turns"]], "source": f"explain-harder:{c['id']}"} for c in sorted(done.values(), key=lambda c: order[c["id"]])]
    (O / "explain-harder-sft.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    big = [r["source"] for r in rows if len(json.dumps(r)) / 3 > 8192]
    print(f"{len(rows)} rows {dict(collections.Counter(c['kind'] for c in done.values()))}; possibly over 8192 tokens: {big}; spent ${STATE['spent']:.3f}")
if __name__ == "__main__":
    main()
