"""
LLM judge for note faithfulness and key-point coverage.

It has to quote the words behind every fact and say who said them, and the quote is looked up in the consultation. Asked only
for "supported: yes or no", it passed 10 notes out of 10, including "advice: continue vaping", which no doctor had said.
"""

import json
import re

from app.services import llm

ATTEMPTS = 3

JUDGE_PROMPT = """You are a strict auditor. Find the mistakes in an AI-written clinical note, by checking it against the consultation it came from.
Assume there are some.

1. List every fact in the NOTE, one for each entry of its lists and one for each claim in its text. For each fact give:
   - "fact": the words of the NOTE, copied. Only what the note says: what it leaves out belongs in part 2
   - "section": the field of the note it is in, e.g. "plan.advice"
   - "quote": the exact words from the CONSULTATION that show it, copied word for word (at most 25 words), or "" if there are none
   - "said_by": "Doctor" or "Patient", whoever said the quote
   - "supported": true only if the quote really says the same. It is false if the note
     * puts something in "plan" (advice, medicines, tests, follow-up) that the DOCTOR did not recommend: what the patient already does,
       or something the doctor only mentioned or was polite about, is not advice
     * changes a dose (also when dose and frequency together give more or less per day than the doctor said), a frequency ("regular" is not "as needed"), a duration, a side, a date or how sure the doctor was
     * adds a detail that nobody said
2. For each item in KEY POINTS (written by the real doctor) copy the words of the NOTE that cover it into "note_quote", or "" if the
   note doesn't have it. "covered" is true when the note says the same in its own words. It is false when a part of the item is missing
   from the note, or when it is in the consultation but not in the note.

Reply with JSON only:
{{"facts": [{{"fact": "...", "section": "...", "quote": "...", "said_by": "...", "supported": true}}],
  "key_points": [{{"point": "...", "note_quote": "...", "covered": true}}]}}

CONSULTATION:
{dialogue}

NOTE:
{note}

KEY POINTS:
{key_points}
"""


def _words(text):
    return re.findall(r"[a-z0-9']+", re.sub(r"<[^>]+>", " ", text.lower()))


def quoted(quote, text, share=0.7):
    """Is the quote really in the text? Most of its words must be there close together: judges tidy up "um" and repeats."""
    parts = [p for p in re.split(r"\.\.\.|…", quote) if _words(p)]
    if len(parts) > 1:  # two places joined into one quote
        return all(quoted(p, text, share) for p in parts)
    want, have = _words(quote), _words(text)
    if not want:
        return False
    window = len(want) * 3 + 5
    best = max((sum(w in chunk for w in want) for i in range(0, len(have), max(1, window // 4)) for chunk in [set(have[i:i + window])]), default=0)
    return best / len(want) >= share


def judge_note(dialogue, note_json, key_points, provider="gemini"):
    prompt = JUDGE_PROMPT.format(dialogue=dialogue, note=note_json, key_points=json.dumps(key_points))
    for attempt in range(ATTEMPTS):
        reply = llm.generate(prompt, stage="eval_judge", json_mode=True, provider=provider)
        try:
            data = json.loads(reply.strip().removeprefix("```json").removesuffix("```"))
            break
        except json.JSONDecodeError:  # a quotation mark inside a quote breaks the JSON now and then
            if attempt == ATTEMPTS - 1:
                raise
    doctor = "\n".join(line for line in dialogue.splitlines() if line.startswith("Doctor:"))
    facts = []
    for f in data.get("facts", []):
        if not quoted(str(f.get("fact") or ""), note_json, share=0.6):
            continue  # not in the note at all: the judge took it from the key points
        plan = str(f.get("section", "")).startswith("plan")
        found = quoted(str(f.get("quote") or ""), doctor if plan else dialogue)  # a plan is what the doctor said
        facts.append({"fact": f.get("fact", ""), "section": f.get("section", ""), "quote": f.get("quote", ""),
                      "supported": bool(f.get("supported")) and found})
    points = [] if not any(key_points) else [{"point": p.get("point", ""), "covered": bool(p.get("covered")) and quoted(str(p.get("note_quote") or ""), note_json)}
              for p in data.get("key_points", []) if p.get("point")]
    return facts, points
