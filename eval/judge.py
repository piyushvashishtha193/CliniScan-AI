"""LLM judge for note faithfulness and key-point coverage."""

import json

from app.services import llm

JUDGE_PROMPT = """You are checking an AI-written clinical note against the consultation it came from.

1. Split the NOTE into short atomic facts (one claim each: a symptom, a duration,
   a negative finding, a diagnosis, a medicine, a piece of advice...).
   For each fact decide if the CONSULTATION supports it. "supported" means it was
   said or is a direct, safe paraphrase of what was said. Anything added, guessed
   or contradicted is NOT supported.
2. For each item in KEY POINTS (written by the real doctor), decide whether the
   NOTE covers it.

Reply with JSON only:
{{"facts": [{{"fact": "...", "supported": true}}],
  "key_points": [{{"point": "...", "covered": true}}]}}

CONSULTATION:
{dialogue}

NOTE:
{note}

KEY POINTS:
{key_points}
"""


def judge_note(dialogue, note_json, key_points, provider="gemini"):
    reply = llm.generate(
        JUDGE_PROMPT.format(dialogue=dialogue, note=note_json, key_points=json.dumps(key_points)),
        stage="eval_judge", json_mode=True, provider=provider,
    )
    data = json.loads(reply.strip().removeprefix("```json").removesuffix("```"))
    facts = [{"fact": f.get("fact", ""), "supported": bool(f.get("supported"))} for f in data.get("facts", [])]
    points = [{"point": p.get("point", ""), "covered": bool(p.get("covered"))} for p in data.get("key_points", [])]
    return facts, points
