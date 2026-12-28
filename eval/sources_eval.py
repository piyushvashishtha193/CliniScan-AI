"""
"Where it was said": does every line of a note get its place in the conversation, and are lines that nobody said noticed?

    python -m eval.sources_eval                 (needs data/primock57 and the notes of the last PriMock57 run; about a minute)
    python -m eval.sources_eval --sample 50     (also prints random lines with their sources, to be read)

Into each note go six lines from another patient's note. Some of them happen to be true for this patient too, so those that
get a source are printed: they have to be read before they count as mistakes.
"""

import argparse
import copy
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.services import sources
from eval import primock

TAGS = re.compile(r"<[^>]+>")  # <UNSURE>, <UNIN/>
FALSE_LINES = 6
KINDS = (("subjective", "symptoms"), ("subjective", "past_history"), ("plan", "investigations"), ("plan", "advice"))


def with_false_lines(note, other, seed):
    """A copy of the note with lines from another patient's note, and the list of those lines."""
    note, real = copy.deepcopy(note), {text for _, text in sources.note_lines(note)}
    pool = [(part, field, x) for part, field in KINDS for x in other[part][field] if x not in real]
    chosen = random.Random(seed).sample(pool, min(FALSE_LINES, len(pool)))
    for part, field, x in chosen:
        note[part][field].append(x)
    return note, real, [x for *_, x in chosen]


def find(utterances, note, tries=3):
    for attempt in range(tries):
        try:
            return sources.find_sources(utterances, note, provider="gemini")
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5)  # the free service is sometimes busy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/primock57")
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()

    results = sorted(Path("eval/results").glob("primock_*.json"))[-1]
    notes = {r["id"]: r["note"] for r in json.loads(results.read_text(encoding="utf-8"))["rows"] if r.get("note")}
    visits = [c for c in primock.load(args.data) if c.id in notes]

    def check(k):
        visit = visits[k]
        talk = [{"speaker": role, "start": start, "text": TAGS.sub("", words).strip() or "..."} for start, _, role, words in visit.utterances]
        note, real, false = with_false_lines(notes[visit.id], notes[visits[(k + 5) % len(visits)].id], k)
        return talk, real, false, find(talk, note)

    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(check, range(len(visits))))

    def quotes(talk, source):
        return " / ".join(f"{talk[i]['speaker'][0]}: {talk[i]['text'][:110]}" for i in source["lines"])

    said, pairs, counts = 0, [], {"said": 0, "denied": 0, "not found": 0}
    for talk, real, false, found in done:
        for text in sorted(real):
            ok = found[text]["lines"] and not found[text]["denied"]
            said += bool(ok)
            pairs.append((text, quotes(talk, found[text])))
            if not ok:
                print(f"REAL LINE {'DENIED' if found[text]['denied'] else 'NOT FOUND'}: {text}")
        for text in false:
            verdict = "denied" if found[text]["denied"] else "said" if found[text]["lines"] else "not found"
            counts[verdict] += 1
            if verdict != "not found":
                print(f"other patient's line {verdict}: {text} <- {quotes(talk, found[text])}")
    print(f"\n{len(done)} notes from {results.name}: {said} of {len(pairs)} lines got a source")
    print(f"{sum(counts.values())} lines from other patients' notes: " + ", ".join(f"{n} {verdict}" for verdict, n in counts.items()))
    for text, quote in random.Random(5).sample(pairs, min(args.sample, len(pairs))):
        print(f"- {text} <- {quote}")


if __name__ == "__main__":
    main()
