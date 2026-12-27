"""
Run the evaluation and write the numbers to docs/EVALUATION.md.

PriMock57 (English mock GP consultations):
    python -m eval.run_eval primock --data data/primock57 --limit 10

Self-recorded Hinglish clips (clip.wav + clip.txt with the exact Roman Hinglish
reference transcript, side by side in one folder):
    python -m eval.run_eval hinglish --data data/hinglish

Score the notes of the last PriMock57 run again, after a change to the judge (minutes, not an hour):
    python -m eval.run_eval rejudge
    python -m eval.run_eval rejudge --new-notes      (write the notes again first, after a change to the note prompt)

Lab report Q&A (made-up reports, some as poor scans, 30 questions):
    python -m eval.run_eval rag

Only numbers produced by this script go into the README.
"""

import argparse
import json
import tempfile
import time
from datetime import date
from pathlib import Path

from app.core.logging import setup_logging
from app.schemas.soap import SOAPNote
from app.services import diarization, notes, pipeline, redaction, transcription
from eval import metrics, primock, rag_eval
from eval.judge import judge_note

RESULTS_DIR = Path("eval/results")
EVAL_DOC = Path("docs/EVALUATION.md")


def load_models(with_diarization=True):
    whisper = transcription.load_model()
    diarizer = diarization.load_pipeline() if with_diarization else None
    return whisper, diarizer, redaction.load_analyzer()


# ---------- PriMock57 ----------
def run_primock(args):
    consultations = primock.load(args.data, limit=args.limit)
    whisper, diarizer, analyzer = load_models()
    rows = []
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    partial = RESULTS_DIR / "primock_partial.json"  # this takes about an hour: don't lose it all if one consultation fails

    for c in consultations:
        print(f"[{c.id}]", flush=True)
        row = {"id": c.id}
        with tempfile.TemporaryDirectory() as tmp:
            wav = primock.mix_to_wav(c, Path(tmp) / "mixed.wav")
            start = time.perf_counter()
            result = pipeline.process_audio(
                str(wav), whisper, diarizer, language="en", analyzer=analyzer,
                provider=args.provider, use_medical_prompt=not args.no_prompt,
            )
            row["pipeline_seconds"] = time.perf_counter() - start
        row["audio_seconds"] = result.transcription.duration
        row["transcript"] = result.transcription.text
        score_transcript(row, c)
        row["der"] = der(c.reference_turns, result.turns)
        row["role_accuracy"] = metrics.role_accuracy(
            [(u.start, u.end, u.speaker) for u in result.utterances], c.reference_turns
        )

        if not args.skip_notes:
            # Note written from the reference transcript, so STT errors don't blur the note score.
            try:
                note = notes.generate_soap_note(c.reference_dialogue, provider=args.provider)
                row["note"] = note.model_dump()  # to check the judge by hand, and for rejudge
                score_note(row, c, args.judge_provider)
            except Exception as e:
                row["note_error"] = str(e)
        print("   " + ", ".join(f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)), flush=True)
        rows.append(row)
        partial.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")

    settings = {"whisper": transcription.WHISPER_MODEL_SIZE, "medical_prompt": not args.no_prompt, "llm": args.provider,
                "judge": args.judge_provider}
    save("primock", primock_summary(rows, settings), rows)
    partial.unlink()


def score_transcript(row, consultation):
    row["wer"] = metrics.wer(consultation.reference_text, row["transcript"])
    row["wer_without_fillers"] = metrics.wer(consultation.reference_text, row["transcript"], metrics.meaning)


def score_note(row, consultation, provider):
    """Judge the note in this row against the reference transcript and add the scores."""
    note = SOAPNote.model_validate(row["note"]).model_dump_json(exclude={"disclaimer"})
    facts, points = judge_note(consultation.reference_dialogue, note, consultation.highlights, provider=provider)
    row["faithfulness"], row["unsupported_facts"] = metrics.faithfulness(facts)
    row["facts"] = len(facts)
    row["key_point_recall"] = (sum(p["covered"] for p in points) / len(points)) if points else None
    row["unsupported"] = [f"{f['section']}: {f['fact']}" for f in facts if not f["supported"]]
    row["missed_key_points"] = [p["point"] for p in points if not p["covered"]]


def run_rejudge(args):
    last = max(RESULTS_DIR.glob("primock_2*.json"), default=None)
    if last is None:
        raise SystemExit("No PriMock57 results yet: run primock first.")
    saved = json.loads(last.read_text(encoding="utf-8"))
    consultations = {c.id: c for c in primock.load(args.data)}
    for row in saved["rows"]:
        if row.get("note"):
            if args.new_notes:
                row["note"] = notes.generate_soap_note(consultations[row["id"]].reference_dialogue, provider=args.provider).model_dump()
            score_note(row, consultations[row["id"]], args.judge_provider)
            print(f"[{row['id']}] {row['unsupported_facts']} of {row['facts']} facts unsupported, key points {row['key_point_recall']:.0%}", flush=True)
    settings = {k: saved["summary"][k] for k in ("whisper", "medical_prompt", "llm")} | {"judge": args.judge_provider}
    save("primock", primock_summary(saved["rows"], settings), saved["rows"])


def primock_summary(rows, settings):
    return {
        "dataset": "PriMock57",
        "consultations": len(rows),
        **settings,
        "wer": metrics.mean(r["wer"] for r in rows),
        "wer_without_fillers": metrics.mean(r.get("wer_without_fillers") for r in rows),
        "der": metrics.mean(r["der"] for r in rows),
        "role_accuracy": metrics.mean(r["role_accuracy"] for r in rows),
        "faithfulness": metrics.mean(r.get("faithfulness") for r in rows),
        "unsupported_facts_per_note": metrics.mean(r.get("unsupported_facts") for r in rows),
        "key_point_recall": metrics.mean(r.get("key_point_recall") for r in rows),
        "real_time_factor": sum(r["pipeline_seconds"] for r in rows) / max(sum(r["audio_seconds"] for r in rows), 1),
    }


def der(reference_turns, hypothesis_turns, collar=0.25):
    """Diarization error rate with the usual 0.25 s forgiveness collar around boundaries."""
    from pyannote.core import Annotation, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate

    ref, hyp = Annotation(), Annotation()
    for start, end, speaker in reference_turns:
        ref[Segment(start, end)] = speaker
    for t in hypothesis_turns:
        hyp[Segment(t.start, t.end)] = t.speaker
    return float(DiarizationErrorRate(collar=collar)(ref, hyp))


# ---------- Hinglish ----------
def run_hinglish(args):
    clips = sorted(Path(args.data).glob("*.wav"))
    if not clips:
        raise SystemExit(f"No .wav files in {args.data}")
    whisper = transcription.load_model()
    configs = {"no prompt": None, "medical prompt": transcription.MEDICAL_PROMPT}
    rows = []
    for clip in clips:
        reference = clip.with_suffix(".txt").read_text(encoding="utf-8")
        row = {"id": clip.stem}
        for name, prompt in configs.items():
            result = transcription.transcribe(whisper, str(clip), language="hi", initial_prompt=prompt)
            row[f"wer ({name})"] = metrics.wer(reference, result.text)
            row[f"cer ({name})"] = cer(reference, result.text)
        print(row, flush=True)
        rows.append(row)

    summary = {"dataset": "Self-recorded Hinglish clips", "clips": len(rows),
               "whisper": transcription.WHISPER_MODEL_SIZE}
    for key in rows[0]:
        if key != "id":
            summary[key] = metrics.mean(r[key] for r in rows)
    save("hinglish", summary, rows)


def cer(reference, hypothesis):
    """Character error rate: fairer than WER for Roman Hindi, where spellings vary (kya / kyaa)."""
    import jiwer

    return jiwer.cer(metrics.normalise(reference), metrics.normalise(hypothesis))


# ---------- Output ----------
def save(name, summary, rows):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{name}_{date.today().isoformat()}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out}")
    table = markdown_table(summary)
    print(table)
    write_section(name, f"### {summary['dataset']} ({date.today().isoformat()})\n\n{table}\n\nRaw results: `{out.as_posix()}`")


def markdown_table(summary):
    lines = ["| Metric | Value |", "|---|---|"]
    for key, value in summary.items():
        if isinstance(value, float):
            shown = f"{value:.1%}" if key in PERCENT else f"{value:.2f}"
        else:
            shown = str(value)
        lines.append(f"| {key.replace('_', ' ')} | {shown} |")
    return "\n".join(lines)


PERCENT = {"wer", "wer_without_fillers", "der", "role_accuracy", "faithfulness", "key_point_recall"}


# ---------- Lab report Q&A ----------
def run_rag(args):
    from app.services import rag

    provider = None if args.retrieval_only else args.provider
    with tempfile.TemporaryDirectory() as tmp:
        rows, (values, exact, total) = rag_eval.run(rag.Embedder(), provider, tmp, redaction.load_analyzer())

    def share(name, only=lambda r: True):
        picked = [r[name] for r in rows if name in r and only(r)]
        return f"{sum(picked)} of {len(picked)}" if picked else "not run"

    absent = rag_eval.NOT_FOUND
    table = [
        ("Scanned rows where the value was read correctly", f"{values} of {total}"),
        ("Scanned rows read perfectly, with unit and range", f"{exact} of {total}"),
        ("Answer is in the retrieved excerpts", share("retrieved")),
        ("Answered correctly", share("correct", lambda r: r["expected"] != absent)),
        ("Cited the excerpt with the value", share("cited")),
        ('Said "not found" when it isn\'t in the reports', share("correct", lambda r: r["expected"] == absent)),
    ]
    save("rag", {"dataset": "Lab report Q&A", "questions": len(rows), "llm": provider or "none, retrieval only",
                 **dict(table)}, rows)
    for r in rows:
        if r.get("correct") is False or r.get("retrieved") is False:
            print(f"  check: {r['question']} | expected {r['expected']} | {r.get('answer', '')}")


def write_section(name, body):
    """Replace this dataset's block in docs/EVALUATION.md (between marker comments)."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    doc = EVAL_DOC.read_text(encoding="utf-8")
    block = f"{start}\n{body}\n{end}"
    if start in doc and end in doc:
        doc = doc[: doc.index(start)] + block + doc[doc.index(end) + len(end):]
    else:
        doc = doc.rstrip() + "\n\n" + block + "\n"
    EVAL_DOC.write_text(doc, encoding="utf-8")
    print(f"Updated {EVAL_DOC}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="dataset", required=True)

    p = sub.add_parser("primock", help="WER, DER, role accuracy and note faithfulness on PriMock57")
    p.add_argument("--data", default="data/primock57")
    p.add_argument("--limit", type=int, default=10, help="number of consultations (57 in total)")
    p.add_argument("--provider", default="gemini", help="LLM for roles and notes")
    p.add_argument("--judge-provider", default="gemini")
    p.add_argument("--no-prompt", action="store_true", help="transcribe without the medical vocabulary prompt")
    p.add_argument("--skip-notes", action="store_true", help="only STT and diarization metrics")
    p.set_defaults(func=run_primock)

    j = sub.add_parser("rejudge", help="score the notes of the last primock run again")
    j.add_argument("--data", default="data/primock57")
    j.add_argument("--judge-provider", default="gemini")
    j.add_argument("--provider", default="gemini", help="LLM for the new notes")
    j.add_argument("--new-notes", action="store_true", help="write the notes again before judging them")
    j.set_defaults(func=run_rejudge)

    h = sub.add_parser("hinglish", help="WER/CER with and without the medical prompt on your own clips")
    h.add_argument("--data", default="data/hinglish")
    h.set_defaults(func=run_hinglish)

    r = sub.add_parser("rag", help="OCR, retrieval and answers on made-up lab reports")
    r.add_argument("--provider", default="gemini")
    r.add_argument("--retrieval-only", action="store_true", help="skip the LLM (OCR and search only)")
    r.set_defaults(func=run_rag)

    args = parser.parse_args()
    setup_logging()
    args.func(args)


if __name__ == "__main__":
    main()
