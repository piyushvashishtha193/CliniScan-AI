# CliniScan AI: Evaluation

Every number in this file comes from `eval/run_eval.py`. Raw per-consultation results are in `eval/results/`.

## How to run

```bash
# PriMock57: 57 mock GP consultations (English), CC BY 4.0. Audio is in Git LFS (~1 GB).
git lfs install
git clone https://github.com/babylonhealth/primock57 data/primock57
python -m eval.run_eval primock --limit 10            # WER, DER, role accuracy, note faithfulness
python -m eval.run_eval primock --limit 10 --no-prompt --skip-notes   # STT ablation

# Hinglish: put clip.wav + clip.txt (exact Roman Hinglish transcript) in data/hinglish/
python -m eval.run_eval hinglish

# Lab report Q&A: 30 questions over made-up reports, two of them poor scans (nothing to download)
python -m eval.run_eval rag
```

## What each metric means

| Metric | Measures | How |
|---|---|---|
| WER | Transcription errors per reference word | `jiwer`, after lowercasing and removing punctuation and transcriber tags |
| CER | Same, per character | Fairer for Roman Hindi, where spellings vary (kya / kyaa) |
| DER | Share of time with the wrong / missing / extra speaker | `pyannote.metrics`, 0.25 s collar |
| Role accuracy | Share of speech time with the correct Doctor/Patient label | Our own metric: DER ignores names, this catches swapped roles |
| Faithfulness | Share of note facts supported by the transcript | LLM judge splits the note into atomic facts and checks each |
| Unsupported facts / note | Count of facts not in the transcript (possible hallucinations) | Same judge |
| Key-point recall | Share of the real doctor's highlights covered by our note | Same judge, PriMock57 `highlights` |
| Scanned rows, value correct | OCR kept the right value next to the right test | Compared with the known table |
| Answered correctly | Every expected value is in the answer, or it says "not found" when the report doesn't have it | By rule, no LLM judge: lab answers are exact values |
| Real-time factor | Pipeline seconds per second of audio | Below 1 = faster than real time |

Notes are generated from the reference transcript, so transcription errors don't blur the note score.
The judge is the same model family that writes the notes, which can flatter them; 5 notes should also be checked by hand.

## Results

<!-- primock:start -->
### PriMock57

Not run yet.
<!-- primock:end -->

<!-- hinglish:start -->
### Self-recorded Hinglish clips

Not run yet.
<!-- hinglish:end -->

<!-- rag:start -->
### Lab report Q&A

Not run yet.
<!-- rag:end -->

---

---

## Early observation: Hinglish transcription settings (19 Nov 2026)

**One 21-second self-recorded mock consultation. Not a benchmark.** GTX 1650, int8_float16.

Spoken (roughly): *"Haan bataiye, kya problem hai aapko?" / "Doctor sahab, mujhe teen din se fever ho raha hai, sar dard bhi ho raha hai, aur loose motion ki problem bhi hai." / "Koi medicine liya aapne?" / "Haan, paracetamol liye thi, thoda aaram mila usse."*

| Model | Prompt | Language | Script | Time | Notable errors |
|---|---|---|---|---|---|
| small | none | hi / auto | Devanagari | 3.4–5.4s | "paracetamol li thi" → "प्रारा सिब्टमाल लीती", "loose motion" → "लुज मूशिन", "sar dard" → "सर्धद" |
| small | none | en | English (translated) | 1.6s | Clinical facts right, but it is a translation, not a transcript |
| small | medical | hi / auto | Roman Hinglish | 1.7–2.1s | Dropped "Haan bataiye"; "Haan paracetamol li thi" → "Kaya paracetamol liye aapne?" (meaning changed) |
| medium | medical | hi / auto | Devanagari | 6.9–7.7s | Meaning right; "परासेटमाल", "लूज़ मोश्यं" |

**Takeaways**
- The medical prompt (Roman Hinglish with English drug/symptom names) switched the output script to Roman and fixed the drug and symptom names.
- `medium` ignored the prompt's script and stayed in Devanagari, at about 4x the time.
- Chosen default: `small` + medical prompt + `language="hi"`.
- Open risk: `small` can still flip meaning on short replies; the Hinglish evaluation measures this on more clips.
