# CliniScan AI: Evaluation

Proper benchmarks (WER, DER, note faithfulness on PriMock57 and self-recorded Hinglish clips) come in M5.
Until then this file only holds small, clearly labelled observations.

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
- Open risk: `small` can still flip meaning on short replies. M5 measures this on more clips.
