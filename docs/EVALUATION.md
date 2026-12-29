# CliniScan AI: Evaluation

The main numbers in this file come from `eval/run_eval.py`; the other sections say how they were measured. Raw per-consultation results are in `eval/results/`.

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
| WER without fillers | Same, for the words that carry meaning | Without "um" and "uh", and with one spelling for words like ok/okay |
| CER | Same, per character | Fairer for Roman Hindi, where spellings vary (kya / kyaa) |
| DER | Share of time with the wrong / missing / extra speaker | `pyannote.metrics`, 0.25 s collar |
| Role accuracy | Share of speech time with the correct Doctor/Patient label | Our own metric: DER ignores names, this catches swapped roles |
| Faithfulness | Share of note facts supported by the transcript | LLM judge lists the note's facts and must quote the words behind each one. Code checks that the quote is in the transcript, and that a plan item was said by the doctor |
| Unsupported facts / note | Count of facts not in the transcript (possible hallucinations) | Same judge |
| Key-point recall | Share of the real doctor's highlights covered by our note | Same judge, PriMock57 `highlights` |
| Scanned rows, value correct | OCR kept the right value next to the right test | Compared with the known table |
| Answered correctly | Every expected value is in the answer, or it says "not found" when the report doesn't have it | By rule, no LLM judge: lab answers are exact values |
| Real-time factor | Pipeline seconds per second of audio | Below 1 = faster than real time |

Notes are generated from the reference transcript, so transcription errors don't blur the note score.
The judge is the same model family that writes the notes, which can flatter them. The first version, asked only for "supported: yes or no",
gave all 10 notes 100%. Reading 5 of them against the conversations (01, 04, 07, 08 and 10; done by another AI model, not by a clinician)
showed 4 wrong facts and 2 missing key points that it had passed. The current judge has to quote its evidence, and finds all of them.
After a change to the judge, `python -m eval.run_eval rejudge` scores the saved notes again.

## Results

<!-- primock:start -->
### PriMock57 (2026-12-28)

| Metric | Value |
|---|---|
| dataset | PriMock57 |
| consultations | 10 |
| whisper | small |
| medical prompt | True |
| llm | gemini |
| judge | gemini |
| wer | 23.0% |
| wer without fillers | 16.5% |
| der | 19.7% |
| role accuracy | 91.9% |
| faithfulness | 98.4% |
| unsupported facts per note | 0.20 |
| key point recall | 96.3% |
| real time factor | 0.39 |

Raw results: `eval/results/primock_2026-12-28.json`
<!-- primock:end -->

These are the first 10 consultations of PriMock57, 98 minutes, with Whisper `small` on a GTX 1650 and `gemini-3.1-flash-lite` (a few answers came from its
backup model). Since 29 Dec the app uses Whisper `medium`; only the word errors were measured again with it. The range is the best and the worst consultation.

| | Result |
|---|---|
| Words wrong, missing or added (WER) | 21.8% (17–28%) with `medium`, 23.0% (16–27%) with `small` |
| The same without "um" and "uh", and with "ok" = "okay" | 15.7% (11–24%) with `medium`, 16.5% (13–20%) with `small` |
| Time given to the wrong speaker, missed or added (DER) | 19.7% (13–24%) |
| Speech time with the right Doctor/Patient label | 91.9% (88–97%) |
| Facts in the note that the conversation supports | 98.4% per note; 2 of 132 facts were wrong |
| Real doctor's key points that are in the note | 96.3% |
| Speed | 1 minute of audio takes 23 seconds |

The note prompt was improved on these 10, so the note scores of 20 others (consultations 11-30) are fairer. They were measured again on 29 Dec, after
the last change to the note prompt:

| Consultations 11-30 | Notes of 28 Dec | Prompt of 29 Dec |
|---|---|---|
| Facts that the conversation supports | 452 of 461 (97.9% per note) | **450 of 464** (97.1% per note) |
| Real doctor's key points that are in the note | 77.6% | **86.3%** |

Missed were for example "nil allergies", "non smoker", "looks well" and "visual aura". On the first 10, the new prompt and the same judge gave 264 of 281
facts (93.9% per note) and 92.3% of the key points.

Both columns have the same judge, the backup model `gemini-3.5-flash-lite`. The main model listed only 291 facts for the 442 lines of the new notes and called
none of them wrong, so its score would look better than it is. Both models found all of 10 mistakes that were hidden in the notes for a test. On 28 Dec the old notes
had got 418 of 427 and 80.8%; which model judged them then is not known. The 14 facts called wrong were read again (by an AI, not a
clinician): 10 had been said, and 4 are doubtful, like "chest tightness" when the patient answered "it might be, I'm not sure".

<!-- hinglish:start -->
### Self-recorded Hinglish clips

Not run yet.
<!-- hinglish:end -->

## Real Hinglish recordings (29 Dec 2026)

Three visits of 45 to 62 seconds with two voices, read from a script and recorded with a phone: fever, back pain with a Brufen allergy, and diabetes. For each
visit 12 facts from the script were looked up in the note by an AI, not a clinician. The backup model wrote the notes.

| | Before | After |
|---|---|---|
| Speech model and prompt | `small`, a list of words | `medium`, a piece of conversation |
| Written as Hinglish, not translated into English | 1 of 3 | 3 of 3 |
| Facts right in the note: fever | 11 of 12 | 11 of 12 |
| Back pain | 5 of 12 | 11 of 12 |
| Diabetes | 9 of 12 | 11 of 12 |
| Warning if the doctor writes Combiflam for the patient with the Brufen allergy | no ("diffen") | yes |

Before, "kamar mein dard" (back pain) became "fever", and "laal daane" (rash) became "headache". The prompt was chosen on these three recordings, so new ones may do
worse. Brufen and Combiflam are in the prompt; without them `medium` still heard Brufen, `small` heard "defen". Still wrong after: the temperature of 102, the rash,
and "burning" for tingling feet.

<!-- rag:start -->
### Lab report Q&A (2026-12-28)

| Metric | Value |
|---|---|
| dataset | Lab report Q&A |
| questions | 30 |
| llm | gemini |
| Scanned rows where the value was read correctly | 26 of 26 |
| Scanned rows read perfectly, with unit and range | 26 of 26 |
| Answer is in the retrieved excerpts | 25 of 25 |
| Answered correctly | 25 of 25 |
| Cited the excerpt with the value | 25 of 25 |
| Said "not found" when it isn't in the reports | 5 of 5 |

Raw results: `eval/results/rag_2026-12-28.json`
<!-- rag:end -->

---

---

## Notes: only what the doctor said (28 Dec 2026)

The first run had 5 wrong facts in 130, all in the plan: "eat light foods", "rest" and "continue vaping" were things the patient
already did, and "regular" had become "as needed" for two medicines. Now the model first copies the doctor's own instructions, and builds
the plan only from those (`doctor_orders` in `app/services/notes.py`).

| Test | Before | After |
|---|---|---|
| Notes with one of these mistakes, 4 consultations written 4 times each | 3 of 16 | 0 of 16 |
| Wrong facts, consultations 1-10 (used to improve the prompt) | 5 of 130 | 3 of 156 |
| Wrong facts, consultations 11-30 (not used) | 6 of 362 | 6 of 343 |

On the 20 others the mistake didn't happen before either, so there the change made no difference. Read by hand, most of those 12 were the judge
being too strict. The first attempt at this fix doubled two doses ("two tablets a day" became "2 tablets, twice a day"), so the prompt now
says what a dose is, and every dose in the 30 notes was compared with the doctor's words.

## Hindi scans (28 Dec 2026)

Made-up lab reports in Hindi and in Hindi mixed with English, in four fonts, each as a clean page and as a poor scan (tilted, grey, noisy):
24 pages with 168 table rows, and 8 pages with sentences.

| | Before | With the Hindi model |
|---|---|---|
| Value, unit and range right | 84 of 84 on the half that was compared | 168 of 168 |
| Test name right (at least 85% of its letters) | 8 of 84 on the half that was compared | 168 of 168, 143 without any mistake |
| Sentences right (at least 95% of the letters) | none | 32 of 32 |
| Questions about two poor Hindi scans answered correctly (Gemini) | - | 16 of 16 |
| English pages read exactly as before | | 44 of 44, from clean to very noisy |

It also read a sideways page, a photo taken at an angle with a shadow, and scans tilted by 3 degrees. These reports were drawn by a computer: real
ones have stamps, folds and other fonts, and have not been tested.

## Local model (28 Dec 2026)

The same 10 PriMock57 consultations, with the notes written by Ollama `qwen2.5:3b` and judged in the same way.

| | Gemini | Local, `qwen2.5:3b` |
|---|---|---|
| Wrong facts | 3 of 156 | 31 of 131 |
| Faithfulness, mean per note | 98.2% | 74.7% |
| Key points | 90.7% | 81.0% |
| Seconds per note | about 2-5 | 43 (GTX 1650) |

Typical mistakes are doses and times nobody said ("1 tablet, twice a day") and the patient's own remedies as advice. A few of the 31 are
the judge counting an empty field. This is a very small model; a bigger one doesn't fit the 4 GB GPU next to Whisper.

## Where it was said (28 Dec 2026)

`python -m eval.sources_eval` takes the 10 notes of the last PriMock57 run and adds six lines from another patient's note to each.
These numbers are from the notes before the rule about missed medicines (below).

| | Result |
|---|---|
| Lines of the note that got a place in the conversation | 228 of 228 |
| 50 random ones, read (by an AI, not a clinician) | 50 in the right place |
| Lines from other patients: "not found" | 46 of 60 |
| Lines from other patients: "the conversation says the opposite" | 8 of 60 |
| Lines from other patients that got a source | 6 of 60: 4 are true for this patient too ("pink urine"), 2 only partly ("weakness" for "a little run-down") |

At first the model gave a symptom as said when the patient had denied it ("Any vomiting?" "No."). Now it has to answer "said" or "opposite" for
each line. It then sometimes called "Denies fever or vomiting" or "No complaints of chest pain" the opposite of the patient's "no", so the rule was
made clearer on 29 Dec. With that rule, on the main model:

| | Right |
|---|---|
| Lines of the same 10 notes | 227 of 227 (226 with the rule of 28 Dec) |
| Lines of five new notes of Ramesh's demo visit | 72 of 72 |
| "No complaints of chest pain, shortness of breath, or dizziness", two more true lines and six real opposites in that visit, 5 times | 45 of 45 |
| Two made-up visits with true lines and real opposites ("No fever" when there was fever), 3 times each | 66 of 66 |

In the first two rows "right" means that a line got a place and wasn't called the opposite; the places were not read again.
Of the 60 lines from other patients it now calls 9 the opposite, gives 6 a source, and doesn't find 45.

In 15 of 22 answers about one made-up visit the model gave the text of a line instead of its number, which the app took for a busy AI; now it
accepts both.

The local model `qwen2.5:3b` pointed to the wrong sentence for 12 of 20 lines of a short visit, so this is off in local mode.

## Missed, stopped or changed medicines (28 Dec 2026)

In the Hinglish demo the patient says that she often forgot her Metformin last month, and the note left it out. Now it is written next to
the medicine. Each demo visit was written 5 times before and after:

| | Before | After |
|---|---|---|
| Sunita's note mentions the missed doses | 0 of 5 | 5 of 5 |
| The English visit, where no medicine is mentioned, gets one | 0 of 5 | 0 of 5 |
| Ramesh's note says that he stopped amlodipine, with no allergy and no other new medicine than telmisartan | not made yet | 5 of 5 (backup model) |
| Wrong facts, PriMock57 consultations 1-10 | 3 of 156 | 2 of 132 |
| Key points, consultations 1-10 | 90.7% | 96.3% |
| Wrong facts, consultations 11-30 | 6 of 343 | 9 of 427 |
| Key points, consultations 11-30 | 83.7% | 80.8% |

Differences this small are chance: the same notes get slightly different scores each time. Examples in the rule were copied into notes ("stopped a
week ago" when the patient had said two weeks), so it has none. A medicine that "didn't help" can still be called stopped (1 of 6).

## What the visit is mainly about (29 Dec 2026)

In the demo Ramesh comes back about his blood pressure, but the doctor first asks about his knee, which is better. Every note put the knee first.
Now the main complaint is the problem that the doctor examines, treats or changes something for today:

| | Before | After |
|---|---|---|
| Ramesh's main complaint is his blood pressure, main model | 0 of 6 | 5 of 5 |
| The same, backup model | 0 of 2 | 3 of 4 |
| Wrong facts, PriMock57 consultations 1-10 (judged by the backup model) | 11 of 253 | 17 of 281 |
| Key points, consultations 1-10 | 48 of 52 | 48 of 52 |

The difference in wrong facts is chance or close to it: the notes from before got 9 of 256 when they were judged again. With two earlier wordings of
the rule, the main complaint of 31 other visits (30 of PriMock57 and Sunita's) stayed the same.

Two other sentences were tried and not kept. "Begin with the main problem and what was done about it" and a rule against medicines under "Advice" both
made the note of one visit list codeine as prescribed (5 of 7 and 4 of 4 notes), which the doctor had only offered. Without them it was 1 of 6.

## The patient's name (28 Dec 2026)

In 57 PriMock57 consultations (typed transcripts) the check found the patient's name in 41, all correctly. In some of the others the name was
never said, or was removed from the transcript. The rules were improved on these consultations. On 24 made-up Indian clinic sentences written
afterwards it found 11 of 12 names and took none of the 12 other sentences for a name.

## Speaker labels: the faster setting (28 Dec 2026)

pyannote moves its 10 second window on by 10% each time; the app uses 20% (`DIARIZATION_STEP=0.2`), which is half the work.
DER on four of the consultations above, with the same code:

| Step | 01 | 03 | 08 | 09 | Mean |
|---|---|---|---|---|---|
| 0.1 (pyannote's default) | 21.4% | 14.9% | 24.8% | 20.5% | 20.4% |
| 0.2 (the app) | 21.0% | 14.6% | 21.0% | 20.4% | 19.2% |

So the faster setting costs nothing here.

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
