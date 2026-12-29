# Architecture

## Flow

```
audio ──► transcription ──► diarization ──► alignment ──► redaction ──► roles ──► SOAP note ──► doctor review ──► SQLite
          Faster-Whisper     pyannote        word→speaker   Presidio +    LLM      LLM (JSON,       edit + save,      + PDF
          small, int8                         by overlap     Indian regex           validated)       marked reviewed

lab report PDF ──► pdfplumber ──► line chunks ──► bge-small ──► FAISS index (one per patient)
question ──► that patient's index ──► top chunks (redacted) ──► LLM answer with cited pages
```

In the UI a finished recording is saved straight away as a **draft**; the doctor opens it from Home or *Notes to approve*, edits the note next to the transcript, and approves it. The prescription and the patient instructions are made from the approved note.

Lab reports have their own page. It always starts with the choice of the patient, unless it is opened from a patient's record or a visit; with another patient, the last question and answer are gone. A patient's record lists the visits and the reports:

![Patient record with all visits and a list of the lab reports](images/patient.png)

`app/services/pipeline.py` runs the consultation steps. The Streamlit UI and the FastAPI routes both call it, so they can't drift apart.

## Modules

| Path | Responsibility |
|---|---|
| `app/core/` | Settings from `.env`, logging, per-stage latency log |
| `app/services/transcription.py` | Whisper model loading (GPU with CPU fallback) and transcription with word timestamps |
| `app/services/romanize.py` | Devanagari → Roman Hinglish for Whisper output |
| `app/services/diarization.py` | pyannote speaker turns |
| `app/services/alignment.py` | Words to speakers, merged into utterances |
| `app/services/roles.py` | Which speaker is the doctor |
| `app/services/redaction.py` | Masking identifiers, restoring them after the LLM call |
| `app/services/medicines.py` | Medicine names, so that the masking doesn't hide them |
| `app/services/indian_names.py` | Common Indian names and cities, compared by sound, for what spaCy misses |
| `app/services/identity.py` | Is this the right patient? Compares the name said in a recording or printed on a report with the open record |
| `app/services/llm.py` | Gemini / Ollama calls, retries, call trace |
| `app/services/notes.py` | SOAP prompt and validation |
| `app/services/sources.py` | For each line of the note, the lines of the conversation that say it |
| `app/services/rag.py` | Report ingestion, retrieval, cited answers |
| `app/services/cloud_listening.py` | Gemini writes down a recording, only in the light version online |
| `app/services/export.py` | Printable note and prescription PDFs (DRAFT watermark until approved) |
| `app/services/safety.py` | Prescribed medicines vs known allergies |
| `app/db/` | SQLite schema and queries |
| `app/api/` | REST API and the background job worker |
| `ui/` | Streamlit pages: home, new consultation, review, lab reports, patients, and "How it works" in the demo |
| `eval/` | Evaluation scripts |
| `tests/` | Unit tests and a check that every page opens (fake models, run in CI) |
| `docker/` | Start script and a test that uses the finished image |
| `samples/` | Demo recordings with their transcripts, made-up lab reports |

## Decisions

| Area | Choice | Reason | Trade-off |
|---|---|---|---|
| Speech-to-text | Faster-Whisper `medium`, int8; `small` without a graphics card | Fits on a 4 GB GPU (1 GB more than `small`). In a real recording `small` heard "defen" for Brufen | About a third slower than `small` for the whole visit |
| Hinglish | `language="hi"` + a piece of a Hinglish conversation with drug names as prompt | With a list of words as prompt Whisper translated two of three real recordings into English, and without one, drug names came out as garbled Devanagari | Can still change the meaning of short replies |
| Misheard medicines | Compared by sound with the names of the allergy check, only for the name of a medicine or an allergy; an allergy it doesn't know is shown to the doctor | "bufen" and "bruphem" gave no warning for Combiflam | Can't guess "diffen" |
| Speaker labels | Word-level overlap with pyannote's exclusive turns | Whisper often puts a question and its answer in one segment | Overlapping speech goes to one speaker |
| Speaker settings | At least 2 speakers; pyannote's window moves 2 s at a time instead of 1 s | Two similar voices were merged into one; speaker labels were most of the waiting time on a CPU | A recording of one person is split in two |
| Doctor vs patient | LLM reads the dialogue; fallback: most questions asked | Who speaks first isn't reliable | One extra LLM call |
| Privacy | Masking before every cloud LLM call; tags restored locally | Patient identifiers never leave the machine | spaCy's English NER is weak on Hinglish, so lists of common Indian names and cities (compared by sound), address words like "nagar" and "sector", phrases like "mera naam X hai" and the selected patient's name back it up |
| Local mode | Ollama `qwen2.5:3b` | Fully offline option that fits a 4 GB GPU | About 1 in 4 facts in its notes is wrong, so the page warns about them |
| Note format | Pydantic schema, JSON output, one retry on validation error | A note that can be stored, edited and checked | Free-text nuance is lost |
| Human in the loop | Every note is saved as a draft; the doctor edits and approves it next to the transcript | Clinical responsibility stays with the doctor | One more step per visit |
| Choosing the patient | *New consultation* always starts by asking for the patient, unless opened from a patient's page | A visit can't land in the previous patient's record by accident | One more click |
| Right patient | The name the patient gives, and the name printed on a report, are compared by sound with the open record. Only a warning | "Varma" and "Verma" are one name, "Ramesh" and "Rakesh" are two; a mother may give her own name | Says nothing if no name is said |
| Consent | A tick box for every visit, before the recorder can be used; the time is stored with the visit, and the API needs `consent=true` | Nobody should be recorded without knowing | It records what the doctor ticks, not what the patient said |
| Mixed-up speakers | One button swaps Doctor and Patient. The note is written again first, and both are saved in one step | The plan depends on who the doctor is, so the old note can't stay unnoticed; if the LLM is busy, nothing changes | Unapproved edits to the draft are lost (the page says so). An approved note is never rewritten |
| Where it was said | A separate LLM call after the note, only when asked for. It returns line numbers and "said", "opposite" or "missing"; the words shown always come from the stored conversation, and code checks that every number in the note line is in them | It can't change the note, and a made-up line stands out | One more LLM call; not in local mode, where the 3B model pointed to the wrong sentence for 12 of 20 lines |
| Loading models | One registry (`app/api/models.py`) for the UI and the API; the UI loads them in a background thread | The page is usable while Whisper and pyannote load | First recording may still wait for them |
| Patient instructions | Generated on request from the approved note's plan only, in Hinglish or English: the LLM rewords one line per item, and each line is checked for added numbers, times of day, conditions and urgency (a line that fails twice becomes the note's own words); every name found in the transcript is masked first; cleared if the note is edited later | Patients take home something they understand, never with a stale dose | One more LLM call |
| Script | Devanagari converted to Roman Hinglish after Whisper (rules + schwa deletion, and a list of English medical words so "एलर्जी" becomes "allergy"), Devanagari name rules kept as a backup | Masking rules, note prompt and doctor all see one script | Spellings are approximate ("bukhaar") |
| Allergy check | Drug groups + common Indian brands, against the patient record and allergies said in the visit. Those are also found in the conversation by rules, in case the LLM leaves one out (10 found in 57 real mock consultations, all correct); a clash has to be confirmed before approval; visit allergies are added to the record on approval | Catches the classic penicillin/Augmentin and sulfa/Septran mistakes | Not a full interaction database |
| Report Q&A | One FAISS index per patient, whole-line chunks, small exact-match boost | No cross-patient retrieval; values stay next to test names; each excerpt carries the report's date, so "latest" works | Dates are found by pattern; an unusual layout falls back to the upload date |
| Scanned reports | RapidOCR (models ship in the package), boxes grouped into rows after correcting page tilt; the doctor compares picture and text before saving | Paragraph-style OCR output separates "Haemoglobin" from "11.2" | A few seconds per page on CPU; printed text only. |
| Files that can't be used | Too large, too many pages, locked, damaged or without text: one sentence says what is wrong, the next what to do (`rag.ReportError`) | Visitors of the demo bring their own files | Streamlit refuses a file that is too large in the browser, so one line covers "too large" and "wrong type" |
| Several scans at once | One report with scans is read at a time; the others wait and see a message | Two at once need twice the memory, and the free server has little | A 5-page scan took 12 seconds on a laptop, and the next visitor waits that long |
| Hindi scans | A second small model (PP-OCRv5 Devanagari, 8 MB, in the repo) reads the same boxes when a page shows signs of Hindi, and its text is used only where it finds Hindi letters | English reports are read exactly as before (44 of 44 test pages identical), and the numbers still come from the stronger English model | About 2 more seconds for a page with Hindi. If the two models read a number in a line differently, the doctor is told to look. Digital Hindi PDFs work: their text is romanized |
| Light version online | `LIGHT_MODE`: the pipeline starts from a saved transcript of the demo recording; bge-small int8 through onnxruntime instead of torch | The free server has as little as 690 MB; Whisper, pyannote and torch need several GB | The page has to say that the samples were processed earlier |
| Recording in the light version | Gemini writes down the recording and labels the speakers in one call (`cloud_listening.py`); masking, note and checks are the same as in the full app. Silence is not sent | Visitors want to try their own voice, not only samples | The recording itself goes to Google, so the page asks for a made-up name first, and the full app never uses it |
| When the AI fails | Every AI step raises one error (`llm.AIError`) whose text is one sentence for the page; the details go to the log, and Streamlit's own error boxes are switched off | A raw error helps nobody at the page and can hold internals | In the full app you have to look in the log |
| A busy AI in the demo | Results saved by `eval/demo_saved.py` in `samples/saved_results.json`, used only for exactly the same input: the same conversation with its labels, only note lines that were there, the same plan, or an unchanged sample report as the only report (`services/saved.py`). After a 429 the next model is tried at once | A visitor sees what the app does even when the free limit is used up | The file has to be made again after a change to a prompt or a sample; a test checks that it still fits |
| Demo mode | A separate database folder per visitor (`database.workspace`) | One visitor can't see or delete another's data | Nothing is kept after a refresh |
| Storage | SQLite | Single clinic, zero setup | Move to Postgres for several users or machines |
| Long audio | Background job, one worker thread, state in SQLite | An HTTP request can't wait minutes; one GPU | A restart loses the running job; Celery/RQ at scale |

## Privacy

- The full app sends only masked text to Gemini (transcript for roles and notes, report excerpts and the question for Q&A; report file names are not sent). "See exactly what was sent to the AI" in the UI shows the transcript that was sent.
- The light version online is the exception: Gemini also hears a visit that is recorded there, because the server is too small for Whisper. The page says so before the microphone can be used.
- Name parts that are also Hindi words ("Lal" → *lal*, red) are only masked when capitalised, so clinical words survive.
- Streamlit usage statistics are switched off (Streamlit Community Cloud switches its own on, so the online demo is only for made-up patients); the API can require an API key.
- Real names are put back into the note on the local machine.
- Models that are already downloaded are loaded without asking huggingface.co for updates, and pyannote's usage statistics (the length of each recording) are off. In local mode the app contacts nothing but this computer.
- Audio files are deleted after processing.
- Durations and dates are not masked, because they are clinical information ("3 din se").
- Only mock and public data is used.
