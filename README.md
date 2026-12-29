# CliniScan AI

**CliniScan listens to the doctor and patient, and writes the doctor's notes.** The doctor checks the notes, approves them and prints the prescription. It works in English, Hindi and Hinglish.

It also writes simple instructions for the patient, answers questions about lab reports, and warns when a prescribed medicine clashes with an allergy.

**[Try the live demo](https://cliniscanai.streamlit.app/)** with made-up patients, or be the doctor and record a consultation there. It may take a minute to wake up.

**Demo video:** coming soon <!-- put the video link here -->

> Portfolio project, not a medical device. Every note is a draft until a doctor approves it.

## Key results

| Tested | Result |
|---|---|
| Facts in the note that the conversation supports | 450 of 464, in 20 mock consultations |
| The real doctor's key points that are in the note | 86%, same consultations |
| Words the speech-to-text got wrong, in English | 22% (15.7% without "um" and "uh") |
| Facts in the notes from three real Hinglish recordings | 33 of 36 |
| Questions about made-up lab reports | 30 of 30 right, 5 of them "not found" |

The notes were written from typed transcripts, so speech mistakes don't count there, and an AI judge scored them. The 10 consultations used to improve the app are not in these numbers. **Hinglish was tested on three short recordings only.** Everything is explained in [docs/EVALUATION.md](docs/EVALUATION.md).

## Screenshots

| | |
|---|---|
| ![Home of the live demo](docs/images/home.png) | ![Conversation next to the note](docs/images/review.png) |
| ![Prescription](docs/images/prescription.png) | ![Question about a lab report](docs/images/reports.png) |

## How it works

```mermaid
flowchart TB
    subgraph before ["On the clinic's computer"]
        direction LR
        A["Speech to text<br/>Faster-Whisper"] --> B["Who said what<br/>pyannote"] --> C["Hide names, phones, IDs<br/>Presidio and own rules"]
    end
    subgraph cloud ["Google's cloud"]
        D["Write the note<br/>Gemini"]
    end
    subgraph after ["On the clinic's computer again"]
        direction LR
        E["Check format and allergies<br/>rules, no AI"] --> F["The doctor corrects<br/>and approves"] --> G["Prescription and<br/>patient instructions"]
    end
    before -- "only text with names hidden" --> cloud
    cloud -- "draft note" --> after
```

1. **Record.** The patient agrees first. Faster-Whisper turns the speech into text and pyannote separates the voices.
2. **Hide.** Names, phone numbers, IDs and addresses are masked before any text goes to the AI.
3. **Draft.** Gemini, or a small model on your own computer, works out who the doctor is and writes the note. Code checks its format and puts the real names back.
4. **Check.** The doctor corrects and approves it, and can see where each line was said. The app warns about allergies and about a possible wrong patient.
5. **Print.** A prescription as PDF, and instructions in Hinglish or English.

Lab reports can be PDFs, scans or photos. Answers come only from the open patient's reports and name the page.

Built with Streamlit, FastAPI, SQLite and FAISS. Decisions and trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limits

- **Not for real patients.** Google's terms don't allow its Gemini API in clinical practice, and there are no user accounts.
- **Hinglish:** tested on three short recordings only. The speech model still changes words, and can change the meaning of a short reply.
- **Masking is not perfect.** It hid 84 of 85 names in normal text, 78 of 85 in lower case, and 68 of 90 Hindi places completely.
- **The local model is private but weak.** About 1 in 4 facts was wrong, including doses nobody had said.
- **The allergy check** reads the whole plan, but knows common drug groups and brands only, and can't see a medicine that the note left out.
- **The wrong-patient warning** works only if the patient says their name.
- **Scans:** printed English and Hindi, no handwriting. Tested on made-up reports only.
- **The live demo listens differently.** Its server is too small for the speech models. Its samples were turned into text earlier, and the Hinglish ones have computer voices. If you record a consultation there, the recording itself goes to Gemini. When the AI is busy, the samples show results saved earlier, and the page says so.

All limits with their numbers: [docs/LIMITS.md](docs/LIMITS.md).

## How to run

You need Python 3.12, a Gemini key and a Hugging Face token. A GPU is optional.

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # add GEMINI_API_KEY and HUGGINGFACE_TOKEN
streamlit run ui/streamlit_app.py
```

To tell the speakers apart, also accept the terms of [pyannote community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).

Local mode, REST API, Docker and tests: [docs/SETUP.md](docs/SETUP.md). Putting a demo online: [docs/DEPLOY.md](docs/DEPLOY.md).

## Author

Piyush Vashishtha · B.Tech Bioinformatics, Amity University Rajasthan (2027)
[GitHub](https://github.com/piyushvashishtha193) · [LinkedIn](https://linkedin.com/in/piyushvashishtha)
