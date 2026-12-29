# Deploying the demo

The public demo is a **light version** on Streamlit Community Cloud (free). The full app, with Whisper and
pyannote, runs locally or in Docker.

| | Full app | Light version (`LIGHT_MODE=true`) |
|---|---|---|
| Recording | yes | up to 90 seconds, 5 per visitor; **the recording goes to Gemini**, and the page says so first |
| Audio upload | yes | hidden |
| Speech to text, separating the voices | live | by Gemini for visits recorded there; for the samples done earlier on a laptop, saved in `samples/demo_*.json`, one for each demo patient (the page says so) |
| Masking names and IDs, Doctor/Patient, note, allergy check, prescription, patient instructions | live | live |
| Lab report Q&A, with OCR for scans | live | live, up to 5 MB and 5 pages per report |
| Search model | bge-small with torch | bge-small int8 with onnxruntime |
| Requirements | `requirements.txt` | `ui/requirements.txt` |

## Why two requirements files

Streamlit Cloud installs the first dependency file it finds: first in the folder of the app's start file
(`ui/`), then in the main folder ([docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)).
So `ui/requirements.txt` is used there, and `requirements.txt` stays for the full app.

## Memory

Streamlit gives an app between 690 MB and 2.7 GB. Measured on Windows with the light version (Linux can differ a little):

| After | Memory |
|---|---|
| Start | 163 MB |
| Name masking loaded | 254 MB |
| Search model loaded, PDF report added | 345 MB |
| Reading a scan in English | 411 MB, with a short peak of 501 MB |
| Reading a scan in Hindi | 427 MB, with a short peak of 541 MB |
| Two visitors reading a scan at the same moment | 428 MB, with a short peak of 554 MB |
| The same with a 5-page scan and a 50 megapixel photo | short peak of 593 MB |

What keeps it low:

- the int8 search model: about 100 MB less than the full one, same lines found for all 25 eval questions
- finding text on a smaller copy of a scan: the peak was 1,081 MB before, all 26 eval rows still correct
- one scan at a time: the second visitor sees that another scan is being read, and theirs starts when it is finished
- large photos are made smaller while they are opened, and page pictures are kept as small JPEGs until the scan is saved

These are real memory (RSS). Task Manager can show about 1 GB more as "commit": `faiss` reserves it but doesn't use it.

## Put it online

1. Push the code to GitHub. `.env`, `data/` and `private/` are git-ignored: check with `git ls-files .env data private`,
   which must print nothing.
2. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app**, then
   **Yup, I have an app**.
3. Repository `piyushvashishtha193/CliniScan-AI`, branch `main`, main file path `ui/streamlit_app.py`. Pick an app URL.
4. **Advanced settings**: Python 3.12, and paste this under **Secrets** with your own key:

   ```toml
   GEMINI_API_KEY = "your-key"
   LIGHT_MODE = "true"
   DEMO_MODE = "true"
   TZ = "Asia/Kolkata"
   DOCTOR_NAME = "Dr. A. Sharma"
   DOCTOR_DEGREE = "MBBS, MD (Medicine)"
   DOCTOR_REG_NO = "DEMO-12345"
   CLINIC_NAME = "CliniScan Demo Clinic"
   ```

   Streamlit also passes these to the app as environment variables, which is where the app reads its settings.
   Don't use a real doctor's name or registration number.
5. **Save**, then **Deploy**. The first start takes a few minutes.

Every push to `main` updates the live app, but **reboot it after a change in `app/`**: open **Manage app** (bottom right), then
**Reboot app**. Without that the pages are new while the old code in `app/` (masking, notes, demo patients) keeps running.
To check, write the demo note for Sunita Verma and open **What was sent to the AI**: it must show `<PERSON_1>` and `<PHONE_1>`.

## Good to know

- The app **sleeps after 12 hours without visitors**. Open it before showing it to someone and press
  "Yes, get this app back up!" if asked.
- The server is in the United States, and Streamlit Cloud switches its own usage statistics on. Masking runs on that
  server, before Gemini writes the note. A visit recorded there goes to Gemini as it is. So it is only for made-up patients, and the page says so.
- Every visitor gets a private copy with made-up patients, gone after a refresh.
- All visitors share your Gemini key and its free quota. Use a separate key for the demo, without billing, so nobody can
  cost you money. You can delete it any time in Google AI Studio.
- If the page says it has gone over its resource limits: **Manage app** (bottom right) → **Reboot app**.

## Make the saved results again

When Gemini is busy, the demo shows results from `samples/saved_results.json`. After changing a prompt, a demo transcript, Sunita's ready-made draft or a sample report:

```bash
python -m eval.demo_saved      # about 30 calls of Gemini
```

Read the file before you commit it. `tests/test_busy.py` fails if it doesn't fit the samples any more.

## Make the demo transcript again

After changing a speech model or its settings:

```bash
python -m eval.demo_clip --data data/primock57 --id day1_consultation01 --seconds 75   # only if the clip is missing
python -m eval.demo_transcript
```

## Try the light version on your own computer

```bash
python -m venv venv-light
venv-light\Scripts\activate              # Linux/macOS: source venv-light/bin/activate
pip install -r ui/requirements.txt
set LIGHT_MODE=true
set DEMO_MODE=true
streamlit run ui/streamlit_app.py
```

In PowerShell write `$env:LIGHT_MODE="true"` instead of `set LIGHT_MODE=true`.

## Full app in Docker

```bash
docker build -t cliniscan .
docker run --rm -p 8501:8501 -p 8000:8000 --env-file .env cliniscan
```

This needs a server with several GB of memory. Set an `API_KEY` before exposing the API. The first recording takes longer, because
the speech models are downloaded then; add `-v cliniscan-data:/app/data` to keep them and the database.

GitHub builds the image after every change to the app, and then uses it: it transcribes the demo recording, reads the sample scan, masks
a sentence, makes a PDF, and checks that the API and the web app answer ([docker.yml](../.github/workflows/docker.yml)).
