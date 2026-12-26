# Deploying the demo

Target: a public Hugging Face Space running the Docker image on the free CPU tier.
Whisper and pyannote are slow on CPU, so the demo is meant for short clips (about a minute).

## 1. Check the image locally first

```bash
docker build -t cliniscan .
docker run --rm -p 8501:8501 -p 8000:8000 --env-file .env cliniscan
```

Open http://localhost:8501, run the demo clip, ask a question about `samples/sample_lab_report.pdf`.

## 2. Make a demo clip

```bash
python -m eval.demo_clip --data data/primock57 --id day1_consultation01 --seconds 75
```

This writes `samples/demo_consultation.wav` (PriMock57, CC BY 4.0: credit Babylon Health in the README).

## 3. Create the Space

1. huggingface.co → New Space → SDK: **Docker** → Blank → CPU basic (free).
2. Settings → Variables and secrets → add secrets `GEMINI_API_KEY` and `HUGGINGFACE_TOKEN`.
   Add variables `WHISPER_MODEL_SIZE=small`, `WHISPER_DEVICE=cpu`, `WHISPER_COMPUTE_TYPE=int8`, `DEMO_MODE=true`
   (every visitor gets a private copy with made-up patients and a banner asking not to enter real data) and a secret `API_KEY`.
3. The Space repo needs a README header telling it which port to open. Put this at the top of the README
   **in the Space repo only** (not in GitHub):

```yaml
---
title: CliniScan AI
emoji: 🩺
colorFrom: green
colorTo: red
sdk: docker
app_port: 8501
pinned: false
---
```

4. Push the code to the Space:

```bash
git remote add space https://huggingface.co/spaces/<your-username>/cliniscan-ai
git push space main
```

The first build takes a while (torch + models). The first request is slow while models download.

## 4. Notes

- Free Spaces sleep when idle and wipe `data/` on restart, so saved patients don't persist. That's fine for a demo.
- Every visitor uses your Gemini key, so the free quota is shared. Set a budget or quota limit on the key.
- Local (Ollama) mode won't work on the Space. The demo uses Gemini with redaction.
- Add the live link and a 2–3 minute demo video (record with OBS: upload clip → transcript → note → report question) to the README.
