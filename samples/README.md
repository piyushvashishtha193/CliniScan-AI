# Samples

- `sample_lab_report.pdf`: a made-up lab report (fictional patient "Ramesh Sharma") for trying report Q&A. Add a patient, upload it under *Patients & reports*, then ask e.g. "HbA1c kitna hai?" or "Is haemoglobin low?".
- `sample_lab_report_scan.pdf`: the same report as a tilted, noisy scan without a text layer, for trying the OCR.
- `sample_lab_report_hindi_scan.pdf`: a made-up report in Hindi (fictional patient "सुनीता वर्मा"), also as a poor scan.
- `demo_consultation.wav` (create with `python -m eval.demo_clip`): 75 seconds of a PriMock57 mock consultation. PriMock57 by Babylon Health, CC BY 4.0, https://github.com/babylonhealth/primock57
- `demo_transcript.json` (create with `python -m eval.demo_transcript`): the real Whisper and pyannote output for that recording, used by the light version online. Same source and licence.
- `demo_hinglish.wav` (create with `python -m eval.demo_hinglish_clip`): a made-up 70 second Hinglish visit for the light version, with a woman as the patient. Both voices are computer voices from Gemini, so it shows the app but says nothing about accuracy in a real clinic.
- `demo_hinglish.json`: the real Whisper and pyannote output for it, made the same way as `demo_transcript.json` but with Whisper `medium`. The app's default is `small`, which is about four times faster and makes more mistakes in Hindi. `WHISPER_MODEL_SIZE=medium` switches the full app to it; its text ends up in lower case, where the masking misses a few more names.
