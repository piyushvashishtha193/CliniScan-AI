# Samples

- `sample_lab_report.pdf`: a made-up lab report of the demo patient Ramesh Gupta, 62, for trying report Q&A. Open *Lab reports* for him, add it, then ask e.g. "HbA1c kitna hai?" or "Is haemoglobin low?".
- `sample_lab_report_scan.pdf`: the same values as a tilted, noisy scan without a text layer, for trying the OCR. It is printed for another made-up patient, "Ramesh Sharma", so the app warns that it may be the wrong patient.
- `sample_lab_report_hindi_scan.pdf`: a made-up report in Hindi (fictional patient "सुनीता वर्मा"), also as a poor scan.
- `saved_results.json` (create with `python -m eval.demo_saved`): real results of the AI for the three demo visits, and for the example questions about the three sample reports. The online demo shows them, and says so, when the AI is busy.
- `demo_consultation.wav` (create with `python -m eval.demo_clip`): 75 seconds of a PriMock57 mock consultation. PriMock57 by Babylon Health, CC BY 4.0, https://github.com/babylonhealth/primock57
- `demo_transcript.json` (create with `python -m eval.demo_transcript`): the real Whisper and pyannote output for that recording, used by the light version online. Same source and licence.
- `demo_hinglish.wav` and `demo_ramesh.wav` (create with `python -m eval.demo_hinglish_clip`): made-up 70 second Hinglish visits of the demo patients Sunita Verma and Ramesh Gupta for the light version. All voices are computer voices from Gemini, so they show the app but say nothing about accuracy in a real clinic.
- `demo_hinglish.json` and `demo_ramesh.json`: the real Whisper and pyannote output for them, made the same way as `demo_transcript.json` but with Whisper `medium`. The app's default is `small`, which is about four times faster and makes more mistakes in Hindi. `WHISPER_MODEL_SIZE=medium` switches the full app to it; its text ends up in lower case, where the masking misses a few more names. In Ramesh's visit two men talk, and pyannote put some short answers into the doctor's turn.
