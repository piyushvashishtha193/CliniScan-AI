"""
Make the Hinglish demo recording with Gemini's Hindi voices: a woman as the patient, a man as the doctor.
The conversation is made up and the voices are computer voices, so it is for the demo, not for evaluation:
real clinic audio is much harder.

    python -m eval.demo_hinglish_clip      (needs GEMINI_API_KEY)
    python -m eval.demo_transcript

The Hindi is in Devanagari because the voices read Roman Hindi badly.
"""

import base64

import httpx

from app.core.config import GEMINI_API_KEY

OUT = "samples/demo_hinglish.wav"
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODEL = "gemini-3.8-flash-tts"
VOICES = {"Doctor": "Charon", "Patient": "Sulafat"}
STYLE = {"Doctor": "calm Indian doctor, natural clinic pace", "Patient": "tired middle-aged Indian woman, natural pace"}

# Fits the demo patient Sunita Verma in app/db/demo.py: 45, type 2 diabetes, allergic to penicillin.
DIALOGUE = [
    ("Doctor", "नमस्ते, बैठिए। बताइए, क्या problem है?"),
    ("Patient", "नमस्ते doctor. मेरा नाम सुनीता वर्मा है। मुझे दो हफ्ते से बहुत कमज़ोरी लग रही है, और बार बार प्यास लगती है।"),
    ("Doctor", "आपको रात को पेशाब के लिए कितनी बार उठना पड़ता है?"),
    ("Patient", "तीन चार बार। और वज़न भी थोड़ा कम हो गया है।"),
    ("Doctor", "आपको sugar है ना? कौन सी दवाई चल रही है?"),
    ("Patient", "हाँ, Metformin 500, दिन में दो बार। लेकिन पिछले महीने मैं कई बार लेना भूल गई।"),
    ("Doctor", "किसी दवाई से allergy है?"),
    ("Patient", "हाँ, penicillin से। शरीर पर rash हो जाते हैं।"),
    ("Doctor", "बुखार, चक्कर या सीने में दर्द?"),
    ("Patient", "नहीं, बस थकान रहती है।"),
    ("Doctor", "आपका BP 130 by 80 है। लगता है sugar control में नहीं है। Metformin 500 रोज़ दो बार लीजिए, खाने के बाद। "
               "HbA1c और fasting sugar का test करवा लीजिए। मीठा कम कीजिए, और रोज़ तीस minute walk कीजिए।"),
    ("Patient", "ठीक है doctor. Report आने पर phone करूँ?"),
    ("Doctor", "हाँ, अपना phone number बता दीजिए।"),
    ("Patient", "नौ आठ सात छह पाँच, चार तीन दो एक शून्य।"),
    ("Doctor", "ठीक है। एक हफ्ते बाद report लेकर आइए।"),
]


def main():
    if not GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY is missing in .env")
    turns = [{"type": "text", "text": text,
              "annotations": [{"type": "speech_metadata", "speaker": who, "style": STYLE[who]}]} for who, text in DIALOGUE]
    reply = httpx.post(URL, headers={"x-goog-api-key": GEMINI_API_KEY}, timeout=120, json={
        "model": MODEL, "store": False,
        "input": [{"type": "user_input", "content": turns}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": {"speakers": [{"speaker": s, "voice": v} for s, v in VOICES.items()]}},
    })
    if reply.is_error:
        raise SystemExit(f"Gemini answered {reply.status_code}: {reply.text[:300]}")
    [audio] = [part["data"] for step in reply.json()["steps"] for part in step.get("content") or [] if part.get("type") == "audio"]
    with open(OUT, "wb") as f:
        f.write(base64.b64decode(audio))
    print(f"Wrote {OUT}.")


if __name__ == "__main__":
    main()
