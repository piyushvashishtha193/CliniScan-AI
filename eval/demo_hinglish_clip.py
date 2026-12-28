"""
Make the Hinglish demo recordings with Gemini's Hindi voices, one for each of two demo patients in app/db/demo.py.
The conversations are made up and the voices are computer voices, so they are for the demo, not for evaluation:
real clinic audio is much harder.

    python -m eval.demo_hinglish_clip                  (all of them; needs GEMINI_API_KEY)
    python -m eval.demo_hinglish_clip demo_ramesh.wav  (only one)
    python -m eval.demo_transcript demo_ramesh.wav

The Hindi is in Devanagari because the voices read Roman Hindi badly.
"""

import base64
import sys
import wave

import httpx

from app.core.config import GEMINI_API_KEY

API = "https://generativelanguage.googleapis.com/v1beta"

# Sunita Verma: 45, type 2 diabetes, allergic to penicillin.
SUNITA = [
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
# Ramesh Gupta: 62, high blood pressure, no allergies. Comes back after the visit for his knee.
RAMESH = [
    ("Doctor", "नमस्ते रमेश जी, बैठिए। अब घुटने का दर्द कैसा है?"),
    ("Patient", "नमस्ते doctor साहब। घुटना अब काफ़ी ठीक है, सीढ़ी चढ़ने में भी दर्द कम हो गया है।"),
    ("Doctor", "बहुत अच्छा। और BP की दवाई रोज़ ले रहे हैं?"),
    ("Patient", "Amlodipine 5 ले रहा था, लेकिन उससे मेरे टखनों में सूजन आ जाती थी। इसलिए मैंने एक हफ्ते पहले बंद कर दी।"),
    ("Doctor", "दवाई बंद करने के बाद सूजन कम हुई?"),
    ("Patient", "हाँ doctor साहब, अब सूजन काफ़ी कम है।"),
    ("Doctor", "अच्छा। सीने में दर्द, साँस फूलना या चक्कर?"),
    ("Patient", "नहीं doctor साहब, ऐसा कुछ नहीं है।"),
    ("Doctor", "किसी दवाई से allergy है?"),
    ("Patient", "नहीं, मुझे कोई allergy नहीं है।"),
    ("Doctor", "आज आपका BP 156 by 94 है, यह ज़्यादा है। Amlodipine अब मत लीजिए। उसकी जगह मैं Telmisartan 40 mg लिख रहा हूँ, "
               "रोज़ एक बार लीजिए।"),
    ("Patient", "ठीक है। कोई test भी करवाना है?"),
    ("Doctor", "हाँ, creatinine और potassium का blood test करवा लीजिए। और खाने में नमक कम कीजिए।"),
    ("Patient", "ठीक है doctor साहब, नमक कम कर दूँगा। दोबारा कब आना है?"),
    ("Doctor", "दो हफ्ते बाद आइए, report साथ लेकर।"),
    ("Patient", "ठीक है, धन्यवाद doctor साहब।"),
]
DOCTOR = ("Charon", "calm Indian doctor, natural clinic pace")
DEEP_DOCTOR = ("Charon", "calm Indian doctor with a very deep, low voice, natural clinic pace")
# recording: (how it is made, dialogue, the doctor's and the patient's voice and style)
CLIPS = {
    "demo_hinglish.wav": ("speak", SUNITA, DOCTOR, ("Sulafat", "tired middle-aged Indian woman, natural pace")),
    "demo_ramesh.wav": ("read_aloud", RAMESH, DEEP_DOCTOR, ("Algenib", "elderly Indian man, gravelly and hoarse voice, a little weak")),
}


def ask(url, body):
    reply = httpx.post(url, headers={"x-goog-api-key": GEMINI_API_KEY}, timeout=120, json=body)
    if reply.is_error:
        raise SystemExit(f"Gemini answered {reply.status_code}: {reply.text[:300]}")
    return reply.json()


def speak(dialogue, cast, out):
    turns = [{"type": "text", "text": text,
              "annotations": [{"type": "speech_metadata", "speaker": who, "style": cast[who][1]}]} for who, text in dialogue]
    reply = ask(f"{API}/interactions", {
        "model": "gemini-3.8-flash-tts", "store": False,
        "input": [{"type": "user_input", "content": turns}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": {"speakers": [{"speaker": who, "voice": voice} for who, (voice, _) in cast.items()]}},
    })
    [audio] = [part["data"] for step in reply["steps"] for part in step.get("content") or [] if part.get("type") == "audio"]
    with open(out, "wb") as f:
        f.write(base64.b64decode(audio))


def read_aloud(dialogue, cast, out):
    """
    For two male voices. With the model above, and with most pairs of voices, pyannote heard both men as one speaker; this model
    with Charon and Algenib was as easy to separate as a man and a woman. Check the turns of demo_transcript after making it again.
    """
    styles = "\n".join(f"{who}: {style}." for who, (_, style) in cast.items())
    lines = "\n".join(f"{who}: {text}" for who, text in dialogue)
    reply = ask(f"{API}/models/gemini-3.1-flash-tts-preview:generateContent", {
        "contents": [{"parts": [{"text": f"Read this conversation in an Indian clinic aloud.\n{styles}\n\n{lines}"}]}],
        "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [
            {"speaker": who, "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}} for who, (voice, _) in cast.items()]}}},
    })
    with wave.open(out, "wb") as w:  # the model sends plain 16 bit samples
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(base64.b64decode(reply["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]))


def main():
    if not GEMINI_API_KEY:
        raise SystemExit("GEMINI_API_KEY is missing in .env")
    for name in sys.argv[1:] or CLIPS:
        how, dialogue, doctor, patient = CLIPS[name]
        {"speak": speak, "read_aloud": read_aloud}[how](dialogue, {"Doctor": doctor, "Patient": patient}, f"samples/{name}")
        print(f"Wrote samples/{name}.")


if __name__ == "__main__":
    main()
