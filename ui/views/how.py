"""Public demo only: what happens inside, for visitors who want to know how it is built."""

import streamlit as st

import shared
from app.core.config import LIGHT_MODE

REPO = "https://github.com/piyushvashishtha193/cliniscan-ai"

VISIT = [  # (step, what happens, made with, in the cloud?)
    ("Speech to text", "The recording becomes text. Hindi is written in English letters, the way people type it.",
     "Faster-Whisper medium", False),
    ("Who said what", "The two voices are separated, so every line has a speaker.", "pyannote community-1", False),
    ("Hide personal details", "Names, phone numbers, IDs and addresses are replaced with tags like &lt;PERSON_1&gt;.",
     "Presidio, spaCy and rules for Indian names", False),
    ("Write the note", "The AI works out who the doctor is and fills in the note. It may only use what was said.", "Gemini Flash-Lite", True),
    ("Check it with fixed rules", "The real names are put back, and the medicines are compared with the patient’s allergies.",
     "Rules and Pydantic, no AI", False),
    ("The doctor decides", "Nothing is final before that. Then the prescription and the patient’s instructions are made.",
     "Streamlit, SQLite and fpdf2", False),
]

REPORTS = [
    ("Read the report", "Digital PDFs are read directly. Scans and photos go through text recognition, and the doctor compares the result with the picture.",
     "pdfplumber and RapidOCR", False),
    ("Find the right lines", "Each patient has a search index of their own, so an answer can’t come from someone else’s report.", "bge-small and FAISS", False),
    ("Answer with the source", "The AI sees only the lines that were found, with names hidden, and names the page.", "Gemini Flash-Lite", True),
]

# The same numbers as in README.md; tests/test_ui.py compares them.
RESULTS = [
    ("450 of 464", "facts in the notes were supported by the conversation, in 20 mock consultations"),
    ("86%", "of the real doctor’s key points were in the note, same consultations"),
    ("30 of 30", "questions about made-up lab reports were right, 5 of them “not found”"),
    ("22%", "of the words were heard wrong in English. In Hindi, only three real recordings were tested so far"),
]

CHOICES = [
    ("Why hide names before the AI?", "A cloud model doesn’t need to know who the patient is to write a good note. The hiding isn’t perfect: in a test on normal text it caught 84 of 85 names."),
    ("Why isn’t the allergy check done by AI?", "A small model once prescribed penicillin to a patient who had just said she was allergic to it. A rule doesn’t forget."),
    ("Why does every note start as a draft?", "The AI still makes mistakes. The doctor is responsible, so the doctor has the last word."),
    ("Why not a bigger speech model?", "This one runs on an ordinary laptop with a 4 GB graphics card, so recordings don’t have to leave the clinic. A smaller one heard “defen” for Brufen in a real recording."),
]


def route(steps):
    rows = []
    for number, (title, what, made_with, cloud) in enumerate(steps, 1):
        if cloud:
            rows.append('<div class="edge"><b>Only the text with names hidden goes to Google’s cloud from here.</b></div>')
        rows.append(f'<div class="leg{" cloud" if cloud else ""}"><div class="n">{number}</div><b>{title}</b><div class="what">{what}</div>'
                    f'<div class="with">{made_with}</div></div>')
        if cloud and number < len(steps):
            rows.append('<div class="edge"><b>Back on the clinic’s own computer.</b></div>')
    return f'<div class="route">{"".join(rows)}</div>'


shared.header("How it works", todo="What happens between the recording and the prescription, and how well it works.")

shared.sheet_title("From the conversation to the prescription")
shared.write_html(route(VISIT))
if LIGHT_MODE:
    st.caption("This is the full app. The free server of this demo is too small for the two speech models, so for the samples steps 1 and 2 were "
               "done earlier on a laptop. "
               "If you record a consultation here, Gemini listens instead, and then the recording itself goes to Google.")
shared.write_html('<div class="how-end"></div>')

shared.sheet_title("From a lab report to an answer")
shared.write_html(route(REPORTS) + '<div class="how-end"></div>')

with shared.card("results"):
    shared.sheet_title("How well it works", "Tested on public mock consultations and made-up reports, not on real patients. The notes came from typed conversations, and another AI scored them.")
    shared.write_html('<div class="figures">' + "".join(f"<div><b>{n}</b>{what}</div>" for n, what in RESULTS) + "</div>")

with shared.card("choices"):
    shared.sheet_title("Why it is built this way")
    shared.write_html('<dl class="why">' + "".join(f"<dt>{q}</dt><dd>{a}</dd>" for q, a in CHOICES) + "</dl>")

with st.container(horizontal=True):
    st.link_button("Code on GitHub", REPO, icon=":material/code:")
    st.link_button("All decisions and trade-offs", f"{REPO}/blob/main/docs/ARCHITECTURE.md", icon=":material/description:")
    st.link_button("All results", f"{REPO}/blob/main/docs/EVALUATION.md", icon=":material/monitoring:")
