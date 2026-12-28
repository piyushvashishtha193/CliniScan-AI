import html

import streamlit as st

import shared
from app.api.models import models
from app.db import repository
from app.schemas.soap import SOAPNote
from app.services import notes, pipeline, safety

settings = shared.settings()
visit_id = st.session_state.get("review_id")
c = repository.get_consultation(visit_id) if visit_id else None

# ---------- Nothing open: list the drafts ----------
if not c:
    drafts = repository.list_drafts(limit=50)
    shared.header("To review", "Notes wait here until you approve them." if drafts else "")
    with shared.card("drafts"):
        if not drafts:
            shared.sheet_title("Every note is approved", "The next recording will appear here as a draft.")
            st.button("New consultation", icon=":material/mic:", on_click=shared.go, args=("consultation",))
        with st.container(key="regbox-drafts"):
            for d in drafts:
                shared.draft_row(d)
    st.stop()

patient = repository.get_patient(c["patient_id"])


@st.dialog("Delete this visit")
def delete_visit():
    st.write("Delete this visit with its transcript and note? This can't be undone.")
    col1, col2 = st.columns(2)
    if col1.button("Delete visit", type="primary", width="stretch"):
        repository.delete_consultation(c["id"])
        shared.close("review")
        st.rerun()
    if col2.button("Keep", width="stretch"):
        st.rerun()


def approve(note):
    added = repository.approve_note(c["id"], note)
    st.session_state.pop(f"check-{c['id']}", None)
    st.session_state.pop(f"edit-{c['id']}", None)
    st.toast("Note approved and saved to the patient's record.", icon=":material/check_circle:")
    if added:
        st.toast(f"Added to {patient['name']}'s allergies: {', '.join(added)}", icon=":material/warning:")
    st.rerun()


def note_tab():
    """Drafts open in the editor. Approved notes are read-only until the doctor asks to edit."""
    waiting = st.session_state.get(f"check-{c['id']}")
    if waiting:  # the doctor pressed Approve, but a medicine clashes with an allergy
        note = SOAPNote.model_validate(waiting)
        st.error("**Check before approving.**  \n" + "  \n".join(shared.md(w) for w in safety.note_conflicts(waiting, patient)),
                 icon=":material/warning:")
        st.write("Your changes are kept. Go back to change the medicine, or approve if you have decided it is safe.")
        col1, col2 = st.columns(2)
        if col1.button("Go back and change", type="primary", width="stretch"):
            repository.update_note(c["id"], note, reviewed=False)
            st.session_state.pop(f"check-{c['id']}")
            st.session_state[f"version-{c['id']}"] = st.session_state.get(f"version-{c['id']}", 0) + 1
            st.rerun()
        if col2.button("Approve anyway", width="stretch"):
            approve(note)
        return

    if c["reviewed"] and not st.session_state.get(f"edit-{c['id']}"):
        shared.stamp(c)
        shared.soap_view(c["soap"])
        if st.button("Edit note", icon=":material/edit:"):
            st.session_state[f"edit-{c['id']}"] = True
            st.rerun()
        return

    # The key changes when the stored note changes, so the form never shows old widget values.
    key = f"{c['id']}-{st.session_state.get(f'version-{c["id"]}', 0)}"
    edited = shared.note_editor(c["soap"], key, "Approve note" if not c["reviewed"] else "Save and approve")
    if edited is not None:
        data = edited.model_dump()
        if safety.note_conflicts(data, patient):
            st.session_state[f"check-{c['id']}"] = data
            st.rerun()
        approve(edited)


def patient_tab():
    if not c["reviewed"]:
        # Written from an unchecked draft they could carry a wrong dose, so wait for approval.
        st.info("Approve the note first. The instructions are written from the approved note.", icon=":material/lock:")
        return
    st.caption("Simple instructions to print or send, written only from the approved note.")
    col1, col2 = st.columns([2, 1], vertical_alignment="bottom")
    language = col1.segmented_control("Language", ["Hinglish", "English"], default="Hinglish", key=f"sumlang-{c['id']}")
    label = "Write again" if c["patient_summary"] else "Write instructions"
    if col2.button(label, type="secondary" if c["patient_summary"] else "primary", width="stretch"):
        with st.spinner("Writing the instructions"):
            try:
                names = pipeline.names_in(c["transcript"], patient["name"], models.analyzer)
                text = notes.generate_patient_summary(c["soap"], names, (language or "Hinglish").lower(),
                                                      provider=settings["provider"])
                repository.set_patient_summary(c["id"], text)
                st.rerun()
            except notes.NothingToTell as e:
                st.info(str(e), icon=":material/info:")
            except Exception as e:
                st.error(f"Couldn't write the instructions: {e}")
    if c["patient_summary"]:
        shared.write_html(f'<div class="handout">{html.escape(c["patient_summary"])}</div>')
        st.download_button("Download as text", c["patient_summary"], file_name=f"instructions_{c['id']}.txt",
                           icon=":material/download:")


# ---------- Header ----------
st.button("All notes to review", icon=":material/arrow_back:", type="tertiary", on_click=shared.close, args=("review",))
col1, col2 = st.columns([5, 3], vertical_alignment="center")
with col1:
    when = f"{shared.visit_date(c['created_at'])} at {shared.clock_time(c['created_at'])}"
    details = [shared.patient_meta(patient), when, shared.recording_length(c["audio_seconds"])]
    shared.header(patient["name"], ", ".join(d for d in details if d),
                  f'<div class="tags head-tags">{shared.status_tag(c)}{shared.tags(patient)}</div>')
if c["soap"]:
    with col2:
        shared.pdf_buttons(c, patient)

warnings = safety.note_conflicts(c["soap"], patient) if c["soap"] else []
if warnings and not st.session_state.get(f"check-{c['id']}"):
    st.error("**Allergy check.**  \n" + "  \n".join(shared.md(w) for w in warnings), icon=":material/warning:")

if c["soap"] and c["llm_provider"] == "ollama" and not c["reviewed"]:
    st.warning("**Written by the small local model.** It makes mistakes much more often than the cloud model: it can add symptoms, "
               "diagnoses and medicines that nobody mentioned. Compare every line with the conversation before you approve.",
               icon=":material/warning:")

# ---------- Conversation next to the note ----------
left, right = st.columns([5, 7], gap="medium")
with left, shared.card("transcript"):
    language = {"hi": "Hindi or Hinglish", "en": "English"}.get(c["language"], "Language detected automatically")
    roles = {"llm": "Speakers labelled by AI.", "heuristic": "Speakers guessed from who asks questions.",
             "single": "Only one voice was found.", "none": "Speakers not labelled."}.get(c["role_method"], "")
    shared.sheet_title("Conversation", f"{language}. {roles}")
    # Long consultations scroll inside the sheet, so the note stays next to what is being read.
    with st.container(height=600 if len(c["transcript"]) > 9 else "content", border=False):
        shared.transcript(c["transcript"])
    masked = shared.masked_summary(c["masked"])
    local = c["llm_provider"] == "ollama"
    with st.expander("What the AI was sent", icon=":material/lock:"):
        st.caption("Processed on this computer. Nothing was sent to the cloud." if local else
                   f"{masked[:1].upper() + masked[1:]} hidden before sending." if masked else
                   "No names, phone numbers or IDs were found in this conversation.")
        st.code(c["redacted_transcript"] or "", language=None, wrap_lines=True)

with right, shared.card("note"):
    if not c["soap"]:
        shared.sheet_title("The note isn't written yet", "The conversation is saved. The AI service may have been busy.")
        if st.button("Write the note", type="primary"):
            with st.spinner("Writing the note"):
                try:
                    note = pipeline.note_from_saved(c["transcript"], patient["name"], models.analyzer, settings["provider"])
                    repository.update_note(c["id"], note, reviewed=False)
                    st.rerun()
                except Exception as e:
                    st.error(f"Couldn't write the note: {e}")
    else:
        tab_note, tab_rx, tab_patient = st.tabs(["Note", "Prescription", "For the patient"])
        with tab_note:
            note_tab()
        with tab_rx:
            if not c["reviewed"]:
                st.caption("Prints with a DRAFT mark until you approve the note.")
            shared.rx_preview(c["soap"], patient, c["created_at"])
        with tab_patient:
            patient_tab()

col1, col2 = st.columns([1, 1], vertical_alignment="center")
if c["reviewed"]:
    remaining = repository.list_drafts(limit=1)
    if remaining:
        col1.button("Next note to review", type="primary", icon=":material/arrow_forward:", on_click=shared.go,
                    args=("review", remaining[0]["id"]))
with col2.container(horizontal_alignment="right"):
    if st.button("Delete this visit", icon=":material/delete:", type="tertiary"):
        delete_visit()
