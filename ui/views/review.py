import html

import streamlit as st

import shared
from app.db import repository
from app.services import notes, pipeline

settings = shared.settings()
consultation = repository.get_consultation(st.session_state["review_id"]) if st.session_state.get("review_id") else None

# ---------- Nothing picked: list the drafts ----------
if not consultation:
    shared.header("To review", "Notes waiting for you")
    drafts = repository.list_drafts(limit=50)
    with shared.card("drafts"):
        if not drafts:
            st.caption("All caught up. New consultations appear here until you approve them.")
        for c in drafts:
            complaint = c["soap"]["chief_complaint"] if c["soap"] else "Note could not be written"
            a, b = st.columns([5, 1.3], vertical_alignment="center")
            a.markdown(f'<div class="row"><span class="avatar">{shared.initials(c["patient_name"])}</span><div class="grow">'
                       f'<div class="name">{html.escape(c["patient_name"])} <span class="meta">· {shared.time_ago(c["created_at"])}</span></div>'
                       f'<div class="line">{html.escape(complaint)}</div></div></div>', unsafe_allow_html=True)
            if b.button("Review", key=f"r-{c['id']}", width="stretch"):
                st.session_state["review_id"] = c["id"]
                st.rerun()
    st.stop()

c = consultation
patient = repository.get_patient(c["patient_id"])
seconds = c["audio_seconds"] or 0
length = f"{seconds / 60:.0f} min" if seconds >= 90 else f"{seconds:.0f} s"

# ---------- Header ----------
col1, col2, col3 = st.columns([4, 1.2, 1.2], vertical_alignment="bottom")
with col1:
    shared.header("Review" if not c["reviewed"] else "Visit", patient["name"],
                  f"{shared.patient_meta(patient)} · {shared.visit_time(c['created_at'])} · {length} recording")
if c["soap"]:
    with col2:
        shared.pdf_button(c["soap"], patient, c["created_at"], bool(c["reviewed"]), key=c["id"], label="Note PDF")
    with col3:
        shared.rx_button(c["soap"], patient, c["created_at"], bool(c["reviewed"]), key=c["id"], label="Prescription")

masked_text = shared.masked_summary(c["masked"])
st.markdown(f'<div class="info-bar">🔒 <span>The AI saw this visit with <b>{html.escape(masked_text)}</b> masked.</span>'
            f'<span style="flex-grow:1"></span><span class="chip {"ok" if c["reviewed"] else "warn"}">'
            f'{"Reviewed" if c["reviewed"] else "Draft, not yet reviewed"}</span></div>', unsafe_allow_html=True)
with st.expander("See exactly what was sent to the AI"):
    st.code(c["redacted_transcript"] or "", language=None, wrap_lines=True)

left, right = st.columns([5, 7], gap="medium")

with left, shared.card("transcript"):
    st.markdown('<p class="card-title">Transcript</p>', unsafe_allow_html=True)
    lang = {"hi": "Hindi / Hinglish", "en": "English"}.get(c["language"], c["language"] or "auto-detected")
    roles = {"llm": "labelled by AI", "heuristic": "labelled by question pattern", "single": "one speaker",
             "none": "not labelled"}.get(c["role_method"], "")
    st.caption(f"{lang} · speakers {roles}")
    with st.container(height=640, border=False):
        shared.transcript(c["transcript"])

with right, shared.card("note"):
    if not c["soap"]:
        st.error("The note couldn't be written for this visit (the AI service may have been busy).")
        if st.button("Try again", type="primary"):
            with st.spinner("Writing the note..."):
                try:
                    note = pipeline.note_from_saved(c["transcript"], patient["name"], shared.phi_analyzer(),
                                                    settings["provider"])
                    repository.update_note(c["id"], note, reviewed=False)
                    st.rerun()
                except Exception as e:
                    st.error(f"Still failing: {e}")
        st.stop()

    tab_note, tab_rx, tab_patient = st.tabs(["SOAP note", "Prescription", "For the patient"])

    with tab_note:
        editing = not c["reviewed"] or st.toggle("Edit note", key=f"edit-{c['id']}")
        if editing:
            if not c["reviewed"]:
                st.caption("AI draft. Check and correct it, then approve.")
            edited = shared.note_editor(c["soap"], key=c["id"],
                                        submit_label="Approve and save" if not c["reviewed"] else "Save changes")
            if edited is not None:
                repository.update_note(c["id"], edited)
                st.toast("Note saved to the patient's record.", icon=":material/check_circle:")
                st.rerun()
        else:
            shared.soap_view(c["soap"])
        if c["reviewed"]:
            remaining = repository.list_drafts(limit=1)
            if remaining and st.button("Next note to review", type="primary", icon=":material/arrow_forward:"):
                st.session_state["review_id"] = remaining[0]["id"]
                st.rerun()

    with tab_rx:
        shared.rx_preview(c["soap"], patient, c["created_at"])
        if not c["reviewed"]:
            st.caption("Prints with a DRAFT mark until the note is approved.")

    with tab_patient:
        st.caption("Simple instructions to give or send to the patient, written only from the note.")
        col1, col2 = st.columns([2, 1], vertical_alignment="bottom")
        language = col1.segmented_control("Language", ["Hinglish", "English"], default="Hinglish",
                                          key=f"sumlang-{c['id']}")
        label = "Rewrite" if c["patient_summary"] else "Write instructions"
        if col2.button(label, type="primary" if not c["patient_summary"] else "secondary", width="stretch"):
            with st.spinner("Writing..."):
                try:
                    names = pipeline.names_in(c["transcript"], patient["name"], shared.phi_analyzer())
                    text = notes.generate_patient_summary(c["soap"], names, (language or "Hinglish").lower(),
                                                          provider=settings["provider"], analyzer=shared.phi_analyzer())
                    repository.set_patient_summary(c["id"], text)
                    st.rerun()
                except Exception as e:
                    st.error(f"Couldn't write it: {e}")
        if c["patient_summary"]:
            st.markdown(f'<div class="summary-box">{html.escape(c["patient_summary"])}</div>', unsafe_allow_html=True)
            st.download_button("Download as text", c["patient_summary"], file_name=f"instructions_{c['id']}.txt")

with st.popover("Delete this visit"):
    st.write("Delete this visit, its transcript and note?")
    if st.button("Yes, delete", type="primary", key="del-visit"):
        repository.delete_consultation(c["id"])
        st.session_state.pop("review_id", None)
        st.rerun()
