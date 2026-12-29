import html

import streamlit as st

import shared
from app.api.models import models
from app.db import repository
from app.schemas.soap import SOAPNote
from app.services import cloud_listening, identity, llm, notes, pipeline, roles, safety, saved, sources

settings = shared.settings()
visit_id = st.session_state.get("review_id")
c = repository.get_consultation(visit_id) if visit_id else None

# ---------- Nothing open: list the drafts ----------
if not c:
    drafts = repository.list_drafts(limit=50)
    shared.header("Notes to approve", "Open a note, compare it with the conversation and approve it." if drafts else
                  "New notes wait here for you to check and approve.")
    with shared.card("drafts"):
        if not drafts:
            shared.sheet_title("Every note is approved", "The next recording will appear here as a draft.")
            st.button("New consultation", icon=":material/mic:", on_click=shared.go, args=("consultation",))
        with st.container(key="regbox-drafts"):
            for d in drafts:
                shared.draft_row(d)
    st.stop()

patient = repository.get_patient(c["patient_id"])


@st.dialog("Delete this consultation")
def delete_visit():
    st.write("Delete this consultation with its conversation and note? This can't be undone.")
    col1, col2 = st.columns(2)
    if col1.button("Delete consultation", type="primary", width="stretch"):
        repository.delete_consultation(c["id"])
        shared.close("review")
        st.rerun()
    if col2.button("Keep", width="stretch"):
        st.rerun()


@st.dialog("Swap Doctor and Patient")
def swap_speakers():
    swapped = roles.swap(c["transcript"])
    st.write("After the swap the conversation starts like this:")
    with st.container(border=True):
        shared.transcript(swapped[:2], links=False)
    note, rewrite = None, False
    if c["soap"] and not c["reviewed"]:
        st.write("The note was written with the old labels, so it should be written again. Changes that you haven't approved are lost.")
        rewrite = st.button("Swap and write the note again", type="primary", width="stretch")
        only = st.button("Swap the labels, keep this note", width="stretch")
    else:
        if c["soap"]:
            st.write("The approved note stays as it is.")
        only = st.button("Swap the labels", type="primary", width="stretch")
    if not (rewrite or only):
        return
    if rewrite:
        with st.spinner("Writing the note again"):
            try:
                note = pipeline.note_from_saved(swapped, patient["name"], models.analyzer, settings["provider"])
            except Exception as e:
                shared.ai_failed(e, "Nothing was changed. ")
                return
        st.session_state.pop(f"check-{c['id']}", None)
        st.session_state[f"version-{c['id']}"] = st.session_state.get(f"version-{c['id']}", 0) + 1
    repository.swap_speakers(c["id"], note, settings["provider"])
    st.rerun()


def approve(note):
    added = repository.approve_note(c["id"], note)
    st.session_state["just_approved"] = c["id"]  # until the doctor opens something else
    st.session_state.pop(f"check-{c['id']}", None)
    st.session_state.pop(f"edit-{c['id']}", None)
    st.toast("Note approved and saved to the patient's record.", icon=":material/check_circle:")
    if added:
        st.toast(f"Added to {patient['name']}'s allergies: {', '.join(added)}", icon=":material/warning:")
    st.rerun()


def approve_or_warn(note):
    """Approve, or first show which medicines clash with an allergy."""
    data = note.model_dump()
    if safety.note_conflicts(data, patient):
        st.session_state[f"check-{c['id']}"] = data
        st.rerun()
    approve(note)


def note_tab():
    """The note to read, with Edit and Approve. The form opens only when the doctor wants to change something."""
    waiting = st.session_state.get(f"check-{c['id']}")
    if waiting:  # the doctor pressed Approve, but a medicine clashes with an allergy
        note = SOAPNote.model_validate(waiting)
        st.error("**Check before approving.**  \n" + "  \n".join(shared.md(w) for w in safety.note_conflicts(waiting, patient)),
                 icon=":material/warning:")
        st.write("Your changes are kept. Go back to change the medicine, or approve if you have decided it is safe.")
        with st.container(key="check-buttons", horizontal=True):  # one below the other where they don't fit
            back = st.button("Go back and change", type="primary", width="stretch")
            anyway = st.button("Approve anyway", width="stretch")
        if back:
            repository.update_note(c["id"], note, reviewed=False)
            st.session_state.pop(f"check-{c['id']}")
            st.session_state[f"edit-{c['id']}"] = True
            st.session_state[f"version-{c['id']}"] = st.session_state.get(f"version-{c['id']}", 0) + 1
            st.rerun()
        if anyway:
            approve(note)
        return

    if not st.session_state.get(f"edit-{c['id']}"):
        if c["reviewed"]:
            shared.stamp(c)
        shared.soap_view(c["soap"], patient, draft=not c["reviewed"])
        with st.container(key="note-buttons" if c["reviewed"] else "draft-bar", horizontal=True):
            if st.button("Edit note", icon=":material/edit:", width="content" if c["reviewed"] else "stretch"):
                st.session_state[f"edit-{c['id']}"] = True
                st.rerun()
            if not c["reviewed"] and st.button("Approve note", type="primary", icon=":material/check:", width="stretch"):
                approve_or_warn(SOAPNote.model_validate(c["soap"]))
        return

    # The key changes when the stored note changes, so the form never shows old widget values.
    key = f"{c['id']}-{st.session_state.get(f'version-{c["id"]}', 0)}"
    edited = shared.note_editor(c["soap"], key, "Save and approve")
    if edited is not None:
        approve_or_warn(edited)
    if st.button("Close without saving", type="tertiary"):
        st.session_state.pop(f"edit-{c['id']}")
        st.session_state[f"version-{c['id']}"] = st.session_state.get(f"version-{c['id']}", 0) + 1
        st.rerun()


def sources_tab():
    found = c["sources"]
    new = [text for _, text in sources.note_lines(c["soap"]) if found is not None and text not in found]
    st.caption("Open a line of the note to see the words it comes from. The time takes you to that place in the conversation." if found is not None else
               "For each line of the note, see who said it and when.")
    if settings["provider"] not in sources.PROVIDERS:
        if found is None or new:
            st.info("This check needs the cloud model. In tests the small local model often pointed to the wrong sentence, so it is "
                    "switched off in local mode.", icon=":material/info:")
    elif found is None or new:
        label = "Find where each line was said" if found is None else "Search again for the changed lines"
        if st.button(label, type="primary" if found is None else "secondary", icon=":material/search:"):
            with st.spinner("Looking through the conversation"):
                try:
                    result, earlier = saved.or_saved(
                        lambda: sources.find_sources(c["transcript"], c["soap"], patient["name"], models.analyzer, settings["provider"]),
                        lambda: saved.note_sources(c["transcript"], c["soap"]))
                    repository.set_sources(c["id"], result, earlier)
                    st.rerun()
                except Exception as e:
                    shared.ai_failed(e)
    if found is not None:
        if "sources" in c["saved"]:
            shared.saved_line()
        shared.sources_view(c["transcript"], c["soap"], found)


def patient_tab():
    if not c["reviewed"]:
        # Written from an unchecked draft they could carry a wrong dose, so wait for approval.
        st.info("Approve the note first. The instructions are written from the approved note.", icon=":material/lock:")
        return
    st.caption("Simple instructions to print or send, written only from the approved note.")
    col1, col2 = st.columns([2, 1], vertical_alignment="bottom")
    language = col1.segmented_control("Language", ["Hindi", "English"], default="Hindi", key=f"sumlang-{c['id']}",
                                      help="Hindi is written in English letters, the way people type it.")
    label = "Write again" if c["patient_summary"] else "Write instructions"
    if col2.button(label, type="secondary" if c["patient_summary"] else "primary", width="stretch"):
        with st.spinner("Writing the instructions"):
            try:
                names = pipeline.names_in(c["transcript"], patient["name"], models.analyzer)
                spoken = "english" if language == "English" else "hinglish"
                text, earlier = saved.or_saved(
                    lambda: notes.generate_patient_summary(c["soap"], names, spoken, provider=settings["provider"]),
                    lambda: saved.instructions(c["soap"], names, spoken))
                repository.set_patient_summary(c["id"], text, earlier)
                st.rerun()
            except notes.NothingToTell as e:
                st.info(str(e), icon=":material/info:")
            except Exception as e:
                shared.ai_failed(e)
    if c["patient_summary"]:
        earlier = "instructions" in c["saved"]
        if earlier:
            shared.saved_line()
        shared.write_html(f'<div class="handout">{html.escape(c["patient_summary"])}</div>')
        st.download_button("Download as text", c["patient_summary"] + (f"\n\n{shared.saved_text()}" if earlier else ""), file_name=f"instructions_{c['id']}.txt",
                           icon=":material/download:")


def next_patient():
    """Button callback: New consultation with nothing left over, neither the last patient nor the last recording."""
    st.session_state["intake"] = st.session_state.get("intake", 0) + 1  # a new number clears the recorder
    shared.go("consultation")


def approved_bar():
    """
    What to do after approving. Stays in view under every tab, like the Approve button of a draft.
    An old visit, opened to look something up, only gets the prescription and the way back.
    """
    if not c["reviewed"] or st.session_state.get(f"edit-{c['id']}") or st.session_state.get(f"check-{c['id']}"):
        return
    just_now = st.session_state.get("just_approved") == c["id"]
    with st.container(key="approved-bar"):
        if just_now:
            st.markdown("Note approved.")
        with st.container(key="approved-buttons", horizontal=True):
            shared.prescription_button(c, patient, "pdf-rx-bar")
            if just_now:
                st.button("Next patient", type="primary", icon=":material/arrow_forward:", width="stretch", on_click=next_patient)
        with st.container(key="approved-links", horizontal=True):
            st.button(f"Back to {shared.md(patient['name'])}", type="tertiary", on_click=shared.go, args=("patients", patient["id"]))
            waiting = repository.count_drafts() if just_now else 0
            if waiting:
                oldest = repository.list_drafts(limit=waiting)[-1]
                number = f" ({waiting})" if waiting > 1 else ""
                st.button(f"Open the next note: {shared.md(oldest['patient_name'])}{number}", type="tertiary", on_click=shared.go, args=("review", oldest["id"]))


# ---------- Header ----------
with st.container(horizontal=True, horizontal_alignment="distribute"):
    st.button("All notes to approve", icon=":material/arrow_back:", type="tertiary", on_click=shared.close, args=("review",))
    st.button("Lab reports", icon=":material/lab_panel:", type="tertiary", on_click=shared.go, args=("reports", patient["id"]))
col1, col2 = st.columns([5, 3], vertical_alignment="center")
with col1:
    when = f"{shared.visit_date(c['created_at'])} at {shared.clock_time(c['created_at'])}"
    details = [shared.patient_meta(patient), when, shared.recording_length(c["audio_seconds"])]
    shared.header(patient["name"], ", ".join(d for d in details if d),
                  f'<div class="tags head-tags">{shared.status_tag(c)}{shared.tags(patient)}</div>',
                  "Print the prescription, or write the instructions for the patient." if c["reviewed"] else
                  "Compare the note with the conversation, edit it if needed, then approve.")
if c["soap"]:
    with col2:
        shared.pdf_buttons(c, patient)

warnings = safety.note_conflicts(c["soap"], patient) if c["soap"] else []
if warnings and not st.session_state.get(f"check-{c['id']}"):
    hint = ""
    if shared.DEMO_MODE and not c["reviewed"] and patient["name"] == "Sunita Verma":
        hint = "  \nAugmentin is a type of penicillin, so it could harm Sunita. " + (
            "**Under Plan, change or remove it, then press Save and approve.**" if st.session_state.get(f"edit-{c['id']}") else
            "**Press Approve note to see what the app does.**")
    st.error("**Allergy check.**  \n" + "  \n".join(shared.md(w) for w in warnings) + hint, icon=":material/warning:")

if c["role_method"] == "cloud" and c["audio_seconds"] >= cloud_listening.MAX_SECONDS and not c["reviewed"]:
    st.warning(f"**Your recording was longer than {cloud_listening.MAX_SECONDS} seconds.** Only the first part was used, so check that nothing is missing.",
               icon=":material/timer:")

unknown = safety.unknown_allergies(safety.allergy_list(patient["allergies"] or "", c["soap"]["subjective"]["allergies"])) if c["soap"] else []
if unknown and not c["reviewed"]:
    st.warning(f"**Ask the patient about this allergy: {shared.md(', '.join(unknown))}.** It may have been heard wrong. The allergy check doesn't know this name, "
               "so it can miss a medicine that isn't safe.", icon=":material/help:")

if c["soap"] and c["llm_provider"] == "ollama" and not c["reviewed"]:
    st.warning("**Written by the small local model.** It makes mistakes much more often than the cloud model: it can add symptoms, "
               "diagnoses and medicines that nobody mentioned. Compare every line with the conversation before you approve.",
               icon=":material/warning:")

said = identity.said_by_someone_else(c["transcript"], patient["name"]) if not c["reviewed"] else None
if said:
    st.warning(f"**Is this the right patient?** In this recording the patient gives the name **{shared.md(said[0])}** (at {shared.clock(said[1])}), "
               f"but you are in the record of **{shared.md(patient['name'])}**.", icon=":material/person_alert:")

if {"speakers", "note"} & set(c["saved"]):
    shared.saved_line()

# ---------- Conversation next to the note ----------
left, right = st.columns([5, 7], gap="medium")
with left, shared.card("transcript"):
    language = {"hi": "Hindi", "en": "English"}.get(c["language"], "Language detected automatically")
    labelled = {"llm": "Speakers labelled by AI.", "heuristic": "Speakers guessed from who asks questions.",
             "single": "Only one voice was found.", "none": "Speakers not labelled.",
             "cloud": "Written down by Google's AI, Gemini.", "doctor": "Speakers corrected by you."}.get(c["role_method"], "")
    agreed = " The patient agreed to be recorded." if c["consent_at"] else ""
    shared.sheet_title("Conversation", f"{language}. {labelled}{agreed}")
    if any(u["speaker"] in roles.SWAP for u in c["transcript"]):
        if st.button("Swap Doctor and Patient", icon=":material/swap_horiz:", type="tertiary"):
            swap_speakers()
    # Long consultations scroll inside the sheet, so the note stays next to what is being read.
    with st.container(height=600 if len(c["transcript"]) > 9 else "content", border=False, key=f"talk-{c['id']}"):
        shared.transcript(c["transcript"])
    shared.sent_to_ai(c["redacted_transcript"], c["masked"], c["llm_provider"] == "ollama", "this conversation")
    if c["role_method"] == "cloud":
        st.caption("Gemini heard the recording itself to write down the conversation. The note was then written from the text with names hidden.")

with right, shared.card("note"):
    if not c["soap"]:
        shared.sheet_title("The note isn't written yet", f"The conversation is saved. {llm.BUSY}")
        if st.button("Write the note", type="primary"):
            with st.spinner("Writing the note"):
                try:
                    note, earlier = saved.or_saved(
                        lambda: pipeline.note_from_saved(c["transcript"], patient["name"], models.analyzer, settings["provider"]),
                        lambda: saved.note(c["transcript"]))
                    repository.update_note(c["id"], note, reviewed=False, llm_provider=settings["provider"], saved=earlier)
                    st.rerun()
                except Exception as e:
                    shared.ai_failed(e)
    else:
        tab_note, tab_sources, tab_rx, tab_patient = st.tabs(["Note", "Where it was said", "Prescription", "For the patient"])
        with tab_note:
            note_tab()
        with tab_sources:
            sources_tab()
        with tab_rx:
            if not c["reviewed"]:
                st.caption("Prints with a DRAFT mark until you approve the note.")
            shared.rx_preview(c["soap"], patient, c["created_at"])
        with tab_patient:
            patient_tab()
        approved_bar()

with st.container(horizontal_alignment="right"):
    if st.button("Delete this consultation", icon=":material/delete:", type="tertiary"):
        delete_visit()
