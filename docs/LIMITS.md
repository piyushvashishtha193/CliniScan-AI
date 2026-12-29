# Limits

Everything CliniScan can't do, or does only partly, with the numbers behind it. How they were measured is in [EVALUATION.md](EVALUATION.md).

## Not for real patients

- This is a portfolio project, not a medical device. All output is a draft for a clinician to review. Only mock and public data is used.
- Google's [terms](https://ai.google.dev/gemini-api/terms) don't allow the Gemini API in clinical practice, also not when it is paid for. With a free key Google may use
  the text to improve its products, and people may read it.
- No user accounts: one clinic, one doctor. In demo mode every visitor gets a separate copy with made-up patients, gone when they refresh.

## Speech

- Hinglish was tested on three real recordings of about a minute, read from a script: 33 of 36 facts were right in the notes. That is too few to say how well it works.
- Whisper `medium` still changes words: "jhunjhuni" (tingling) became "burning" in one note. `small`, which is used without a graphics card, heard "defen" for Brufen.
- In English, 21.8% of the words were wrong, missing or added. With `small`, 91.9% of the speech time had the right Doctor/Patient label. One button swaps the labels.
- In one of the three Hinglish recordings some of the doctor's questions were given to the patient. The note was right all the same.
- pyannote took most pairs of male computer voices for one speaker. Two real men in one room have not been tested.
- Processing runs in the page, so leaving the page mid-way stops it. The API runs its jobs in a single worker thread.

## Notes

- Mistakes still happen, which is why a note stays a draft until the doctor approves it. On 20 consultations that were not used to improve the prompt, 14 of 464
  facts were called wrong, and 86.3% of the real doctor's key points were in the note (17 of 281 and 92.3% on the 10 that were used).
- The judge that counts them is also Gemini. It was checked against 5 notes that another AI model, not a clinician, had read next to the conversations.
  It makes mistakes too: of those 14 facts, 10 had been said.
- When the main Gemini model is busy or its free limit is used up, a backup model writes the note. On three difficult consultations it put prescribed medicines
  under "Advice" or left them out in 10 of 11 notes. The main model wrote 32 notes, 23 of them with a medicine in the plan: in 21 it was under
  "Medicines", in 2 only under "Advice". Both were medicines the patient had at home ("take ibuprofen, up to two tablets").
- A medicine that the doctor only offers ("we can also add codeine") can end up in the note as prescribed: in 1 of 6 notes of one visit.
- "Where it was said" gave 6 of 60 lines from other patients' notes a source, most of them because they are true for this patient too. It needs the cloud model: the small
  local one pointed to the wrong sentence for 12 of 20 lines, so it is switched off in local mode.

## Privacy

- Masking is not perfect. On 85 made-up clinic sentences it hadn't seen before, it hid 84 names in normal text and 78 in lower-case text (what Hindi output turns into).
  Of 90 unseen cities and addresses in Hindi, it hid 68 completely. Unusual names and places can slip through; the selected patient's own name is always hidden.
  Rarer surnames (tribal, north-eastern, Christian) stayed visible in about 1 of 5 made-up sentences. Check it with `python -m eval.masking_eval`.
- The other way round, spaCy takes medicine names for people or places. Until 29 Dec "Brufen" in "Mujhe Brufen se allergy hai" was hidden from the LLM. Common medicines
  are now in a list, and for others the words around them decide. A medicine that isn't in the list, in an unusual sentence, can still be hidden from the LLM; it is put
  back into the note afterwards, and the allergy check reads the conversation as it was said.
- The local mode is private, but its 3B model is not good enough for real notes: about 1 in 4 facts was wrong (31 of 131, against 3 of 156 with Gemini in the same
  test), including doses nobody had said. In one test it prescribed penicillin to a patient who had just said she was allergic to it. The app marks these notes with
  a warning, and looks for drug allergies in the conversation by rules, without an LLM.

## Safety checks

- A misheard medicine is found by its sound ("bufen" is Brufen). A name that sounds like none it knows ("diffen") is shown to the doctor, to ask the patient.
- The allergy check covers common drug groups and brands only. It reads the whole plan, also a medicine written under "Advice", but not a medicine the note left out. It is a safety net, not an interaction database.
- In the advice it has to tell "take it" from "don't take it". It was right on 40 made-up sentences in English and Hinglish written before the rules, but other wordings can
  still fool it. In doubt it warns: "Do not take Augmentin on an empty stomach" counts as taking it.
- Allergies said in the visit are also found by rules. On 20 new conversations they found 9 of 10 ("Disprin suit nahi karti" is missed), and
  took a medicine for an allergy once in the 10 without one.
- The name check only works if the patient says their name. In 57 mock consultations it caught 41 names, all correctly; in some of the others the name was never said.
  Names that sound almost the same can slip through.
- Consent is a tick box. It records what the doctor ticks, not what the patient said.

## Lab reports

- OCR reads printed English and Hindi. It does not read handwriting or other scripts (the app says so when it sees one), and it can misread a letter or a reference range
  on a poor scan, so the doctor compares every scan with its text before it is saved.
- All test reports, in English and in Hindi, were made up and simple. Real ones have other layouts, stamps and folds, and will be harder.

## The live demo

- Its free server is too small for the speech models. The sample visits were turned into text on a laptop earlier, and the page says so.
  The two Hinglish visits have computer voices: they show the app, but say nothing about its accuracy.
- A visit that you record there is written down by Gemini instead, up to 90 seconds. The recording goes to Google with every name that is said in it, and with a free key
  Google may use it to improve its products. The page says this before the microphone can be used, and the full app never does it. On the three real Hinglish recordings of
  EVALUATION.md it got all speakers and 36 of 36 facts right, which is too few to say how well it works. The times next to the lines are only roughly right.
- All visitors share one free Gemini key, so one visitor can record 5 visits. When Gemini is busy or its limit is used up, the three demo visits and the example questions show a real result that was
  saved earlier, always with the line "The AI is busy right now, so this is what it wrote for this consultation earlier." The same goes for the steps after Sunita's
  ready-made draft. A visitor's own recording, report, question or changed note has no saved result: the page asks to try again in a few minutes.
