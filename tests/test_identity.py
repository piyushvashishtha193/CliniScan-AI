"""The warning that a recording or a report may belong to another patient."""

import pytest

from app.services import identity, rag
from app.services.redaction import Redactor


def say(text, speaker="Patient"):
    return [{"speaker": speaker, "start": 4.0, "end": 6.0, "text": text}]


@pytest.mark.parametrize("name, patient", [
    ("Sunita Varma", "Sunita Verma"), ("Pooja", "Puja Singh"), ("phaatima begam", "Fatima Begum"), ("Anil Mehta", "Anil Kumar Mehta"),
    ("Sunita Verma", "Sunita"), ("Rekha Rani Gupta", "Rekha Gupta"), ("Gurpreet Kaur", "Gurpreet Kaur Gill"), ("Sunita", "सुनीता वर्मा"), ("", "Sunita")])
def test_other_spellings_are_the_same_person(name, patient):
    assert not identity.is_someone_else(name, patient)


@pytest.mark.parametrize("name, patient", [
    ("Ramesh Sharma", "Sunita Verma"), ("Ramesh", "Rakesh"), ("Kavita", "Savita"), ("Sunita Sharma", "Sunita Verma"), ("Amit", "Ankit"), ("Ramesh Kumar Sharma", "Sunita Sharma")])
def test_other_names_are_someone_else(name, patient):
    assert identity.is_someone_else(name, patient)


def test_the_name_said_in_the_recording():
    for text, name in (("mera naam sunita hai mujhe bukhar hai", "Sunita"), ("Main Pooja hoon.", "Pooja"), ("My name's Itha, and I'm 26", "Itha"),
                       ("I'm Amanda Jackson and I'm nineteen", "Amanda Jackson"), ("main ramesh bol raha hoon", "Ramesh")):
        assert identity.said_name(say(text)) == (name, 4.0)
    for text in ("main theek hoon", "I'm fine, thanks", "Meri beti ka naam Kavita hai", "I am very tired"):
        assert identity.said_name(say(text)) is None, text
    assert identity.said_name(say("My name is John Smith, I'm one of the doctors", "Doctor")) is None
    assert identity.said_by_someone_else(say("Mera naam Ramesh Sharma hai"), "Sunita Verma") == ("Ramesh Sharma", 4.0)
    assert identity.said_by_someone_else(say("Mera naam Sunita Varma hai"), "Sunita Verma") is None


@pytest.mark.parametrize("question, answer, name", [
    ("Can I confirm your full name?", "Uh yes. Um, Laura Parkinson. And uh I'm forty five.", "Laura Parkinson"),
    ("Aapka naam?", "Ramesh Sharma.", "Ramesh Sharma"),
    ("aapka naam kya hai?", "ji sunita varma, umar paintalis", "Sunita Varma"),
    ("आपका नाम क्या है?", "रमेश शर्मा", "Ramesh Sharma"),
    ("Bacche ka naam bataiye.", "Aarav Mehta", "Aarav Mehta"),
    ("Can you confirm your name, please?", "Um, yes I can. Uh, it's, Mary Smith.", "Mary Smith"),
    ("Kya naam hai aapka?", "Mohammad Irfan", "Mohammad Irfan"),
    ("What's your good name?", "Myself Rajesh Kumar", "Rajesh Kumar"),
    ("Hello!", "Namaste doctor sahab, main Gurpreet Kaur", "Gurpreet Kaur"),
    ("Naam?", "kavita", "Kavita"),
    ("Your name please?", "Good Morning doctor", None),
    ("Aapka poora naam?", "Rekha Rani Gupta", "Rekha Rani Gupta"),
    ("Hello!", "main Sanjay Kumar Mishra bol raha hoon", "Sanjay Kumar Mishra"),
    ("Hello!", "My, my name is, um, uh, Tina Smith.", "Tina Smith"),
    ("Hello!", "Um so, um my name is uh Dan Choudhry.", "Dan Choudhry"),
    ("Can I confirm your name?", "Thank you, yes I can hear you.", None),
    ("Dawai ka naam kya hai?", "Crocin Advance", None),
    ("What is the name of the medicine?", "Pantop Forte.", None),
    ("Aapka naam?", "bukhar hai do din se", None),
    ("Kya takleef hai?", "Ramesh Sharma ne bheja hai.", None),
])
def test_the_name_given_as_an_answer(question, answer, name):
    said = identity.said_name([{"speaker": "Doctor", "start": 0, "text": question}, *say(answer)])
    assert (said and said[0]) == name


def test_the_name_printed_on_a_report():
    text = "CITY PATHOLOGY LAB\nPatient Name : Mrs. RAMESH SHARMA Age: 45\nHb 11.2"
    assert identity.report_of_someone_else(text, "Sunita Verma") == "Ramesh Sharma"
    assert identity.report_of_someone_else(text, "Ramesh Sharma") is None
    assert identity.report_of_someone_else("मरीज का नाम: सुनीता वर्मा\nउम्र: 45", "Ramesh Gupta") == "Sunita Varma"
    assert identity.report_of_someone_else("Haemoglobin 11.2", "Ramesh Gupta") is None
    page = rag.read_report("samples/sample_lab_report.pdf")[0]
    assert "Patient: Ramesh Gupta Age: 62/M" in page.text  # the demo patient, so his own sample is added without a warning
    assert identity.report_of_someone_else(page.text, "Ramesh Gupta") is None
    assert identity.report_of_someone_else(page.text, "Ramesh Sharma") == "Ramesh Gupta"  # same first name, other surname


def test_hindi_report_header_without_the_dot_is_masked():
    assert "tenjing" not in Redactor().redact("marij ka naam: tenjing vaangdi")
