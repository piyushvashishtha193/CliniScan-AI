from app.services import llm, roles
from app.services.alignment import Utterance

CONVERSATION = [
    Utterance("SPEAKER_00", 0, 2, "Doctor sahab, teen din se fever hai."),
    Utterance("SPEAKER_01", 2, 4, "Kitna fever hai? Koi medicine li?"),
    Utterance("SPEAKER_00", 4, 6, "Paracetamol li thi."),
    Utterance("SPEAKER_01", 6, 8, "Theek hai, ORS lijiye aur aaram kijiye."),
]


def test_llm_roles_used_when_valid(monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: '{"SPEAKER_00": "Patient", "SPEAKER_01": "Doctor"}')
    mapping, method = roles.label_roles(CONVERSATION)
    assert method == "llm"
    assert mapping == {"SPEAKER_00": "Patient", "SPEAKER_01": "Doctor"}


def test_falls_back_to_heuristic_on_bad_llm_reply(monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: "I think speaker one is the doctor")
    mapping, method = roles.label_roles(CONVERSATION)
    assert method == "heuristic"
    assert mapping == {"SPEAKER_00": "Patient", "SPEAKER_01": "Doctor"}


def test_falls_back_when_llm_raises(monkeypatch):
    def boom(*a, **k):
        raise ValueError("no key")
    monkeypatch.setattr(llm, "generate", boom)
    _, method = roles.label_roles(CONVERSATION)
    assert method == "heuristic"


def test_parse_rejects_no_doctor_and_unknown_roles():
    speakers = ["SPEAKER_00", "SPEAKER_01"]
    assert roles._parse_roles('{"SPEAKER_00": "Patient", "SPEAKER_01": "Patient"}', speakers) is None
    assert roles._parse_roles('{"SPEAKER_00": "Nurse", "SPEAKER_01": "Doctor"}', speakers) is None
    assert roles._parse_roles('```json\n{"SPEAKER_00": "Doctor", "SPEAKER_01": "Patient"}\n```', speakers)


def test_third_speaker_becomes_attendant():
    conversation = CONVERSATION + [Utterance("SPEAKER_02", 8, 9, "Inko raat ko bhi bukhar tha.")]
    mapping, _ = roles.label_roles(conversation, use_llm=False)
    assert mapping["SPEAKER_01"] == "Doctor"
    assert mapping["SPEAKER_02"] == "Attendant"


def test_single_speaker():
    mapping, method = roles.label_roles(CONVERSATION[:1])
    assert method == "single" and mapping == {"SPEAKER_00": "Speaker"}
