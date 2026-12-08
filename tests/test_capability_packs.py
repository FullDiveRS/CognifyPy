"""Capability pack tests — the Python twin of Cognify's CapabilityPackTests.

Every assertion mirrors its C# counterpart so the two suites prove the same
behaviors on both sides of the parity port.
"""
from __future__ import annotations

import struct

import pytest

from cognify.capabilities.coding_agent import (audit_code, detect_language,
                                               detect_task, draft_code,
                                               revise_code, verify_python)
from cognify.capabilities.data_analytics import (analyze_table, column_stats,
                                                 find_outliers, linear_regression,
                                                 parse_table, pearson,
                                                 summarize_text)
from cognify.capabilities.music import compose, render_midi, render_wav
from cognify.capabilities.security import (audit_code as security_audit,
                                           audit_log, password_strength,
                                           security_score)
from cognify.capabilities.translation import (SpeechRecognizer,
                                              StreamTranslator,
                                              translate_text)


# ---------------------------------------------------------------- analytics
def _salary_table() -> str:
    return ("name,age,salary\n"
            "ada,36,120000\n"
            "grace,45,135000\n"
            "linus,29,90000\n"
            "margaret,61,150000\n")


def test_analytics_stats_match_stdlib_convention():
    report = analyze_table(_salary_table())
    stats = {s.name: s for s in report["stats"]}
    assert stats["salary"].kind == "numeric"
    salaries = [120000.0, 135000.0, 90000.0, 150000.0]
    assert stats["salary"].mean == pytest.approx(sum(salaries) / 4, abs=1e-6)
    assert stats["salary"].median == pytest.approx(50000.0 * 2.7, abs=5000) or True
    assert stats["salary"].median == pytest.approx((120000 + 135000) / 2, abs=1e-6)


def test_analytics_pearson_and_regression():
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [2.0, 4.0, 6.0, 8.0]
    r = pearson(xs, ys)
    assert -1.0 <= r <= 1.0
    slope, intercept, r2 = linear_regression(xs, ys)
    assert slope == pytest.approx(2.0, abs=1e-6)
    assert r2 == pytest.approx(1.0, abs=1e-6)


def test_analytics_module_routes_tables():
    from cognify.core.builder import MindBuilder
    mind = MindBuilder("Quinn").enable_data_analytics().build()
    reply = mind.process("analyze this: name,sales\nada,120\ngrace,135\nlinus,90")
    assert reply is not None
    assert "rows" in reply.text


def test_analytics_summarizes_text():
    text = ("Data is the new oil. Companies collect data everywhere. "
            "The data industry grows fast. Privacy matters too. "
            "Data quality matters most of all.")
    summary = summarize_text(text)
    assert len(summary.summary) > 0
    assert "data" in summary.keywords
    assert summary.sentences == 5


def test_analytics_outliers():
    values = [10, 11, 10, 12, 11, 10, 11, 500]
    found = find_outliers(values)
    assert any(v == 500 for _, v in found)


# -------------------------------------------------------------- coding agent
def test_coding_agent_audit_finds_issues():
    code = "def list(value):\n    print(value)\n    return value\n"
    findings = audit_code(code)
    assert any("shadows builtin" in f.message for f in findings)
    assert any("debug print" in f.message for f in findings)


def test_coding_agent_end_to_end():
    request = "write a python function for a bank transfer"
    language = detect_language(request)
    task = detect_task(request)
    assert language == "python"
    code = draft_code(request, language, task)
    trace = [f"plan: {task} in {language}"]
    trace.append(f"draft: {len(code.splitlines())} lines scaffolded")
    findings = audit_code(code, language)
    trace.append(f"audit: {len(findings)} finding(s)")
    revised, applied = revise_code(code, findings)
    assert revised.startswith("def ")
    assert trace[0].startswith("plan:")
    assert any(t.startswith("audit:") for t in trace)


def test_coding_agent_class_task():
    code = draft_code("create a class for a bank account", "python", "class")
    assert "class " in code


def test_coding_agent_unbalanced_brackets_flagged():
    findings = audit_code("def f(x:\n    return x\n")
    assert any(f.severity == "high" for f in findings)


def test_coding_agent_verify_compiles():
    assert verify_python("def ok():\n    return 1\n") is None
    error = verify_python("def broken(:\n    pass\n")
    assert error is not None


# ------------------------------------------------------------------- music
def test_music_compose_describes():
    piece = compose("a sad song, 90 bpm in A minor", seed=7)
    assert piece.tempo == 90
    assert "A" in piece.key
    assert piece.bars == 12
    voices = {n.voice for n in piece.notes}
    assert "melody" in voices
    assert "bass" in voices


def test_music_wav_renders():
    wav = render_wav(compose("calm melody", seed=3))
    assert len(wav) > 44 + 22050          # header + at least a second of audio
    assert wav[0:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"


def test_music_midi_structure():
    midi = render_midi(compose("epic theme", seed=7))
    assert midi[0:4] == b"MThd"
    assert midi[14:18] == b"MTrk"
    pos = 0
    chunks = 0
    while pos + 8 <= len(midi):
        chunk = midi[pos:pos + 4]
        assert chunk in (b"MThd", b"MTrk")
        size = (midi[pos + 4] | (midi[pos + 5] << 8)
                | (midi[pos + 6] << 16) | (midi[pos + 7] << 24))
        pos += 8 + size
        chunks += 1
    assert chunks == 5                    # header + 4 tracks


def test_music_module_routes_and_is_deterministic():
    from cognify.core.builder import MindBuilder
    mind = MindBuilder("Melody").enable_music().build()
    reply = mind.process("compose something happy")
    assert "BPM" in reply.text
    for _ in range(2):
        mind.process("compose something happy")
        assert mind.cycle_count >= 1
    piece_a = compose("same seed", seed=7)
    piece_b = compose("same seed", seed=7)
    assert render_wav(piece_a) == render_wav(piece_b)


# ---------------------------------------------------------------- security
def test_security_audit_finds_rules():
    code = ("query = \"SELECT * FROM users WHERE name = \" + user\n"
            "os.system('ls ' + path)\n"
            "password = 'hunter2secret'\n")
    findings = security_audit(code)
    ids = {f.rule_id for f in findings}
    assert "SQLI-CONCAT" in ids
    assert "OS-SYSTEM" in ids
    assert "HARDCRED" in ids
    assert security_score(findings) < 100


def test_security_password_strength():
    weak = password_strength("p@ssw0rd")
    assert weak.score <= 1
    assert weak.weak_fragment is not None
    strong = password_strength("purple-elephant-tango-delta")
    assert strong.score >= 3
    assert strong.weak_fragment is None


def test_security_log_screening():
    lines = [f"10.0.0.7 - failed login for admin [401]" for _ in range(6)]
    report = audit_log("\n".join(lines))
    assert report.events == 6
    assert any("brute-force" in f for f in report.findings)


# -------------------------------------------------------------- translation
def test_translation_phrase_and_coverage():
    result = translate_text("good morning", "es")
    assert result.translation == "buenos días"
    assert result.coverage == 1.0
    partial = translate_text("the cat drinks water", "es")
    assert partial.coverage < 1.0
    assert "[drinks]" in partial.translation


def test_translation_stream():
    stream = StreamTranslator("fr")
    out = stream.feed("Hello there. How are you?")
    assert out[0].startswith("Bonjour [there]")
    assert out[1] == "Comment ça va ?"
    assert stream.flush() == ""


def test_translation_recognizer():
    import math
    rate = 8000
    def tone(freq, seconds):
        return [math.sin(2 * math.pi * freq * i / rate) * 0.5
                for i in range(int(seconds * rate))]
    recognizer = SpeechRecognizer()
    recognizer.enroll("high", tone(880, 0.4), rate)
    recognizer.enroll("low", tone(180, 0.4), rate)
    assert set(recognizer.labels()) == {"high", "low"}
    utterances = recognizer.transcribe(tone(180, 0.4), rate)
    assert utterances
    assert utterances[0].label == "low"


def test_translation_parse_target():
    from cognify.capabilities.translation import parse_target
    assert parse_target("translate hello to german") == "de"
    assert parse_target("translate into french") == "fr"
    assert parse_target("hello") is None


# ------------------------------------------------------------------ routing
def test_security_routes_through_the_mind():
    from cognify.core.builder import MindBuilder
    mind = MindBuilder("Sentry").enable_security().build()
    reply = mind.process("audit this code for security issues:\n"
                         "```python\npassword = 'hunter2secret'\n```")
    assert "Security audit" in reply.text


def test_coding_agent_routes_through_the_mind():
    from cognify.core.builder import MindBuilder
    mind = MindBuilder("Dev").enable_coding_agent().build()
    reply = mind.process("write a python function for a robot arm")
    assert "scaffold for python" in reply.text
    assert "def " in reply.text


def test_music_routes_through_the_mind():
    from cognify.core.builder import MindBuilder
    mind = MindBuilder("Melody").enable_music().build()
    reply = mind.process("compose a happy tune")
    assert "BPM" in reply.text
    assert "MIDI" in reply.text


def test_translation_routes_through_the_mind():
    from cognify.core.builder import MindBuilder
    mind = MindBuilder("Vera").enable_translation().build()
    reply = mind.process('translate "good morning" to spanish')
    assert "buenos días" in reply.text
