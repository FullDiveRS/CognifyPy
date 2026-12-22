"""ROUND 23 — the merged code capability: WithCodingAgent/enable_coding_agent
merge into WithCode/enable_code, and the six agent addons (agent mode,
patch journal, workspace map, review notes, test report parser, command
allowlist). See FEATURES3.md."""

from cognify import MindBuilder
from cognify.capabilities.agent_addons import (
    AgentBundle, audit_code, detect_language, detect_task, draft_code,
    revise_code, verify_python)


def code_mind(**kw):
    m = MindBuilder("agent")
    return m.enable_code(**kw).build()


def the_capability(m):
    return [c for c in m.capabilities if getattr(c, "name", "") == "code"][0]


# ---- the merge -------------------------------------------------------

def test_with_code_enables_both_halves():
    m = code_mind()
    cap = the_capability(m)
    assert cap is not None
    assert hasattr(cap, "addons") and isinstance(cap.addons, AgentBundle)


def test_with_coding_agent_is_an_alias():
    m = MindBuilder("alias").with_coding_agent().build()
    assert the_capability(m) is not None
    m2 = MindBuilder("alias2").enable_coding_agent().build()
    assert the_capability(m2) is not None


def test_without_code_removes_the_whole_capability():
    m = MindBuilder("off").enable_code().without("code").build()
    assert all(getattr(c, "name", "") != "code" for c in m.capabilities)


# ---- agent mode ------------------------------------------------------

def test_agent_mode_full_loop():
    cap = the_capability(code_mind())
    run = cap.run_task("write a class that counts words", cycle=1)
    joined = " | ".join(run.steps)
    assert joined.startswith("plan:")
    assert "draft:" in joined and "audit:" in joined
    assert run.file_name.endswith(".py")
    assert run.code.startswith("class ")
    assert "Here is the draft:" in run.report


def test_agent_mode_verify_gate():
    cap = the_capability(code_mind())
    run = cap.run_task("write a script that says hi", cycle=1)
    assert run.verify_error is None  # valid python compiles
    broken = audit_code("def broken(:\n    pass\n")
    assert any(f.severity == "high" for f in broken)


def test_detect_and_draft_mirror_csharp():
    assert detect_language("a python script with def main") == "python"
    assert detect_language("using System; public class Foo") == "csharp"
    assert detect_task("write a class that parses") == "class"
    assert detect_task("write a function that adds") == "function"
    assert detect_task("write a script that converts") == "script"
    code = draft_code("write a function that adds numbers", "python", "function")
    assert code.startswith("def write_a_function")


def test_revise_and_compile_verify():
    code = "def  add (a,b):\n\treturn a+b   \n"
    findings = audit_code(code)
    revised, applied = revise_code(code, findings)
    assert "converted tabs to spaces" in applied
    assert verify_python(revised) is None


# ---- the addons ------------------------------------------------------

def test_patch_journal_records_runs():
    cap = the_capability(code_mind())
    cap.run_task("write a function that greets", cycle=1)
    cap.run_task("write a script that converts csv", cycle=2)
    assert cap.addons.journal.size == 2
    last = cap.addons.journal.last_patch()
    assert last is not None and last.startswith("agent-run:")


def test_workspace_map_tracks_files():
    cap = the_capability(code_mind())
    cap.run_task("write a class that parses json", cycle=1)
    summary = cap.addons.workspace.summary()
    assert "ParsesJson.py" in summary and "python" in summary


def test_review_notes_from_findings():
    notes = AgentBundle().review.notes_for(["medium: line 1 unresolved TODO marker"])
    assert notes[0].startswith("Review note:")
    clean = AgentBundle().review.notes_for([])
    assert "clean" in clean[0]


def test_test_report_parser():
    parser = AgentBundle().tests
    passed, failed, errors, verdict = parser.parse("3 passed, 1 failed, 2 errors")
    assert (passed, failed, errors) == (3, 1, 2)
    assert verdict.startswith("not green")
    _, _, _, green = parser.parse("5 passed")
    assert green == "all green — 5 passed"


def test_command_allowlist_default_deny():
    allow = AgentBundle().commands
    assert not allow.can_run("pytest -q")
    assert "report-only" in allow.verdict_for("pytest -q")
    allow.allow("pytest -q")
    assert allow.can_run("pytest -q")
    assert "allowed" in allow.verdict_for("pytest -q")
    allow.revoke("pytest -q")
    assert not allow.can_run("pytest -q")
