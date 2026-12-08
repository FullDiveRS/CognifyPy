"""Compatibility tests for the code tools: scaffolds, SQL dialects, the
string-aware analyzer and fence parsing — the Python mirror of the C#
``CodeCompatibilityTests`` (the mind-level tests go through the capability)."""
import pytest

from cognify.capabilities.code import (SqlDialect, analyze_code,
                                       extract_fenced_blocks,
                                       extract_unfenced_snippet,
                                       fence_language, generate_scaffold,
                                       guess_language, infer_dialect,
                                       is_supported_language, language_display_name,
                                       language_extension, normalize_hint,
                                       normalize_language, parse_code_request,
                                       scaffold_identifier, sql_limit_clause,
                                       sql_quote_identifier, uses_hash_comments)


# ---- Scaffolds --------------------------------------------------------------

def test_endpoint_orders_usings_before_namespace():
    source = generate_scaffold("user login", "endpoint", "csharp")["source"]

    usings = source.index("using System;")
    web_using = source.index("using Microsoft.AspNetCore.Builder;")
    ns = source.index("namespace Generated;")
    map_get = source.index("app.MapGet(")
    assert usings < ns, "System using must precede the namespace"
    assert usings < web_using < ns, "web usings must precede the namespace"
    assert map_get > ns, "the endpoint body follows the namespace"
    assert "Results.Ok" in source


def test_namespace_can_be_omitted():
    result = generate_scaffold("robot", "class", "csharp", namespace="")
    assert "namespace" not in result["source"].lower()
    assert "using System;" in result["source"]

    custom = generate_scaffold("robot", "class", "csharp", namespace="Demo.Api")
    assert "namespace Demo.Api;" in custom["source"]


def test_identifier_is_sanitized_and_never_a_keyword():
    assert scaffold_identifier("class", "class", "class", "python") == "Class_"
    assert scaffold_identifier("class", "class", "function", "python") == "class_"
    assert scaffold_identifier("for", "for", "loop", "python") == "for_"
    assert scaffold_identifier(None, "a robot class", "class", "python") == "Robot"
    assert scaffold_identifier(None, "a data loader", "function", "python") == "data_loader"
    assert scaffold_identifier("123 widgets", "123 widgets", "function",
                               "csharp").startswith("N")
    assert scaffold_identifier(None, "sum values", "function", "javascript") == "sumValues"
    assert scaffold_identifier(None, "sum values", "function", "csharp") == "SumValues"
    assert scaffold_identifier("select", "select", "query", "sql") == "select_data"
    assert scaffold_identifier("!!!", "!!!", "generic", "csharp") == "Thing"
    assert scaffold_identifier("!!!", "!!!", "generic", "python") == "thing"


def test_description_cannot_break_out_of_comments():
    js = generate_scaffold("x */ alert(1) /* y", "class", "javascript")["source"]
    assert "*/ alert(1)" not in js

    py = generate_scaffold('say """hello"""', "class", "python")["source"]
    assert '"""say \'\'\'hello\'\'\'"""' in py

    cs = generate_scaffold("line one\nline two", "class", "csharp")["source"]
    assert "/// line one line two" in cs
    assert "\nline two" not in cs


def test_typescript_template_has_typed_signatures():
    result = generate_scaffold("sort items", "function", "typescript")
    assert result["language"] == "typescript"
    assert "export function" in result["source"]
    assert "(items: string[]): string[]" in result["source"]
    assert "module.exports" not in result["source"]


@pytest.mark.parametrize("kind", ["class", "function", "loop", "endpoint"])
def test_generated_csharp_scaffolds_have_balanced_brackets(kind):
    result = generate_scaffold("sample task", kind, "csharp")
    metrics = analyze_code(result["source"], language="csharp")
    assert metrics.brackets_balanced, metrics.findings
    assert metrics.language == "csharp"


# ---- SQL dialects -----------------------------------------------------------

def test_sql_follows_the_requested_dialect():
    sql_server = generate_scaffold("recent orders for SQL Server", "query", "sql")["source"]
    assert "SELECT TOP (100) *" in sql_server
    assert "DATEADD(DAY, -7" in sql_server
    assert "LIMIT" not in sql_server

    my_sql = generate_scaffold("recent orders in MySQL", "query", "sql")["source"]
    assert "NOW() - INTERVAL 7 DAY" in my_sql
    assert "LIMIT 100" in my_sql
    assert "FROM `recent_orders`" in my_sql

    oracle = generate_scaffold("recent orders on Oracle", "query", "sql")["source"]
    assert "SYSDATE - 7" in oracle
    assert "FETCH FIRST 100 ROWS ONLY" in oracle

    sqlite = generate_scaffold("recent orders from sqlite", "query", "sql")["source"]
    assert "DATE('now', '-7 days')" in sqlite
    assert "LIMIT 100" in sqlite

    postgres = generate_scaffold("recent orders", "query", "sql")["source"]
    assert "CURRENT_DATE - INTERVAL '7 days'" in postgres
    assert "LIMIT 100" in postgres
    assert "PostgreSQL" in postgres


def test_sql_dialect_helpers_are_consistent():
    assert infer_dialect("T-SQL report") == SqlDialect.SQLSERVER
    assert infer_dialect("MariaDB report") == SqlDialect.MYSQL
    assert infer_dialect("PL/SQL report") == SqlDialect.ORACLE
    assert infer_dialect("sqlite report") == SqlDialect.SQLITE
    assert infer_dialect(None) == SqlDialect.POSTGRES
    assert infer_dialect(None, SqlDialect.ORACLE) == SqlDialect.ORACLE
    assert sql_limit_clause(SqlDialect.POSTGRES, 0) == ""
    assert sql_limit_clause(SqlDialect.SQLSERVER, 10) == ""
    assert sql_quote_identifier(SqlDialect.SQLSERVER, "orders") == "[orders]"
    assert sql_quote_identifier(SqlDialect.SQLSERVER, "2024") == "[t_2024]"


# ---- Analyzer ----------------------------------------------------------------

def test_analyzer_ignores_brackets_inside_strings_and_comments():
    source = (
        'var s = "((( not code {{{{";\n'
        'var t = "a \\"quoted\\" ) bracket";\n'
        'Console.WriteLine("}"); // ))))\n'
        "/* {{{{ (((( }}}} */\n"
        "var open = (1 + 2) * (3 - 4);\n"
    )
    metrics = analyze_code(source, language="csharp")
    assert metrics.brackets_balanced, metrics.findings
    assert metrics.first_unbalanced_line == 0


def test_analyzer_reports_the_line_of_a_stray_closer():
    metrics = analyze_code("var a = (1 + 2);\n}\nvar b = 3;", language="csharp")
    assert not metrics.brackets_balanced
    assert metrics.first_unbalanced_line == 2
    assert metrics.unbalanced_bracket == "}"
    assert any("line 2" in finding for finding in metrics.findings)


def test_analyzer_reports_an_unclosed_opener():
    metrics = analyze_code("var a = (1 + 2;\nvar b = 3;", language="csharp")
    assert not metrics.brackets_balanced
    assert metrics.unbalanced_bracket == "("
    assert any("never closed" in finding for finding in metrics.findings)


def test_analyzer_counts_directives_as_code():
    source = "#region Helpers\npublic class A { }\n#endregion\n#nullable enable\n// a real comment\n"
    metrics = analyze_code(source, language="csharp")
    assert metrics.code_lines == 4
    assert metrics.comment_lines == 1
    assert metrics.language == "csharp"


def test_analyzer_handles_python_comments_indentation_and_docstrings():
    source = (
        "class Greeter:\n"
        "    def greet(self, name):\n"
        "        # comment mentioning a bracket: )\n"
        '        text = f"hi {name}"\n'
        "        if name:\n"
        "            return text # trailing ) (\n"
        '        return "hi"\n'
        "\n"
    )
    metrics = analyze_code(source)
    assert metrics.language == "python"
    assert metrics.brackets_balanced
    assert metrics.max_nesting_depth >= 3
    assert metrics.comment_lines == 1  # the trailing "# ..." sits on a code line
    assert metrics.code_lines == 6


def test_analyzer_lint_findings():
    source = "var a = 1;   \n// TODO: fix this\nvar b = 2; // " + "x" * 130 + "\n"
    metrics = analyze_code(source, language="csharp")
    assert any("trailing whitespace" in f for f in metrics.findings)
    assert any("TODO" in f for f in metrics.findings)
    assert any("exceed 120" in f for f in metrics.findings)
    assert metrics.todo_count == 1
    assert metrics.max_line_length > 120


def test_analyzer_flags_deep_nesting_and_empty_catch():
    source = (
        "void M() {\n"
        "  if (a) { if (b) { if (c) { if (d) { if (e) { if (f) { while (g) { ; } } } } } } }\n"
        "  try { } catch { }\n"
        "}\n"
    )
    metrics = analyze_code(source, language="csharp")
    assert metrics.max_nesting_depth >= 7
    assert any("extracting a method" in f for f in metrics.findings)
    assert any("swallows errors" in f for f in metrics.findings)
    assert all(len(t) >= 4 for t in metrics.frequent_tokens)


def test_analyzer_flags_mixed_indentation_and_line_endings():
    metrics = analyze_code("if (a) {\r\n\treturn 1;\r\n    return 2;\r\n}\r\nvar x = 1;\n",
                           language="csharp")
    assert metrics.mixed_indentation
    assert any("tabs and spaces" in f for f in metrics.findings)
    assert any("CRLF and LF" in f for f in metrics.findings)


def test_analyzer_honours_a_language_hint():
    source = "-- a note\nSELECT 1 AS value FROM dual;\n"
    metrics = analyze_code(source, language="sql")
    assert metrics.language == "sql"
    assert metrics.comment_lines == 1
    assert metrics.code_lines == 1

    hinted = analyze_code(source, language="C#")
    assert hinted.language == "csharp"


def test_guesses_more_languages():
    assert guess_language('import java.util.List;\npublic class A { System.out.println("x"); }') == "java"
    assert guess_language("export function f(items: string[]): string[] { return items; }") == "typescript"
    assert guess_language("interface User { name: string; age: number; }") == "typescript"
    assert guess_language("const x = 1;\nfunction f(a) { return a; }\nmodule.exports = { f };") == "javascript"
    assert guess_language("package main\n\nfunc main() {\n\tx := 1\n\t_ = x\n}") == "go"
    assert guess_language("fn main() {\n    let mut x = 1;\n    x += 1;\n}") == "rust"
    assert guess_language("#include <iostream>\nint main() { std::cout << 1; }") == "cpp"
    assert guess_language("#!/bin/bash\nif [ -f x ]; then\n  echo \"x\"\nfi") == "bash"
    assert guess_language('{\n  "name": "x",\n  "count": 2\n}') == "json"
    assert guess_language("<!DOCTYPE html>\n<html><body><p>hi</p></body></html>") == "html"
    assert guess_language("using System;\npublic class A { }") == "csharp"
    assert guess_language("the quick brown fox jumps over the lazy dog") == "unknown"


def test_languages_normalize_aliases():
    assert normalize_language("C#") == "csharp"
    assert normalize_language("Python 3") == "python"
    assert normalize_language("TS") == "typescript"
    assert normalize_language("PostgreSQL") == "sql"
    assert language_extension("python") == ".py"
    assert language_display_name("csharp") == "C#"
    assert is_supported_language("javascript")
    assert not is_supported_language("cobol")
    assert uses_hash_comments("yaml")


# ---- Fence parsing -----------------------------------------------------------

def test_fences_tilde_info_strings_and_multiple_blocks():
    text = ('Before.\n```csharp title="A.cs"\npublic class A { }\n```\n'
            "Middle.\n~~~sql\nSELECT 1;\n~~~\nAfter.")
    blocks = extract_fenced_blocks(text)

    assert len(blocks) == 2
    assert blocks[0][1] == "csharp"
    assert "public class A" in blocks[0][0]
    assert blocks[1][1] == "sql"
    assert "SELECT 1" in blocks[1][0]
    assert "Before." not in blocks[0][0]
    assert "After." not in blocks[1][0]


def test_fences_ignore_inline_code_and_empty_blocks():
    assert extract_fenced_blocks("Use `Console.WriteLine()` here.") == []
    assert extract_fenced_blocks("```\n   \n```") == []
    assert extract_fenced_blocks("") == []
    assert fence_language("cs") == "csharp"
    assert fence_language("sh") == "bash"
    assert fence_language("") is None


def test_extract_unfenced_snippet():
    snippet = extract_unfenced_snippet("def add(a, b):\n    total = a + b\n    return total")
    assert snippet is not None and snippet[1] == "python"
    assert extract_unfenced_snippet("what does this do?\nwhy is it slow?\nplease explain") is None


# ---- Request parsing and the capability --------------------------------------

def test_request_parsing_rejects_media_and_prose():
    assert parse_code_request("generate an image of a cat") is None
    assert parse_code_request("make a video of a bouncing ball") is None
    assert parse_code_request("what is the capital of France?") is None
    assert parse_code_request("   ") is None


def test_request_parsing_language_kind_and_description():
    ts = parse_code_request("Could you please write a TypeScript function that sorts items?")
    assert ts is not None
    assert ts["language"] == "typescript"
    assert ts["kind"] == "function"
    assert ts["description"] == "function that sorts items?"

    assert parse_code_request("write a go function that reads a file")["language"] == "go"

    loop = parse_code_request("make me a python loop over the names")
    assert loop["language"] == "python"
    assert loop["kind"] == "loop"
    assert loop["description"] == "loop over the names"

    endpoint = parse_code_request("give me a rest endpoint for user login")
    assert endpoint["kind"] == "endpoint"
    assert endpoint["language"] == "csharp"

    query = parse_code_request("write a sqlite query for recent orders")
    assert query["language"] == "sql"
    assert query["kind"] == "query"

    preferred = parse_code_request("write a class for a robot", preferred_language="python")
    assert preferred["language"] == "python"


def test_capability_generates_typescript_on_request():
    from cognify.capabilities.code import CodeCapability
    from cognify.core.stimulus import Stimulus
    percept = CodeCapability().handle(
        Stimulus.text("write a typescript function that sorts items"))
    assert percept.kind == "generation"
    assert percept.language == "typescript"
    assert "export function" in percept.details["code"]
    assert "TypeScript" in percept.description


def test_capability_still_generates_python_templates():
    from cognify.capabilities.code import CodeCapability
    from cognify.core.stimulus import Stimulus
    percept = CodeCapability().handle(
        Stimulus.text("write a function that adds two numbers"))
    assert percept.kind == "generation"
    assert percept.language == "python"
    assert percept.details["function"] == "add_numbers"


def test_capability_analyzes_every_block_in_a_message():
    from cognify.capabilities.code import CodeCapability
    from cognify.core.stimulus import Stimulus
    text = ("```python\ndef f():\n    return 1\n```\nand\n"
            "```javascript\nfunction g() { return 1; }\n```")
    percept = CodeCapability().handle(Stimulus.text(text))
    assert percept.kind == "analysis"
    assert percept.details["snippets"] == 2
    assert percept.details["languages"] == ["python", "javascript"]


def test_capability_ignores_brackets_in_strings():
    from cognify.capabilities.code import CodeCapability
    from cognify.core.stimulus import Stimulus
    text = (
        "check this:\n"
        "```csharp\n"
        'var s = "((( not code";\n'
        "var t = (1 + 2) * (3 - 4);\n"
        "```\n"
    )
    percept = CodeCapability().handle(Stimulus.text(text))
    assert percept.kind == "analysis"
    assert "Nothing to complain about" in percept.description
