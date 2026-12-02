# Author: Xin Zhou (Student ID: 42742822)
# Contributor: Yuxiao Xiao (Student ID: 62185048)
# SWE 270P Final Project - AI Coder: tests for workspace tools and LLM clients.
"""Unit tests for `ai_coder.workspace` and `ai_coder.llm_client`."""

import httpx
import pytest

from ai_coder.config import Settings
from ai_coder.llm_client import LLMError, MockClient, OllamaClient, OpenAICompatClient, make_client
from ai_coder.workspace import Workspace, parse_pytest_counts, safe_test_env


def test_write_read_list_and_path_escape(tmp_path):
    """Workspace files can be written, read and listed, but not outside the root."""
    ws = Workspace(tmp_path)
    ws.write_files({"pkg/a.py": "A = 1\n", "README.md": "hi"})
    assert ws.list_files() == ["README.md", "pkg/a.py"]
    assert ws.read_files(["pkg/a.py", "missing.py"]) == {"pkg/a.py": "A = 1\n"}
    with pytest.raises(ValueError):
        ws.write_files({"../outside.py": "x"})


def test_check_syntax_reports_errors(tmp_path):
    """Syntax errors are reported per file."""
    ws = Workspace(tmp_path)
    ws.write_files({"good.py": "x = 1\n", "bad.py": "def f(:\n"})
    errors = ws.check_syntax()
    assert [e["path"] for e in errors] == ["bad.py"]


def test_extract_api_lists_public_signatures(tmp_path):
    """The API summary lists public signatures and hides private names."""
    ws = Workspace(tmp_path)
    ws.write_files({"pkg/m.py": (
        '"""Mod."""\nLIMIT = 5\n\nclass Store:\n    """A store."""\n    def __init__(self, path: str = ":memory:"):\n'
        '        pass\n    def get(self, key: int) -> str:\n        """Get one."""\n        return ""\n'
        '    def _hidden(self):\n        pass\n\ndef helper(x, y=2) -> int:\n    return x\n'),
        "tests/test_x.py": "def test_a(): pass\n"})
    api = ws.extract_api()
    assert "class Store():  # A store." in api
    assert "def get(self, key: int) -> str  # Get one." in api
    assert "def helper(x, y=2) -> int" in api and "LIMIT = 5" in api
    assert "_hidden" not in api and "test_a" not in api


def test_run_tests_on_reference_project(reference_project):
    """pytest runs in the workspace and its counts are parsed."""
    report = Workspace(reference_project).run_tests(timeout=120)
    assert report["success"] and report["failed"] == 0 and report["passed"] >= 20


def test_add_headers_is_idempotent(tmp_path):
    """Author headers are added once and never twice."""
    ws = Workspace(tmp_path)
    ws.write_files({"a.py": "x = 1\n"})
    header = "# Author: Me (Student ID: 1)\n"
    assert ws.add_headers(header) == ["a.py"]
    assert ws.add_headers(header) == []
    assert ws.read_file("a.py").startswith("# Author: Me")


def test_parse_pytest_counts():
    """Passed, failed and error counts are read from pytest's summary."""
    counts = parse_pytest_counts("....F\n=== 1 failed, 4 passed, 2 errors in 0.3s ===")
    assert (counts["passed"], counts["failed"], counts["errors"]) == (4, 1, 2)
    assert parse_pytest_counts("collection error")["passed"] == 0


def test_make_client_picks_provider():
    """The client factory returns the class for each provider."""
    assert isinstance(make_client(Settings(provider="mock")), MockClient)
    assert isinstance(make_client(Settings(provider="openai")), OpenAICompatClient)
    assert isinstance(make_client(Settings(provider="ollama")), OllamaClient)


def test_ollama_client_reads_token_counts(monkeypatch):
    """The Ollama client reads token counts from the server reply."""
    def fake_post(url, json, timeout, **kw):
        """Stand-in for httpx.post that returns a canned response."""
        assert url.endswith("/api/chat") and json["options"]["num_ctx"] > 0
        return httpx.Response(200, json={"message": {"content": "hello"}, "prompt_eval_count": 12,
                                         "eval_count": 3}, request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", fake_post)
    text, record = OllamaClient(Settings(provider="ollama")).chat("coder", "sys", "user")
    assert text == "hello" and record.prompt_tokens == 12 and record.completion_tokens == 3
    assert not record.estimated


def test_openai_client_reads_usage_and_errors(monkeypatch):
    """The OpenAI-compatible client reads usage and raises on errors."""
    def fake_post(url, json, headers, timeout):
        """Stand-in for httpx.post that returns a canned response."""
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}],
                                         "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
                              request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", fake_post)
    _, record = OpenAICompatClient(Settings(provider="openai")).chat("tester", "s", "u")
    assert record.total_tokens == 9

    def failing_post(*a, **k):
        """Stand-in for httpx.post that always fails to connect."""
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "post", failing_post)
    with pytest.raises(LLMError):
        OpenAICompatClient(Settings(provider="openai", max_retries=0)).chat("tester", "s", "u")


def test_openai_client_retries_rate_limit_and_counts_reasoning(monkeypatch):
    """Gemini-style: first a 429, then a reply whose total includes thinking tokens."""
    replies = [
        httpx.Response(429, headers={"retry-after": "1"}, json={"error": "quota"}),
        httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 40}}),
    ]
    sleeps, payloads = [], []

    def fake_post(url, json, headers, timeout):
        """Stand-in for httpx.post that returns a canned response."""
        payloads.append(json)
        resp = replies.pop(0)
        resp.request = httpx.Request("POST", url)
        return resp
    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr("ai_coder.llm_client.time.sleep", sleeps.append)
    settings = Settings(provider="openai", model="gemini-x", reasoning_effort="low",
                        base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    text, record = OpenAICompatClient(settings).chat("coder", "s", "u")
    assert text == "ok" and sleeps == [1.0]
    assert payloads[0]["reasoning_effort"] == "low"
    assert record.prompt_tokens == 10 and record.completion_tokens == 30


def test_safe_test_env_drops_secrets():
    """Secret-looking variables are removed from the test environment."""
    env = safe_test_env({"LLM_API_KEY": "sk-1", "GEMINI_API_KEY": "g", "GITHUB_TOKEN": "t",
                         "DB_PASSWORD": "p", "PATH": "/bin", "AUTHOR_NAME": "Me", "LLM_MODEL": "m"})
    assert env == {"PATH": "/bin", "AUTHOR_NAME": "Me", "LLM_MODEL": "m"}


def test_generated_tests_cannot_read_api_key(tmp_path, monkeypatch):
    """Generated tests run without access to LLM_API_KEY."""
    monkeypatch.setenv("LLM_API_KEY", "sk-secret")
    ws = Workspace(tmp_path)
    ws.write_files({"tests/test_env.py": (
        "import os\n\ndef test_no_key():\n    assert 'LLM_API_KEY' not in os.environ\n")})
    report = ws.run_tests(timeout=60)
    assert report["success"], report["output"]


def test_snapshot_and_restore(tmp_path):
    """A snapshot restores changed, deleted and newly created files."""
    ws = Workspace(tmp_path)
    ws.write_files({"a.py": "x = 1\n", "pkg/b.py": "y = 2\n"})
    assert ws.snapshot("s") == 2
    ws.write_files({"a.py": "x = 99\n", "new.py": "z = 3\n"})
    (tmp_path / "pkg" / "b.py").unlink()
    assert ws.restore("s") == ["a.py", "new.py", "pkg/b.py"]
    assert ws.read_files(["a.py", "pkg/b.py"]) == {"a.py": "x = 1\n", "pkg/b.py": "y = 2\n"}
    assert ws.list_files() == ["a.py", "pkg/b.py"]
    assert ws.restore("s") == []
    with pytest.raises(KeyError):
        ws.restore("missing")


def test_openai_client_json_mode_with_fallback(monkeypatch):
    """JSON mode is sent as response_format; a server that rejects it is retried
    once without it and not asked again."""
    payloads = []

    def fake_post(url, json, headers, timeout):
        """Stand-in for httpx.post that returns a canned response."""
        payloads.append(dict(json))
        if "response_format" in json:
            return httpx.Response(400, json={"error": "response_format not supported"},
                                  request=httpx.Request("POST", url))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
                              request=httpx.Request("POST", url))
    monkeypatch.setattr(httpx, "post", fake_post)
    client = OpenAICompatClient(Settings(provider="openai", max_retries=0))
    assert client.chat("analyst", "s", "u", json_mode=True)[0] == "{}"
    assert payloads[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in payloads[1]
    client.chat("architect", "s", "u", json_mode=True)
    assert len(payloads) == 3 and "response_format" not in payloads[2]
    client.chat("coder", "s", "u")  # plain calls never send it
    assert "response_format" not in payloads[3]


def test_run_tests_does_not_inherit_stdin(tmp_path, monkeypatch):
    """pytest must not inherit the MCP stdin pipe (that hangs on Windows)."""
    import subprocess
    seen = {}
    real_run = subprocess.run

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_run(*args, **kwargs)
    monkeypatch.setattr(subprocess, "run", spy)
    ws = Workspace(tmp_path)
    ws.write_files({"tests/test_ok.py": "def test_ok():\n    assert True\n"})
    assert ws.run_tests(timeout=60)["success"]
    assert seen["stdin"] is subprocess.DEVNULL



# ---- Python 3.10-3.13 compatibility of generated code ---------------------------------

def test_future_annotations_go_after_docstring_and_comments():
    """The future import is placed after header comments and the module docstring."""
    from ai_coder.workspace import FUTURE_ANNOTATIONS, add_future_annotations
    source = '# Author: Me\n"""Module docstring."""\n\nimport os\n\n\ndef f(x: int) -> int:\n    return x\n'
    lines = add_future_annotations(source).splitlines()
    assert lines[:3] == ["# Author: Me", '"""Module docstring."""', FUTURE_ANNOTATIONS]
    no_doc = add_future_annotations("# c\nimport os\nX: int = 1\n").splitlines()
    assert no_doc == ["# c", FUTURE_ANNOTATIONS, "import os", "X: int = 1"]


def test_future_annotations_leaves_other_code_alone():
    """No annotations, already present, or not parseable: the source is unchanged."""
    from ai_coder.workspace import add_future_annotations
    for source in ("x = 1\n", "from __future__ import annotations\ndef f(a: int): pass\n",
                   "def f(:\n", "", '"""Only a docstring."""'):
        assert add_future_annotations(source) == source
    windows = 'def f(a: int):\r\n    return a\r\n'
    assert add_future_annotations(windows).startswith("from __future__ import annotations\r\n")


def test_written_module_with_new_style_annotation_imports_on_this_python(tmp_path):
    """`callable | None` fails at import on Python 3.10-3.13 unless annotations are deferred."""
    import subprocess
    import sys
    Workspace(tmp_path).write_files({"mod.py": (
        '"""Sends things."""\n\n\ndef send(sender: callable | None = None) -> None:\n'
        '    """Send."""\n    return None\n')})
    proc = subprocess.run([sys.executable, "-c", "import mod"], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "from __future__ import annotations" in (tmp_path / "mod.py").read_text()


def test_check_syntax_rejects_syntax_newer_than_python_310(tmp_path):
    """Syntax from Python 3.11+ is reported even when AI Coder itself runs on a newer Python."""
    ws = Workspace(tmp_path)
    ws.write_files({"ok.py": "x = 1\n",
                    "groups.py": "try:\n    pass\nexcept* ValueError:\n    pass\n",
                    "alias.py": "type Number = int\n"})
    bad = sorted(e["path"] for e in ws.check_syntax())
    assert bad == ["alias.py", "groups.py"]
