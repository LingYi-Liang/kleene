"""The independent CLI and Python API stay usable without a host installation."""

import os
import subprocess
import sys
from pathlib import Path


def test_optional_client_is_lazy_and_explains_a_missing_installation():
    import kleene

    base = Path(kleene.__file__).resolve().parents[1]
    script = """
import sys
sys.path.insert(0,sys.argv[1])
from kleene.deerflow import chat_once, stream_once
assert not any(n in sys.modules for n in ['deerflow', 'deerflow_extension_kleene'])
for fn in (chat_once,stream_once):
    try:
        fn("unused")
    except RuntimeError as e:
        assert 'deerflow-extension-kleene' in str(e)
    else:
        raise AssertionError("No host was installed")
"""
    subprocess.run([sys.executable, "-B", "-I", "-S", "-c", script, os.fspath(base)], check=True, timeout=10)


def test_python_entry_points_forward_arguments_and_results(monkeypatch):
    from types import SimpleNamespace

    from kleene import deerflow

    calls = []
    answer = object()

    def stub(message, **options):
        calls.append((message, options))
        return answer

    monkeypatch.setitem(
        sys.modules,
        "deerflow_extension_kleene",
        SimpleNamespace(embedded=SimpleNamespace(chat_once=stub, stream_once=stub)),
    )
    for fn in (deerflow.chat_once, deerflow.stream_once):
        assert fn("ask", thread_id="t", model_name="small") is answer
    assert calls == [("ask", {"thread_id": "t", "model_name": "small"})] * 2
