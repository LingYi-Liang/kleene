"""The optional terminal command must not change the caller's process or streams."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kleene import cli


@pytest.fixture
def launch(monkeypatch):
    runner = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(subprocess, "run", runner)
    return runner


@pytest.fixture
def available(monkeypatch):
    spec = SimpleNamespace(submodule_search_locations=["installed"])
    monkeypatch.setattr(cli, "find_spec", lambda name: spec)
    monkeypatch.setattr(cli, "PathFinder", SimpleNamespace(find_spec=lambda name, path: spec))


@pytest.mark.parametrize("argv", [["--help"], ["deerflow", "--help"], ["deerflow", "--json", "-h"]])
def test_help_does_not_require_a_runtime(argv, launch, capsys, monkeypatch):
    monkeypatch.setattr(cli, "find_spec", lambda _: pytest.fail("unexpected runtime lookup"))
    with pytest.raises(SystemExit) as result:
        cli.main(argv)
    assert result.value.code == 0
    assert "deerflow" in capsys.readouterr().out
    launch.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["extensions", "install"],
        ["threads", "list"],
        ["--pr", "question"],
        ["--print", "--json"],
        ["--tui", "--print=question"],
        ["--json", "--tui-transparent"],
        ["--cli", "--tui"],
        ["--print", "--js", "other"],
    ],
)
def test_reject_unintended_surfaces_and_conflicting_modes(args, launch, capsys, monkeypatch):
    monkeypatch.setenv("DEER_FLOW_TUI", "1")
    assert cli.main(["deerflow", *args]) == 2
    captured = capsys.readouterr()
    assert not captured.out and "--print" in captured.err
    launch.assert_not_called()


@pytest.mark.parametrize("missing", ["deerflow", "deerflow_extension_api", "deerflow_extension_kleene", "worker"])
def test_missing_dependency_is_local_actionable_and_private(missing, available, launch, capsys, monkeypatch):
    if missing == "worker":
        monkeypatch.setattr(cli.PathFinder, "find_spec", lambda name, path: None)
    else:
        existing = cli.find_spec
        monkeypatch.setattr(cli, "find_spec", lambda name: None if name == missing else existing(name))
    assert cli.main(["deerflow", "--json", "private-prompt"]) == 2
    captured = capsys.readouterr()
    assert not captured.out and "deerflow-extension-kleene" in captured.err
    assert "private-prompt" not in captured.err
    launch.assert_not_called()


@pytest.mark.parametrize(
    ("args", "rc"),
    [
        (["--print"], 0),
        (["--json", "--recursion-limit", "200", "原样保留 & $HOME"], 1),
        (["--cli", "--resume=thread", "--", "--tui"], 2),
        (["--tui", "--tui-transparent", "a message"], 7),
    ],
)
def test_forward_unmodified_arguments_and_inherit_streams(args, rc, available, launch, capsys, monkeypatch):
    before = dict(sys.modules)
    launch.return_value.returncode = rc
    monkeypatch.setattr(sys, "argv", ["kleene", "deerflow", *args])
    assert cli.main() == rc
    launch.assert_called_once_with(
        [sys.executable, "-P", "-m", "deerflow_extension_kleene.embedded", *args], check=False
    )
    assert not [name for name in sys.modules.keys() - before.keys() if name.startswith("deerflow")]
    assert capsys.readouterr() == ("", "")


def test_subprocess_failure_never_retries_or_prints_the_input(available, launch, capsys):
    launch.side_effect = OSError("private-prompt")
    assert cli.main(["deerflow", "--json", "private-prompt"]) == 2
    out, err = capsys.readouterr()
    assert not out and err and "private-prompt" not in err
    launch.assert_called_once()


def test_interrupt_preserves_standard_exit_status(available, launch):
    launch.side_effect = KeyboardInterrupt
    assert cli.main(["deerflow", "--print", "question"]) == 130
    launch.assert_called_once()


def test_sigint_in_the_worker_maps_to_shell_status(available, launch):
    launch.return_value.returncode = -2
    assert cli.main(["deerflow", "--json", "question"]) == 130
    launch.assert_called_once()
