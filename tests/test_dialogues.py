"""The paid dialogue script can be counted without calling a model."""

from scripts.try_dialogues import DIALOGUES, main


def test_dialogue_dry_run_sends_nothing(monkeypatch, capsys):
    def fail_read(*args, **kwargs):
        raise AssertionError(".env should not be required")

    monkeypatch.setattr("scripts.try_dialogues.read_env_file", fail_read)
    main(["--dry-run", "--model", "claude-haiku-5-5"])
    output = capsys.readouterr().out
    assert f"Dialogues: {len(DIALOGUES)}" in output
    assert len(DIALOGUES) == 14
    assert "Calls this run: up to 28" in output
    assert "No requests were sent." in output
