import os

from app.ingest.pipeline import is_diarization_enabled


def test_env_false_blocks_ui_true(monkeypatch):
    monkeypatch.setenv("ENABLE_DIARIZATION", "false")
    assert is_diarization_enabled(True) is False


def test_env_true_allows_ui_true(monkeypatch):
    monkeypatch.setenv("ENABLE_DIARIZATION", "true")
    assert is_diarization_enabled(True) is True


def test_env_true_respects_ui_false(monkeypatch):
    monkeypatch.setenv("ENABLE_DIARIZATION", "true")
    assert is_diarization_enabled(False) is False


def test_none_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("ENABLE_DIARIZATION", "true")
    assert is_diarization_enabled(None) is True
    monkeypatch.setenv("ENABLE_DIARIZATION", "false")
    assert is_diarization_enabled(None) is False
