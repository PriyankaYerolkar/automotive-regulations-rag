"""Smoke tests — confirm the package imports and basic plumbing works."""

import regcite
from regcite.config import settings
from regcite.generation.generate import DISCLAIMER


def test_version_is_set() -> None:
    assert regcite.__version__ == "0.1.0"


def test_disclaimer_present() -> None:
    assert "not legal advice" in DISCLAIMER.lower()


def test_settings_defaults() -> None:
    assert settings.top_k == 5
