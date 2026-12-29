"""Tests for the settings summary / diff text shown in the app."""

from src.settings_ui import describe_settings_changes, format_settings_summary

BASE = {
    "gender": "both",
    "num_names": 9,
    "temperature": 1.0,
    "top_k": 10,
    "max_length": 12,
    "start_with": "",
    "only_new": True,
}


def test_summary_uses_friendly_labels():
    summary = format_settings_summary({**BASE, "start_with": "pr"})
    assert summary == (
        "Blended · 9 names · Creativity 1.00 · Focus 10 · "
        "Max length 12 · Starts with ‘Pr’ · Only new names on"
    )


def test_summary_without_prefix():
    assert "Any start" in format_settings_summary(BASE)
    assert "Only new names off" in format_settings_summary(
        {**BASE, "only_new": False}
    )


def test_no_changes_is_empty():
    assert describe_settings_changes(BASE, dict(BASE)) == []


def test_changes_cover_every_setting():
    new = {
        "gender": "female",
        "num_names": 12,
        "temperature": 1.3,
        "top_k": 5,
        "max_length": 10,
        "start_with": "pr",
        "only_new": False,
    }
    assert describe_settings_changes(BASE, new) == [
        "Gender Blended → Feminine",
        "Number of names 9 → 12",
        "Creativity 1.00 → 1.30",
        "Focus 10 → 5",
        "Max length 12 → 10",
        "Starts with any start → ‘Pr’",
        "Only new names off",
    ]


def test_prefix_removed_and_only_new_turned_on():
    old = {**BASE, "start_with": "ksh", "only_new": False}
    assert describe_settings_changes(old, BASE) == [
        "Starts with ‘Ksh’ → any start",
        "Only new names on",
    ]
