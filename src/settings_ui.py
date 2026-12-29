"""Plain-language descriptions of generation settings for the UI.

The app compares the sidebar settings against the settings that produced
the batch on screen. These helpers turn that comparison into text a
visitor can act on: a one-line summary of a batch's settings, and a
list of what changed since that batch was generated.
"""

GENDER_LABELS = {
    "both": "Blended",
    "male": "Masculine",
    "female": "Feminine",
}


def _gender_label(value):
    return GENDER_LABELS.get(value, str(value).title())


def _prefix_label(value):
    prefix = (value or "").strip()
    return f"‘{prefix.capitalize()}’" if prefix else "any start"


def format_settings_summary(settings):
    """One-line summary of the settings a batch was generated with."""
    parts = [
        _gender_label(settings.get("gender", "both")),
        f"{settings.get('num_names', 0)} names",
        f"Creativity {settings.get('temperature', 0):.2f}",
        f"Focus {settings.get('top_k', 0)}",
        f"Max length {settings.get('max_length', 0)}",
    ]
    prefix = (settings.get("start_with") or "").strip()
    parts.append(
        f"Starts with {_prefix_label(prefix)}" if prefix else "Any start"
    )
    parts.append(
        "Only new names on" if settings.get("only_new", True)
        else "Only new names off"
    )
    return " · ".join(parts)


def describe_settings_changes(old, new):
    """Human-readable list of differences between two settings dicts.

    ``old`` is the batch on screen, ``new`` is the current sidebar
    state. Returns an empty list when nothing changed.
    """
    changes = []

    if old.get("gender") != new.get("gender"):
        changes.append(
            f"Gender {_gender_label(old.get('gender'))} → "
            f"{_gender_label(new.get('gender'))}"
        )
    if old.get("num_names") != new.get("num_names"):
        changes.append(
            f"Number of names {old.get('num_names')} → "
            f"{new.get('num_names')}"
        )
    if old.get("temperature") != new.get("temperature"):
        changes.append(
            f"Creativity {old.get('temperature', 0):.2f} → "
            f"{new.get('temperature', 0):.2f}"
        )
    if old.get("top_k") != new.get("top_k"):
        changes.append(
            f"Focus {old.get('top_k')} → {new.get('top_k')}"
        )
    if old.get("max_length") != new.get("max_length"):
        changes.append(
            f"Max length {old.get('max_length')} → "
            f"{new.get('max_length')}"
        )
    old_prefix = (old.get("start_with") or "").strip()
    new_prefix = (new.get("start_with") or "").strip()
    if old_prefix != new_prefix:
        changes.append(
            f"Starts with {_prefix_label(old_prefix)} → "
            f"{_prefix_label(new_prefix)}"
        )
    if old.get("only_new", True) != new.get("only_new", True):
        changes.append(
            "Only new names on"
            if new.get("only_new", True)
            else "Only new names off"
        )
    return changes
