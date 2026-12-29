"""Name generation helpers shared by the Streamlit app and tests.

This module owns two pieces of behaviour that used to live inline in
``app.py``:

* prefix conditioning -- the whole "Start Names With" prefix is fed to the
  model as context (after the start token), instead of conditioning on the
  first letter and prepending the rest; and
* output hygiene -- de-duplication within a batch, a minimum name length,
  and optional filtering of names that already exist in the training data,
  with a bounded number of regeneration attempts.
"""

import re

import torch

try:  # package import (tests: ``from src.name_generation import ...``)
    from .utils import generate as _generate_tokens
except ImportError:  # app import (``src`` itself is on sys.path)
    from utils import generate as _generate_tokens

MIN_NAME_LENGTH = 3
_NON_LETTER = re.compile(r"[^a-z]")


def normalize_prefix(start_with):
    """Return the usable form of a user-supplied prefix (lowercase a-z)."""
    if not start_with:
        return ""
    return _NON_LETTER.sub("", str(start_with).strip().lower())


def build_prefix_context(dataset, prefix, batch_size, device="cpu"):
    """Build the initial token context for generation.

    The context is ``[start_token, *prefix_tokens]`` so the model continues
    from the entire prefix. With no prefix it is just ``[start_token]``,
    matching how the model was trained.
    """
    prefix = normalize_prefix(prefix)
    unknown = [ch for ch in prefix if ch not in dataset.stoi]
    if unknown:
        raise ValueError(
            "Start Names With can only use letters the model knows "
            f"(a-z); got {''.join(sorted(set(unknown)))!r}."
        )
    tokens = [0] + [dataset.stoi[ch] for ch in prefix]
    return torch.tensor([tokens] * batch_size, dtype=torch.long, device=device)


def select_names(
    candidates,
    *,
    existing_names=(),
    seen=None,
    only_new=True,
    min_length=MIN_NAME_LENGTH,
    max_length=None,
    prefix="",
    limit=None,
):
    """Filter raw candidates down to displayable names.

    Drops blanks, names shorter than ``min_length`` (or longer than
    ``max_length``), names that don't start with ``prefix``, duplicates
    (within the batch and against ``seen`` from earlier rounds), and --
    when ``only_new`` -- exact matches from ``existing_names``.
    Accepted names are added to ``seen`` when a set is supplied.
    """
    prefix = normalize_prefix(prefix)
    existing = {str(name).strip().lower() for name in existing_names}
    if seen is None:
        seen = set()
    accepted = []
    for candidate in candidates:
        if limit is not None and len(accepted) >= limit:
            break
        name = str(candidate).strip().lower()
        if len(name) < min_length:
            continue
        if max_length is not None and len(name) > max_length:
            continue
        if prefix and not name.startswith(prefix):
            continue
        if name in seen:
            continue
        if only_new and name in existing:
            continue
        seen.add(name)
        accepted.append(name)
    return accepted


def _generate_batch(model, dataset, batch_size, temperature, top_k, max_length, prefix):
    """Generate one raw batch of candidate names (unfiltered)."""
    device = next(model.parameters()).device
    prefix = normalize_prefix(prefix)
    # max_length is the maximum *total* name length, prefix included.
    steps = max_length - len(prefix)
    if steps <= 0:
        return []
    # Never ask for more continuation than the model's context allows.
    steps = min(steps, dataset.get_output_length() - 1 - len(prefix))
    if steps <= 0:
        return []

    context = build_prefix_context(dataset, prefix, batch_size, device=device)
    sampled = _generate_tokens(
        model,
        context,
        steps,
        temperature=temperature,
        top_k=top_k if top_k and top_k > 0 else None,
        do_sample=True,
    ).to("cpu")

    names = []
    prefix_len = len(prefix)
    for row in sampled.tolist():
        continuation = row[1 + prefix_len:]  # skip start token + prefix
        if 0 in continuation:
            continuation = continuation[: continuation.index(0)]
        names.append(prefix + dataset.decode(continuation))
    return names


def generate_filtered_names(
    model,
    dataset,
    num_names,
    temperature=1.0,
    top_k=10,
    max_length=12,
    start_with="",
    *,
    existing_names=(),
    only_new=True,
    min_length=MIN_NAME_LENGTH,
    max_rounds=12,
):
    """Generate up to ``num_names`` names that pass the hygiene filters.

    Regeneration is bounded by ``max_rounds`` batches, so restrictive
    settings (rare prefix + only-new + low temperature) return a short
    batch instead of looping forever. Callers should tell the user when
    fewer names than requested come back.
    """
    prefix = normalize_prefix(start_with)
    if prefix and len(prefix) >= max_length:
        raise ValueError(
            f"Start Names With ({prefix!r}) must be shorter than the "
            f"maximum name length ({max_length})."
        )
    # Validate prefix characters up front for a clear error message.
    build_prefix_context(dataset, prefix, 1)

    accepted = []
    seen = set()
    for _ in range(max_rounds):
        if len(accepted) >= num_names:
            break
        remaining = num_names - len(accepted)
        # Oversample: filters (duplicates / existing / too short) discard
        # a share of every batch, especially at low temperature.
        batch_size = min(max(remaining * 3, remaining + 10), 250)
        candidates = _generate_batch(
            model, dataset, batch_size, temperature, top_k, max_length, prefix
        )
        accepted.extend(
            select_names(
                candidates,
                existing_names=existing_names,
                seen=seen,
                only_new=only_new,
                min_length=min_length,
                max_length=max_length,
                prefix=prefix,
                limit=remaining,
            )
        )
    return accepted[:num_names]
