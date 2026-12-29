"""Tests for prefix conditioning and output hygiene."""

import torch

from src.data import CharDataset
from src.name_generation import (
    build_prefix_context,
    generate_filtered_names,
    normalize_prefix,
    select_names,
)


def _dataset():
    words = ["prakash", "pranita", "ram", "sagar", "kshama"]
    chars = sorted(set("".join(words)))
    return CharDataset(words, chars, max(len(w) for w in words))


class _RecordingModel(torch.nn.Module):
    """Fake model that always continues with 'a' and records its context."""

    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.contexts = []

    def get_block_size(self):
        return 32

    def forward(self, idx):
        self.contexts.append(idx.clone())
        logits = torch.full(
            (idx.size(0), idx.size(1), self.dataset.get_vocab_size()), -10.0
        )
        logits[:, -1, self.dataset.stoi["a"]] = 10.0
        return logits, None


def test_normalize_prefix():
    assert normalize_prefix(" Pr ") == "pr"
    assert normalize_prefix("Ksh!") == "ksh"
    assert normalize_prefix("") == ""
    assert normalize_prefix(None) == ""


def test_prefix_context_includes_whole_prefix():
    dataset = _dataset()
    context = build_prefix_context(dataset, "Pr", batch_size=2)
    expected = [0, dataset.stoi["p"], dataset.stoi["r"]]
    assert context.tolist() == [expected, expected]


def test_generation_conditions_on_whole_prefix_without_doubling():
    dataset = _dataset()
    model = _RecordingModel(dataset)
    names = generate_filtered_names(
        model,
        dataset,
        num_names=1,
        temperature=1.0,
        top_k=1,
        max_length=6,
        start_with="Pr",
        existing_names=[],
        only_new=True,
    )
    # First forward pass must see [start, p, r], not just [start, p].
    assert model.contexts[0][0].tolist() == [
        0,
        dataset.stoi["p"],
        dataset.stoi["r"],
    ]
    # Continuation is appended once: praaaa, never prpraaaa.
    assert names == ["praaaa"]


def test_select_names_filters_duplicates_short_and_existing():
    candidates = ["sagar", "Sagar", "ab", "manita", "manita", "ram", "sudeep"]
    selected = select_names(
        candidates,
        existing_names={"sagar", "ram"},
        only_new=True,
        min_length=3,
    )
    assert selected == ["manita", "sudeep"]


def test_select_names_keeps_existing_when_only_new_off():
    selected = select_names(
        ["sagar", "sagar", "ab"],
        existing_names={"sagar"},
        only_new=False,
        min_length=3,
    )
    assert selected == ["sagar"]


def test_select_names_enforces_prefix_and_max_length():
    selected = select_names(
        ["prakash", "ram", "pranitaaa", "priya"],
        only_new=False,
        min_length=3,
        max_length=7,
        prefix="pr",
    )
    assert selected == ["prakash", "priya"]
