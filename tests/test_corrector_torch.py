"""Корректор на настоящей (необученной) модели: сборка без противоречий."""
import math

import pytest

torch = pytest.importorskip("torch")

from sanskrit_tagger.corrector.corrector import (  # noqa: E402
    BASE_THRESHOLD, Corrector, apply_edits)
from sanskrit_tagger.corrector.model import EditTagger  # noqa: E402
from sanskrit_tagger.corrector.vocab import Vocab  # noqa: E402
from sanskrit_tagger.tagger_factory import get_corrector  # noqa: E402

TEXTS = ["कवक गम बव", "", "मगक वब " * 8, "ब", "xyz कव"]
CHANNEL = {"व": {"व": math.log(0.1), "ब": math.log(0.9)},
           "ब": {"ब": math.log(0.1), "व": math.log(0.9)}}


@pytest.fixture
def parts():
    torch.manual_seed(0)
    vocab = Vocab(list("कखगबवम "))
    model = EditTagger(len(vocab), d_model=32, n_layers=2, n_heads=2,
                       d_ff=64, max_len=64)
    return model.eval(), vocab


def check(corrector):
    results = corrector(TEXTS)
    assert len(results) == len(TEXTS)
    for source, result in zip(TEXTS, results):
        assert result.text == apply_edits(source, result.edits)
        for edit in result.edits:
            assert source[edit.start:edit.end] == edit.was
            assert BASE_THRESHOLD <= edit.confidence <= 1.0
            assert edit.was != edit.now
    assert [r.text for r in corrector(TEXTS, threshold=1.01)] == TEXTS
    assert corrector(TEXTS[0]).text == results[0].text
    return results


def test_heads_only(parts):
    model, vocab = parts
    results = check(get_corrector(model, vocab, device="cpu"))
    assert any(r.edits for r in results)    # необученная модель что-то правит


def test_hybrid(parts):
    model, vocab = parts
    hybrid = Corrector(model, vocab, lm=model, channel=CHANNEL, device="cpu")
    results = check(hybrid)
    # Замены гибрида — только на символы из матрицы путаницы или из
    # лучших вариантов головки; их уверенность считается из запаса.
    replaced = [e for r in results for e in r.edits
                if e.was and e.now and e.was in vocab]
    assert all(e.confidence > 0.5 for e in replaced)


def test_higher_threshold_never_adds_edits(parts):
    model, vocab = parts
    corrector = Corrector(model, vocab, device="cpu")
    loose = corrector(TEXTS, threshold=0.3)
    tight = corrector(TEXTS, threshold=0.5)
    for a, b in zip(loose, tight):
        assert len(b.edits) <= len(a.edits)
        assert all(e in a.edits for e in b.edits)
