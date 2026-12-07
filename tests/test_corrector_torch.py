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


# --- денойзер и выбор модели ------------------------------------------------

@pytest.fixture
def denoiser(parts):
    model, vocab = parts
    model.config["decode"] = "denoise"
    return model, vocab


def test_denoiser(denoiser):
    model, vocab = denoiser
    corrector = get_corrector(model, vocab, device="cpu")
    assert corrector.kind == "denoiser"
    check(corrector)


def test_denoiser_ignores_the_hybrid(denoiser):
    model, vocab = denoiser
    plain = Corrector(model, vocab, device="cpu")
    hybrid = Corrector(model, vocab, lm=model, channel=CHANNEL,
                       device="cpu")
    assert hybrid.lm is None
    assert [r.text for r in hybrid(TEXTS)] == [r.text for r in plain(TEXTS)]


def test_old_model_is_still_a_tagger(parts):
    model, vocab = parts
    assert Corrector(model, vocab, device="cpu").kind == "tagger"


class EntryNotFoundError(Exception):
    """Как у huggingface_hub: файла в репозитории нет."""


def fake_hub(monkeypatch, tmp_path, parts, with_denoiser):
    import huggingface_hub

    model, vocab = parts
    files = {}
    model.save(tmp_path / "edit_tagger.pth")
    files["edit_tagger.pth"] = tmp_path / "edit_tagger.pth"
    model.save(tmp_path / "encoder.pth")
    files["encoder.pth"] = tmp_path / "encoder.pth"
    vocab.save(tmp_path / "vocab.json")
    files["vocab.json"] = tmp_path / "vocab.json"
    (tmp_path / "confusion.json").write_text('{"per_char": {}}',
                                             encoding="utf-8")
    files["confusion.json"] = tmp_path / "confusion.json"
    if with_denoiser:
        model.config["decode"] = "denoise"
        model.save(tmp_path / "denoiser.pth")
        model.config.pop("decode")
        files["denoiser.pth"] = tmp_path / "denoiser.pth"
    asked = []

    def download(repo_id, name, revision=None, **kw):
        asked.append(name)
        if name not in files:
            raise EntryNotFoundError(name)
        return str(files[name])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return asked


def test_hub_takes_the_denoiser_when_it_is_there(monkeypatch, tmp_path,
                                                 parts):
    from sanskrit_tagger.corrector.hub import load_corrector

    asked = fake_hub(monkeypatch, tmp_path, parts, with_denoiser=True)
    corrector = load_corrector(device="cpu")
    assert corrector.kind == "denoiser" and corrector.lm is None
    assert "encoder.pth" not in asked and "edit_tagger.pth" not in asked


def test_hub_falls_back_to_the_old_model(monkeypatch, tmp_path, parts):
    from sanskrit_tagger.corrector.hub import load_corrector

    asked = fake_hub(monkeypatch, tmp_path, parts, with_denoiser=False)
    corrector = load_corrector(device="cpu")
    assert corrector.kind == "tagger" and corrector.lm is not None
    assert asked[0] == "denoiser.pth" and "encoder.pth" in asked


def test_hub_can_be_asked_for_a_given_model(monkeypatch, tmp_path, parts):
    from sanskrit_tagger.corrector.hub import load_corrector

    fake_hub(monkeypatch, tmp_path, parts, with_denoiser=True)
    assert load_corrector(model="tagger", device="cpu").kind == "tagger"
    fake_hub(monkeypatch, tmp_path, parts, with_denoiser=False)
    with pytest.raises(EntryNotFoundError):
        load_corrector(model="denoiser", device="cpu")
    with pytest.raises(ValueError):
        load_corrector(model="beam", device="cpu")


def test_default_threshold_depends_on_the_model(parts):
    from sanskrit_tagger.corrector.corrector import DENOISER_THRESHOLD

    model, vocab = parts
    assert Corrector(model, vocab, device="cpu").threshold == BASE_THRESHOLD
    model.config["decode"] = "denoise"
    corrector = Corrector(model, vocab, device="cpu")
    assert corrector.threshold == DENOISER_THRESHOLD == 0.5
    assert Corrector(model, vocab, threshold=0.6,
                     device="cpu").threshold == 0.6


def test_denoiser_rounds_keep_edits_in_source_coordinates(denoiser):
    model, vocab = denoiser
    one = Corrector(model, vocab, device="cpu", rounds=1, threshold=0.3)
    two = Corrector(model, vocab, device="cpu", rounds=2, threshold=0.3)
    for corrector in (one, two):
        for source, result in zip(TEXTS, corrector(TEXTS)):
            assert result.text == apply_edits(source, result.edits)
            for edit in result.edits:
                assert source[edit.start:edit.end] == edit.was
