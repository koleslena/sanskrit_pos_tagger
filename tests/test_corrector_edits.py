"""Корректор: правки из оценок модели и их применение. Без torch."""
import math

import numpy as np

from sanskrit_tagger.corrector import fusion
from sanskrit_tagger.corrector.corrector import (
    Corrector, Edit, Result, apply_edits, denoise_edits, edits_for,
    is_denoiser, run_rounds, sure)
from sanskrit_tagger.corrector.vocab import Vocab

VOCAB = Vocab(list("कखगबवम "))
PAD = 0


def scores_for(texts, top=2):
    """Оценки, при которых модель ничего не правит; тесты меняют нужное."""
    offsets = [0]
    for text in texts:
        offsets.append(offsets[-1] + len(text) + 1)
    n = offsets[-1]
    return fusion.Scores({
        "inputs": texts, "refs": texts, "offsets": np.asarray(offsets),
        "chars": VOCAB.itos,
        "op": np.tile(np.float32([1, 0, 0]), (n, 1)),
        "rep_id": np.full((n, top), PAD, np.int16),
        "rep_p": np.full((n, top), 1e-3, np.float32),
        "ins_id": np.full((n, top), PAD, np.int16),
        "ins_p": np.ones((n, top), np.float32),
        "lm": np.zeros((n, len(VOCAB)), np.float16)})


def test_quiet_model_gives_no_edits():
    sc = scores_for(["कवक", ""])
    assert edits_for(sc, 0) == [] and edits_for(sc, 1) == []


def test_each_kind_of_edit_keeps_place_and_confidence():
    sc = scores_for(["कवक"])
    sc.op[2] = [0.2, 0.0, 0.8]                      # «व» заменить
    sc.rep_id[2, 0], sc.rep_p[2, 0] = VOCAB.stoi["ब"], 0.9
    sc.op[3] = [0.3, 0.7, 0.0]                      # последнюю «क» убрать
    sc.ins_id[1, 0], sc.ins_p[1, 0] = VOCAB.stoi[" "], 0.6   # пробел после 1-й
    sc.ins_id[0, 0], sc.ins_p[0, 0] = VOCAB.stoi["म"], 0.5   # «म» в начало
    edits = edits_for(sc, 0)
    assert [(e.start, e.end, e.was, e.now) for e in edits] == [
        (0, 0, "", "म"), (1, 1, "", " "), (1, 2, "व", "ब"), (2, 3, "क", "")]
    assert [round(e.confidence, 2) for e in edits] == [0.5, 0.6, 0.8, 0.7]
    assert apply_edits("कवक", edits) == "मक ब"


def test_hybrid_decides_replacements_where_it_has_candidates():
    sc = scores_for(["कवकव"])
    for row in (2, 4):                              # головки хотят «म»
        sc.op[row] = [0.2, 0.0, 0.8]
        sc.rep_id[row, 0], sc.rep_p[row, 0] = VOCAB.stoi["म"], 0.9
    picked = {2: (VOCAB.stoi["ब"], 2.0)}            # гибрид выбрал «ब»
    edits = edits_for(sc, 0, picked, judged={2})
    assert [(e.start, e.was, e.now) for e in edits] == [
        (1, "व", "ब"), (3, "व", "म")]               # вне judged — головки
    assert math.isclose(edits[0].confidence, sure(2.0))
    # Гибрид рассмотрел позицию и ничего не выбрал: замены нет вовсе.
    assert [e.start for e in edits_for(sc, 0, {}, judged={2, 4})] == []


def test_deletion_is_never_overruled():
    sc = scores_for(["कव"])
    sc.op[2] = [0.1, 0.8, 0.1]
    edits = edits_for(sc, 0, {2: (VOCAB.stoi["ब"], 5.0)}, judged={2})
    assert [(e.was, e.now) for e in edits] == [("व", "")]


def test_edits_apply_in_order_whatever_the_list_order():
    edits = [Edit(2, 3, "क", ""), Edit(1, 1, "", " "), Edit(1, 2, "व", "ब")]
    assert apply_edits("कवक", edits) == "क ब"
    assert apply_edits("कवक", []) == "कवक"


def test_confidence_from_gain_is_a_probability():
    assert sure(0.0) == 0.5
    assert 0.62 < sure(0.5) < 0.63
    assert sure(10) > 0.999


class Fixed(Corrector):
    """Корректор с готовыми правками: проверяется только порог и сборка."""

    def __init__(self, edits, threshold=0.3):
        self.fixed, self.threshold = edits, threshold

    def find(self, texts):
        return [list(self.fixed) for _ in texts]


def test_threshold_filters_edits_and_text_follows():
    corrector = Fixed([Edit(1, 2, "व", "ब", 0.9), Edit(3, 3, "", " ", 0.4)])
    result = corrector("कवक")
    assert isinstance(result, Result)
    assert result.text == "कबक " and len(result.edits) == 2
    careful = corrector("कवक", threshold=0.6)
    assert careful.text == "कबक" and [e.now for e in careful.edits] == ["ब"]
    assert corrector("कवक", threshold=0.95).text == "कवक"


def test_list_in_list_out():
    corrector = Fixed([Edit(0, 1, "क", "ख", 0.9)])
    results = corrector(["कव", "कम"])
    assert [r.text for r in results] == ["खव", "खम"]
    assert results[0].script == "devanagari"


# --- денойзер ---------------------------------------------------------------

def denoised(source, plan, ins=None, known=None, threshold=0.3):
    """Ответы, при которых денойзер оставляет всё, кроме мест из plan:
    позиция -> (знак, вероятность); пустой знак значит «убрать»."""
    n = len(source) + 1
    keep, alt_chars, alt = [0.9] * n, [""] * n, [0.05] * n
    for i, (char, p) in plan.items():
        keep[i], alt_chars[i], alt[i] = 1.0 - p, char, p
    ins_chars, ins_p = [""] * n, [0.9] * n
    for i, (char, p) in (ins or {}).items():
        ins_chars[i], ins_p[i] = char, p
    return denoise_edits(source, keep, alt_chars, alt, ins_chars, ins_p,
                         known, threshold)


def test_denoiser_replaces_where_another_sign_is_more_likely():
    edits = denoised("कबग", {2: ("व", 0.8)})
    assert edits == [Edit(1, 2, "ब", "व", 0.8)]
    assert apply_edits("कबग", edits) == "कवग"


def test_denoiser_deletes_when_the_answer_is_nothing():
    edits = denoised("कबग", {3: ("", 0.7)})
    assert edits == [Edit(2, 3, "ग", "", 0.7)]


def test_denoiser_keeps_unsure_and_unknown_signs():
    assert denoised("कबग", {2: ("व", 0.45)}) == []        # 0.55 за ब
    assert denoised("कबग", {2: ("व", 0.25)}) == []        # ниже порога
    assert denoised("कzग", {2: ("व", 0.9)},
                    known=[True, True, False, True]) == []


def test_denoiser_insertions_come_from_their_own_head():
    edits = denoised("कग", {}, ins={0: ("अ", 0.6), 1: ("्", 0.2)})
    assert edits == [Edit(0, 0, "", "अ", 0.6)]


def test_denoiser_edits_come_in_text_order():
    edits = denoised("कबगब", {2: ("व", 0.8), 4: ("व", 0.9)},
                     ins={2: (" ", 0.7)})
    assert [(e.start, e.end, e.now) for e in edits] == [
        (1, 2, "व"), (2, 2, " "), (3, 4, "व")]
    assert apply_edits("कबगब", edits) == "कव गव"


def test_model_kind_is_read_from_its_config():
    class Model:
        def __init__(self, config):
            self.config = config

    assert is_denoiser(Model({"decode": "denoise"}))
    assert not is_denoiser(Model({"d_model": 512}))
    assert not is_denoiser(object())


# --- несколько проходов ----------------------------------------------------

def proposer(plan):
    """Подменная модель: текст -> заранее заданные правки. Запоминает,
    какие тексты ей показали."""
    seen = []

    def propose(texts):
        seen.append(list(texts))
        return [list(plan.get(t, [])) for t in texts]

    return propose, seen


def test_two_rounds_build_one_insertion_in_source_coordinates():
    propose, seen = proposer({
        "कग": [Edit(1, 1, "", "्", 0.8)],
        "क्ग": [Edit(2, 2, "", "र", 0.6)],
    })
    [edits] = run_rounds(["कग"], propose, 0.5)
    assert edits == [Edit(1, 1, "", "्र", 0.6)]
    assert apply_edits("कग", edits) == "क्रग"
    assert seen == [["कग"], ["क्ग"]]


def test_edits_of_both_rounds_keep_their_places():
    propose, _ = proposer({
        "कबगम": [Edit(1, 2, "ब", "व", 0.9)],
        "कवगम": [Edit(3, 4, "म", "", 0.7)],
    })
    [edits] = run_rounds(["कबगम"], propose, 0.5)
    assert edits == [Edit(1, 2, "ब", "व", 0.9), Edit(3, 4, "म", "", 0.7)]


def test_second_round_can_undo_the_first():
    propose, _ = proposer({
        "कबग": [Edit(1, 2, "ब", "व", 0.9)],
        "कवग": [Edit(1, 2, "व", "ब", 0.8)],
    })
    assert run_rounds(["कबग"], propose, 0.5) == [[]]


def test_weak_edits_are_dropped_and_finished_texts_rest():
    propose, seen = proposer({
        "कबग": [Edit(1, 2, "ब", "व", 0.4)],
        "गम": [Edit(0, 0, "", "अ", 0.9)],
    })
    first, second = run_rounds(["कबग", "गम"], propose, 0.5, rounds=3)
    assert first == []
    assert second == [Edit(0, 0, "", "अ", 0.9)]
    assert seen == [["कबग", "गम"], ["अगम"]]


def test_neighbouring_edits_merge_into_one_span():
    propose, _ = proposer({
        "कबग": [Edit(1, 2, "ब", "व", 0.9), Edit(2, 2, "", "्", 0.6),
                Edit(2, 3, "ग", "", 0.7)],
    })
    [edits] = run_rounds(["कबग"], propose, 0.5, rounds=1)
    assert edits == [Edit(1, 3, "बग", "व्", 0.6)]
    assert apply_edits("कबग", edits) == "कव्"


def test_one_round_gives_the_same_edits_as_before():
    edits = [Edit(0, 0, "", "अ", 0.9), Edit(1, 2, "ब", "व", 0.8),
             Edit(3, 4, "म", "", 0.7)]
    propose, _ = proposer({"कबगम": edits})
    [got] = run_rounds(["कबगम"], propose, 0.5, rounds=1)
    assert got == edits
