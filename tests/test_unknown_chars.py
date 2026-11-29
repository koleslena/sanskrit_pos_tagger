"""Совместимость со словарями старых и новых моделей.

Старые чекпоинты не содержат <UNK>: неизвестный символ должен, как и раньше,
получать 0. Новые содержат — и тогда он не должен путаться с паддингом,
иначе слово из неизвестных символов превращается в пустое.
"""
import pytest

torch = pytest.importorskip("torch")

from sanskrit_tagger.pos_tagger import POSTagger, UNK_TOKEN

OLD_VOCAB = {'<PAD>': 0, 'a': 1, 'r': 2, 'm': 3}
NEW_VOCAB = {'<PAD>': 0, UNK_TOKEN: 1, 'a': 2, 'r': 3, 'm': 4}


def _tagger(vocab):
    return POSTagger(model=None, char2id=vocab, id2label=['<NOTAG>'])


def test_old_vocabulary_keeps_previous_behaviour():
    tagger = _tagger(OLD_VOCAB)
    assert tagger.unk_id == 0
    out = tagger.encode([['ram', 'xyz']])
    assert out[0, 0].tolist()[:3] == [2, 1, 3]          # r, a, m
    assert out[0, 1].tolist()[:3] == [0, 0, 0]      # как и раньше: неизвестное = паддинг


def test_new_vocabulary_marks_unknown_characters():
    tagger = _tagger(NEW_VOCAB)
    assert tagger.unk_id == NEW_VOCAB[UNK_TOKEN]
    out = tagger.encode([['ram', 'xyz']])
    assert out[0, 0].tolist()[:3] == [3, 2, 4]          # r, a, m
    assert out[0, 1].tolist()[:3] == [1, 1, 1]      # не ноль: слово не исчезает


def test_padding_still_zero():
    tagger = _tagger(NEW_VOCAB)
    out = tagger.encode([['ram', 'a']])
    assert out[0, 1].tolist() == [2, 0, 0]          # хвост короткого слова — паддинг
    assert out.shape == (1, 2, 3)


def test_shape_matches_longest_sentence_and_token():
    tagger = _tagger(NEW_VOCAB)
    out = tagger.encode([['ram'], ['a', 'mara']])
    assert out.shape == (2, 2, 4)
