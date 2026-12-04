"""Символьный словарь корректора.

Код перенесён из sanskrit_nlp_models (пакет corrector), где модель
обучается и проверяется; здесь только то, что нужно для применения.
"""
import collections
import json
import os

PAD, UNK, BOS, MASK = "<pad>", "<unk>", "<bos>", "<mask>"

SPECIALS = (PAD, UNK, BOS, MASK)


PAD_ID, UNK_ID, BOS_ID, MASK_ID = 0, 1, 2, 3

#: Для проверки «служебный ли это номер» нужны сами строки, а не длина
#: SPECIALS: словари, собранные до появления <mask>, хранят на третьем
#: номере настоящий символ, и по длине мы бы его стёрли.
SPECIAL_SET = frozenset(SPECIALS)


class Vocab:
    """Отображение символ <-> номер. Нулевой номер всегда у заполнителя."""

    def __init__(self, chars):
        self.itos = list(SPECIALS) + [c for c in chars if c not in SPECIALS]
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def __contains__(self, ch):
        return ch in self.stoi

    def encode(self, text):
        """Текст -> номера, с ведущим служебным символом начала строки.

        Служебный символ нужен не для порядка: вставки в самое начало строки
        цепляются к нему, иначе их некуда записать.
        """
        return [BOS_ID] + [self.stoi.get(ch, UNK_ID) for ch in text]

    def char(self, i):
        return self.itos[i] if 0 <= i < len(self.itos) else UNK

    def emit(self, i):
        """Символ для вывода. Служебные номера дают пустую строку: ни
        заполнитель, ни «начало строки», ни «неизвестный», ни «маска» в
        текст не попадают.
        """
        ch = self.char(i)
        return "" if ch in SPECIAL_SET else ch

    @classmethod
    def build(cls, texts, min_count=1):
        counts = collections.Counter()
        for t in texts:
            counts.update(t)
        chars = [c for c, n in counts.most_common() if n >= min_count]
        return cls(chars)

    def save(self, path):
        with open(os.path.expanduser(path), "w", encoding="utf-8") as fh:
            json.dump({"itos": self.itos}, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(os.path.expanduser(path), encoding="utf-8") as fh:
            v = cls([])
            v.itos = json.load(fh)["itos"]
            v.stoi = {c: i for i, c in enumerate(v.itos)}
            return v
