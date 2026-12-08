"""Лексикон словоформ: есть ли такое слово в санскрите.

Это не исправление, а подсказка человеку. Слово, которого лексикон не
признаёт, в распознанном тексте оказывается ошибочным примерно в половине
случаев, и такие слова покрывают больше половины всех слов с ошибкой.
Вторая половина помеченного — законные слова, которых в лексиконе нет:
редкие термины и длинные составные слова.

    from sanskrit_tagger.tagger_factory import load_lexicon
    from sanskrit_tagger.corrector.lexicon import suspicious

    lexicon = load_lexicon()
    for start, end, word in suspicious(text, lexicon):
        print(word)
"""
import functools
import os
import re

from sanskrit_tagger.corrector.translit import dev_to_slp1

#: Слово — отрезок из букв и знаков деванагари; данды, цифры и любая
#: другая пунктуация его разрывают.
WORD_RE = re.compile(r"[ऀ-ॣॱ-ॿ]+")

#: Минимальная длина куска при разборе составного слова. Короче — и на
#: известные обрывки распадётся любая бессмыслица.
MIN_PART = 4

#: Слияние гласных на стыке частей составного слова (SLP1): знак на стыке
#: -> из каких концов он мог получиться, (конец левой части, начало
#: правой). महा + ईश्वर -> महेश्वर: e на стыке — это A + I.
VOWEL_MERGE = {
    "A": (("a", "a"), ("a", "A"), ("A", "a"), ("A", "A")),
    "e": (("a", "i"), ("a", "I"), ("A", "i"), ("A", "I")),
    "o": (("a", "u"), ("a", "U"), ("A", "u"), ("A", "U")),
    "E": (("a", "e"), ("a", "E"), ("A", "e"), ("A", "E")),
    "O": (("a", "o"), ("a", "O"), ("A", "o"), ("A", "O")),
    "I": (("i", "i"), ("i", "I"), ("I", "i"), ("I", "I")),
    "U": (("u", "u"), ("u", "U"), ("U", "u"), ("U", "U")),
}

#: i или u перед другим гласным становятся y и v: इति + अपि -> इत्यपि.
GLIDES = {"y": ("i", "I"), "v": ("u", "U")}
VOWELS = frozenset("aAiIuUfFxXeEoO")

#: Конец слова после внешнего сандхи -> каким он стоит в словаре:
#: रामो (रामः), पुनर् (पुनः), तद् (तत्) и т. п.
FINAL = (("o", "aH"), ("r", "H"), ("S", "H"), ("s", "H"), ("z", "H"),
         ("d", "t"), ("g", "k"), ("b", "p"), ("A", "AH"), ("a", "aH"))


class Lexicon:
    """Множество словоформ в SLP1.

    С sandhi=True (по умолчанию) слово признаётся и тогда, когда части
    составного слова слились по сандхи гласных, а конец слова изменён
    внешним сандхи. На валидации бенчмарка это снимает треть ложных
    пометок (вместе с лексиконом 0.4.3) ценой седьмой части найденных
    ошибок; sandhi=False — прежнее поведение.
    """

    def __init__(self, forms=(), sandhi=True):
        self.forms = set(forms)
        self.max_len = max((len(f) for f in self.forms), default=0)
        self.sandhi = sandhi

    def __len__(self):
        return len(self.forms)

    @classmethod
    def load(cls, path):
        with open(os.path.expanduser(path), encoding="utf-8") as fh:
            return cls(ln.strip() for ln in fh if ln.strip())

    def splits(self, form, min_part=MIN_PART):
        """Делится ли слово без остатка на известные куски.

        Составные слова санскрита не перечислимы, поэтому слово считается
        известным и тогда, когда целиком оно не встречалось, но собирается
        из известных форм.
        """
        n = len(form)
        reach = [False] * (n + 1)
        reach[0] = True
        for i in range(n):
            if not reach[i]:
                continue
            top = min(n, i + self.max_len)
            for j in range(i + min_part, top + 1):
                if not reach[j] and form[i:j] in self.forms:
                    reach[j] = True
        return reach[n]

    def has(self, piece, last=True):
        """Есть ли кусок в лексиконе с поправкой на сандхи.

        Анусвара на конце куска читается и как m (तं и तम्); у последнего
        куска слова, кроме того, конец может быть изменён внешним
        сандхи.
        """
        if piece in self.forms:
            return True
        if piece.endswith("M") and piece[:-1] + "m" in self.forms:
            return True
        if last:
            for end, was in FINAL:
                if (piece.endswith(end)
                        and piece[:-len(end)] + was in self.forms):
                    return True
        return False

    def joins(self, form, min_part=MIN_PART):
        """Делится ли слово на известные куски с сандхи на стыках."""
        n = len(form)

        @functools.lru_cache(maxsize=None)
        def rest(i, head):
            # Остаток слова с позиции i; head — гласный, которым начинается
            # следующий кусок, если стык слил его с концом предыдущего.
            if i == n:
                return head == ""
            for j in range(i + 1, min(n, i + self.max_len) + 1):
                piece = head + form[i:j]
                if (len(piece) >= min_part and self.has(piece, j == n)
                        and (j == n or rest(j, ""))):
                    return True
                if j >= n:
                    continue
                joint = form[j - 1]
                for left, right in VOWEL_MERGE.get(joint, ()):
                    part = head + form[i:j - 1] + left
                    if (len(part) >= min_part and self.has(part, False)
                            and rest(j, right)):
                        return True
                if joint in GLIDES and form[j] in VOWELS:
                    for left in GLIDES[joint]:
                        part = head + form[i:j - 1] + left
                        if (len(part) >= min_part
                                and self.has(part, False) and rest(j, "")):
                            return True
            return False

        return rest(0, "")

    def known(self, form):
        """Признаёт ли лексикон форму в SLP1."""
        if not self.sandhi:
            if form in self.forms:
                return True
            return len(form) > MIN_PART and self.splits(form)
        if self.has(form):
            return True
        return len(form) > MIN_PART and self.joins(form)

    def knows(self, word):
        """Признаёт ли лексикон слово в деванагари."""
        return self.known(dev_to_slp1(word))


def suspicious(text, lexicon):
    """Слова текста в деванагари, которых лексикон не признаёт.

    Возвращает список (начало, конец, слово) в координатах текста.
    """
    return [(m.start(), m.end(), m.group())
            for m in WORD_RE.finditer(text) if not lexicon.knows(m.group())]
