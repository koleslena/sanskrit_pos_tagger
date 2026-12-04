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
import os
import re

from sanskrit_tagger.corrector.translit import dev_to_slp1

#: Слово — отрезок из букв и знаков деванагари; данды, цифры и любая
#: другая пунктуация его разрывают.
WORD_RE = re.compile(r"[ऀ-ॣॱ-ॿ]+")

#: Минимальная длина куска при разборе составного слова. Короче — и на
#: известные обрывки распадётся любая бессмыслица.
MIN_PART = 4


class Lexicon:
    """Множество словоформ в SLP1."""

    def __init__(self, forms=()):
        self.forms = set(forms)
        self.max_len = max((len(f) for f in self.forms), default=0)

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

    def known(self, form):
        """Признаёт ли лексикон форму в SLP1."""
        if form in self.forms:
            return True
        return len(form) > MIN_PART and self.splits(form)

    def knows(self, word):
        """Признаёт ли лексикон слово в деванагари."""
        return self.known(dev_to_slp1(word))


def suspicious(text, lexicon):
    """Слова текста в деванагари, которых лексикон не признаёт.

    Возвращает список (начало, конец, слово) в координатах текста.
    """
    return [(m.start(), m.end(), m.group())
            for m in WORD_RE.finditer(text) if not lexicon.knows(m.group())]
