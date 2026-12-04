"""Применение корректора: текст -> исправленный текст и список правок."""
import math
from dataclasses import dataclass, field

import numpy as np

from sanskrit_tagger.corrector import fusion, scores
from sanskrit_tagger.corrector.edits import DELETE, REPLACE

#: Порог, с которым головки модели предлагают правку. Ниже него правок нет
#: вовсе, поэтому порог пользователя имеет смысл только выше.
BASE_THRESHOLD = 0.3


@dataclass
class Edit:
    """Одна правка в координатах исходного текста.

    Символы source[start:end] заменяются на now. У вставки start == end,
    у удаления now пустая. confidence — от 0 до 1.
    """
    start: int
    end: int
    was: str
    now: str
    confidence: float = None


@dataclass
class Result:
    text: str
    edits: list = field(default_factory=list)
    script: str = "devanagari"


def apply_edits(source, edits):
    """Исходный текст с применёнными правками."""
    out, pos = [], 0
    for edit in sorted(edits, key=lambda e: (e.start, e.end)):
        out.append(source[pos:edit.start])
        out.append(edit.now)
        pos = edit.end
    out.append(source[pos:])
    return "".join(out)


def sure(gain):
    """Запас замены над увиденным символом -> уверенность от 0 до 1."""
    return 1.0 / (1.0 + math.exp(-gain))


def edits_for(sc, s, picked=None, judged=frozenset()):
    """Правки одного текста по оценкам моделей.

    picked — замены, выбранные гибридом: строка -> (номер символа, запас);
    judged — строки, где у гибрида были кандидаты: там решает он, и замена,
    которую хотели одни головки, не делается. Удаления и вставки всегда
    от головок.
    """
    picked = picked or {}
    start, _ = sc.span(s)
    source = sc.inputs[s]
    ops, reps, ins = fusion.tagger_tags(sc, s, BASE_THRESHOLD)
    out = []
    if ins[0]:
        out.append(Edit(0, 0, "", ins[0], float(sc.ins_p[start, 0])))
    for i in range(1, len(ops)):
        row, at = start + i, i - 1
        if ops[i] == DELETE:
            out.append(Edit(at, i, source[at], "", float(sc.op[row, 1])))
        elif row in judged:
            if row in picked:
                char, gain = picked[row]
                out.append(Edit(at, i, source[at], sc.chars[char],
                                sure(gain)))
        elif ops[i] == REPLACE and reps[i] != source[at]:
            out.append(Edit(at, i, source[at], reps[i],
                            float(sc.op[row, 2])))
        if ins[i]:
            out.append(Edit(i, i, "", ins[i], float(sc.ins_p[row, 0])))
    return out


class Corrector:
    """Корректор: головки правок, по желанию вместе с языковой моделью.

    model — модель правок, vocab — её словарь. Если даны lm (предобученный
    энкодер) и channel (матрица путаницы распознавателя), замену символа
    выбирают обе системы: оценка = weight * головки + языковая модель, и
    замена делается при запасе не меньше gain. Так правок меньше, а верных
    среди них больше.

    threshold — минимальная уверенность правки. 0.3 — всё, что предлагает
    модель; выше — осторожнее.
    """

    def __init__(self, model, vocab, lm=None, channel=None,
                 threshold=BASE_THRESHOLD, weight=2.0, gain=0.5,
                 device=None, batch_size=32):
        from sanskrit_tagger.device_util import get_device

        self.device = get_device(device)
        self.model = model.to(self.device).eval()
        self.lm = lm.to(self.device).eval() if lm is not None else None
        self.vocab = vocab
        self.channel = channel or {}
        self.threshold = threshold
        self.weight = weight
        self.gain = gain
        self.batch_size = batch_size

    def find(self, texts):
        """Все правки, которые предлагает модель, по списку на текст."""
        texts = list(texts)
        offs = scores.offsets(texts)
        found = scores.tagger_scores(self.model, self.vocab, texts,
                                     self.device, self.batch_size)
        if self.lm is not None:
            found["lm"] = scores.lm_scores(
                self.lm, self.vocab, texts, self.device,
                2 * self.batch_size, progress=False)
        else:
            found["lm"] = np.zeros((int(offs[-1]), len(self.vocab)),
                                   np.float16)
        sc = fusion.Scores(dict(found, inputs=texts, refs=texts,
                                chars=self.vocab.itos, offsets=offs))
        picked, judged = {}, frozenset()
        if self.lm is not None:
            cands = fusion.Candidates(sc, self.channel)
            rows, chars, gain = cands.best(self.weight, "full")
            judged = set(rows.tolist())
            picked = {int(r): (int(c), float(g))
                      for r, c, g in zip(rows, chars, gain)
                      if g >= self.gain}
        return [edits_for(sc, s, picked, judged) for s in range(len(sc))]

    def __call__(self, text, threshold=None):
        """Один текст -> Result; список текстов -> список Result."""
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        limit = self.threshold if threshold is None else threshold
        results = []
        for source, edits in zip(texts, self.find(texts)):
            kept = [e for e in edits if e.confidence >= limit]
            results.append(Result(apply_edits(source, kept), kept))
        return results[0] if single else results
