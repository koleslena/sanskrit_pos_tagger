"""Гибрид: головки решают, где править, языковая модель — чем заменить.

Код перенесён из sanskrit_nlp_models (пакет corrector), где модель
обучается и проверяется; здесь только то, что нужно для применения.
"""
import math
import os

import numpy as np

from sanskrit_tagger.corrector import decode
from sanskrit_tagger.corrector.vocab import SPECIAL_SET

#: Вероятности меньше этой считаются равными ей: логарифм нуля не нужен.
EPS = 1e-6

#: log p(видим | c) для кандидата головок, которого нет в матрице путаницы.
OFF_CHANNEL = math.log(1e-4)


class Scores:
    """Оценки обеих систем по позициям текста."""

    def __init__(self, arrays):
        self.inputs = [str(t) for t in arrays["inputs"]]
        self.refs = [str(t) for t in arrays["refs"]]
        self.offsets = np.asarray(arrays["offsets"], dtype=np.int64)
        self.chars = [str(c) for c in arrays["chars"]]
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        for name in ("op", "rep_id", "rep_p", "ins_id", "ins_p", "lm"):
            setattr(self, name, np.asarray(arrays[name]))

    @classmethod
    def load(cls, path):
        with np.load(os.path.expanduser(path), allow_pickle=False) as data:
            return cls({name: data[name] for name in data.files})

    def __len__(self):
        return len(self.inputs)

    def span(self, s):
        return int(self.offsets[s]), int(self.offsets[s + 1])

    def emit(self, i):
        ch = self.chars[int(i)]
        return "" if ch in SPECIAL_SET else ch


def tagger_tags(sc, s, threshold=0.3, ins_threshold=None):
    """Метки одних головок — те же, что даёт обычное применение модели."""
    a, b = sc.span(s)
    return decode.pick_tags(
        [tuple(row) for row in sc.op[a:b].astype(float).tolist()],
        [sc.emit(i) for i in sc.rep_id[a:b, 0]],
        [sc.emit(i) for i in sc.ins_id[a:b, 0]],
        sc.ins_p[a:b, 0].astype(float).tolist(),
        threshold, ins_threshold)


class Candidates:
    """Кандидаты замены по всем позициям, плоскими массивами.

    row — строка позиции, char — номер символа-кандидата; tag_full и
    tag_where — оценка головок в двух режимах, lm — оценка канала. Для
    увиденного символа то же лежит в base_tag и base_lm по номеру строки.
    """

    def __init__(self, sc, channel, top=None, off_channel=OFF_CHANNEL):
        op = np.maximum(sc.op.astype(np.float64), EPS)
        log_keep, log_rep = np.log(op[:, 0]), np.log(op[:, 2])
        rep_p = np.maximum(sc.rep_p.astype(np.float64), EPS)
        top = rep_p.shape[1] if top is None else min(top, rep_p.shape[1])
        special = {i for i, c in enumerate(sc.chars) if c in SPECIAL_SET}
        by_seen = {}
        for seen, options in channel.items():
            if seen in sc.stoi:
                by_seen[sc.stoi[seen]] = {
                    sc.stoi[c]: v for c, v in options.items()
                    if c in sc.stoi}
        rows, chars, full, where, lms = [], [], [], [], []
        self.base_tag = log_keep
        self.base_lm = np.full(len(op), np.nan)
        for s in range(len(sc)):
            a, _ = sc.span(s)
            for i, ch in enumerate(sc.inputs[s], 1):
                r = a + i
                seen = sc.stoi.get(ch)
                if seen is None:
                    continue                # символа нет в словаре модели
                options = by_seen.get(seen, {})
                lm = sc.lm[r]
                self.base_lm[r] = float(lm[seen]) + options.get(seen, 0.0)
                cands = {}
                for k in range(top):
                    c = int(sc.rep_id[r, k])
                    if c != seen and c not in special:
                        cands[c] = math.log(rep_p[r, k])
                floor = math.log(rep_p[r, top - 1]) if top else 0.0
                for c in options:
                    if c != seen:
                        cands.setdefault(c, floor)
                for c, log_q in cands.items():
                    chan = options.get(c, off_channel)
                    if chan is None:
                        continue
                    rows.append(r)
                    chars.append(c)
                    full.append(log_rep[r] + log_q)
                    where.append(log_rep[r])
                    lms.append(float(lm[c]) + chan)
        self.row = np.asarray(rows, dtype=np.int64)
        self.char = np.asarray(chars, dtype=np.int64)
        self.tag = {"full": np.asarray(full), "where": np.asarray(where)}
        self.lm = np.asarray(lms)
        # Кандидаты одной позиции идут подряд: начала групп.
        change = np.flatnonzero(np.diff(self.row)) + 1
        self.starts = np.concatenate([[0], change]) if len(rows) else change
        self.group_row = self.row[self.starts] if len(rows) else self.row

    def best(self, weight, mode="full"):
        """Лучший кандидат каждой позиции: (строки, символы, запас)."""
        if not len(self.row):
            return self.row, self.char, np.zeros(0)
        score = (weight * self.tag[mode] + self.lm
                 - weight * self.base_tag[self.row]
                 - self.base_lm[self.row])
        top = np.maximum.reduceat(score, self.starts)
        sizes = np.diff(np.concatenate([self.starts, [len(score)]]))
        is_top = score == np.repeat(top, sizes)
        first = np.flatnonzero(is_top)
        _, keep = np.unique(self.row[first], return_index=True)
        return self.group_row, self.char[first[keep]], top
