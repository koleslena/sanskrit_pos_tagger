"""Применение корректора: текст -> исправленный текст и список правок."""
import math
from dataclasses import dataclass, field

import numpy as np

from sanskrit_tagger.corrector import fusion, scores
from sanskrit_tagger.corrector.edits import DELETE, REPLACE

#: Порог, с которым головки модели предлагают правку. Ниже него правок нет
#: вовсе, поэтому порог пользователя имеет смысл только выше.
BASE_THRESHOLD = 0.3

#: Порог денойзера по умолчанию. Выбран на проверочной части бенчмарка:
#: CER тот же, что при 0.3, а верных слов портится на полпункта меньше.
DENOISER_THRESHOLD = 0.5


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


def is_denoiser(model):
    """Обучена ли модель как денойзер: так записано в её конфигурации."""
    return getattr(model, "config", {}).get("decode") == "denoise"


def denoise_edits(source, keep_p, alt_chars, alt_p, ins_chars, ins_p,
                  known=None, threshold=BASE_THRESHOLD):
    """Правки одного текста по ответам денойзера.

    Денойзер в каждой позиции называет знак, который там должен стоять.
    keep_p — вероятность знака, что стоит во входе; alt_chars и alt_p —
    лучший другой ответ (пустая строка — «здесь ничего нет», убрать знак).
    Правка делается, если другой ответ вероятнее стоящего знака и не ниже
    threshold; её уверенность — вероятность этого ответа. Вставки — как у
    модели правок: ins_chars и ins_p. Все списки длиной len(source) + 1,
    нулевая позиция служебная (к ней цепляются вставки в начало). known
    ложно там, где знака входа нет в словаре модели: такие места не
    трогаются.
    """
    out = []

    def insert(i):
        if ins_chars[i] and ins_p[i] >= threshold:
            out.append(Edit(i, i, "", ins_chars[i], float(ins_p[i])))

    insert(0)
    for i in range(1, len(source) + 1):
        at = i - 1
        sure_ = alt_p[i] >= threshold and alt_p[i] > keep_p[i]
        if sure_ and (known is None or known[i]):
            now = alt_chars[i]
            if now != source[at]:
                out.append(Edit(at, i, source[at], now, float(alt_p[i])))
        insert(i)
    return out


def apply_round(chars, edits, dropped):
    """Один проход правок по размеченному тексту.

    chars — знаки текущего текста: (знак, откуда, уверенность). «Откуда» —
    номер знака исходного текста, если знак дошёл до сюда нетронутым, или
    None, если его поставила правка; уверенность — этой правки. dropped —
    исходные знаки, которые правки убрали или заменили: номер ->
    уверенность. Правки — в координатах текущего текста.
    """
    inserts, spans = {}, {}
    for edit in edits:
        if edit.start == edit.end:
            inserts.setdefault(edit.start, []).append(edit)
        else:
            spans[edit.start] = edit
    out, k = [], 0

    def put(text, conf):
        out.extend((ch, None, conf) for ch in text)

    while True:
        for edit in inserts.get(k, []):
            put(edit.now, edit.confidence)
        if k >= len(chars):
            break
        edit = spans.get(k)
        if edit is None:
            out.append(chars[k])
            k += 1
            continue
        confs = [edit.confidence]
        for ch, origin, conf in chars[k:edit.end]:
            if origin is not None:
                dropped[origin] = min(dropped.get(origin, 1.0),
                                      edit.confidence)
            elif conf is not None:
                confs.append(conf)
        put(edit.now, min(confs))
        k = edit.end
    return out


def edits_from(source, chars, dropped):
    """Итоговые правки в координатах исходного текста.

    Знаки, дошедшие нетронутыми, — опоры; всё между соседними опорами —
    одна правка: что было в исходном тексте и что стало. Её уверенность —
    наименьшая из уверенностей правок, которые в ней участвовали.
    """
    out = []
    prev, pending = -1, []

    def close(upto):
        start, end = prev + 1, upto
        was, now = source[start:end], "".join(ch for ch, _ in pending)
        if was == now:
            return
        confs = [conf for _, conf in pending if conf is not None]
        confs += [dropped[j] for j in range(start, end) if j in dropped]
        out.append(Edit(start, end, was, now,
                        float(min(confs)) if confs else None))

    for ch, origin, conf in chars:
        if origin is None:
            pending.append((ch, conf))
            continue
        if pending or origin != prev + 1:
            close(origin)
        prev, pending = origin, []
    if pending or prev + 1 != len(source):
        close(len(source))
    return out


def run_rounds(sources, propose, threshold, rounds=2):
    """Несколько проходов модели; правки — в координатах исходных текстов.

    propose(список текстов) -> список правок на текст. После прохода
    текст с принятыми правками (не ниже threshold) подаётся снова: так
    набираются вставки из нескольких знаков и правки, которые стали видны
    после первых. Тексты без правок в следующий проход не идут.
    """
    states = [[(ch, j, None) for j, ch in enumerate(src)] for src in sources]
    dropped = [{} for _ in sources]
    active = list(range(len(sources)))
    for _ in range(rounds):
        if not active:
            break
        texts = ["".join(ch for ch, _, _ in states[i]) for i in active]
        still = []
        for i, edits in zip(active, propose(texts)):
            kept = [e for e in edits if e.confidence >= threshold]
            if kept:
                states[i] = apply_round(states[i], kept, dropped[i])
                still.append(i)
        active = still
    return [edits_from(src, state, gone)
            for src, state, gone in zip(sources, states, dropped)]


class Corrector:
    """Корректор: головки правок, по желанию вместе с языковой моделью.

    Понимает модели двух устройств. Модель правок (три головки: что
    сделать со знаком, на что заменить, что вставить) — та, что вышла в
    0.4.0. Денойзер (с 0.4.2) в каждой позиции называет знак, который
    там должен стоять; он точнее, и гибрид ему не нужен: lm и channel для
    денойзера не используются. Какая перед ним модель, корректор узнаёт
    из её конфигурации сам; kind — "denoiser" или "tagger".

    model — модель правок, vocab — её словарь. Если даны lm (предобученный
    энкодер) и channel (матрица путаницы распознавателя), замену символа
    выбирают обе системы: оценка = weight * головки + языковая модель, и
    замена делается при запасе не меньше gain. Так правок меньше, а верных
    среди них больше.

    threshold — минимальная уверенность правки; по умолчанию 0.5 у
    денойзера и 0.3 у модели правок (0.3 — всё, что она предлагает).
    Выше — осторожнее.

    rounds — сколько раз денойзер проходит по тексту: второй проход
    добирает вставки из нескольких знаков и то, что стало видно после
    первого. Правки при этом всё равно в координатах исходного текста.
    Модель правок проходит один раз, как в 0.4.0.
    """

    def __init__(self, model, vocab, lm=None, channel=None,
                 threshold=None, weight=2.0, gain=0.5,
                 device=None, batch_size=32, rounds=2):
        from sanskrit_tagger.device_util import get_device

        self.device = get_device(device)
        self.model = model.to(self.device).eval()
        self.kind = "denoiser" if is_denoiser(model) else "tagger"
        if self.kind == "denoiser":
            lm = None
        self.lm = lm.to(self.device).eval() if lm is not None else None
        self.vocab = vocab
        self.channel = channel or {}
        if threshold is None:
            threshold = (DENOISER_THRESHOLD if self.kind == "denoiser"
                         else BASE_THRESHOLD)
        self.threshold = threshold
        self.rounds = rounds
        self.weight = weight
        self.gain = gain
        self.batch_size = batch_size

    def find(self, texts):
        """Все правки, которые предлагает модель, по списку на текст."""
        texts = list(texts)
        if self.kind == "denoiser":
            return self.find_denoised(texts)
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

    def find_denoised(self, texts):
        """Правки денойзера, по списку на текст."""
        found = scores.denoise_scores(self.model, self.vocab, texts,
                                      self.device, self.batch_size)
        offs = scores.offsets(texts)
        emit = self.vocab.emit
        out = []
        for s, source in enumerate(texts):
            a, b = int(offs[s]), int(offs[s + 1])
            out.append(denoise_edits(
                source, found["keep_p"][a:b].tolist(),
                [emit(int(c)) for c in found["alt_id"][a:b]],
                found["alt_p"][a:b].tolist(),
                [emit(int(c)) for c in found["ins_id"][a:b]],
                found["ins_p"][a:b].tolist(),
                found["known"][a:b].tolist()))
        return out

    def __call__(self, text, threshold=None):
        """Один текст -> Result; список текстов -> список Result."""
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        limit = self.threshold if threshold is None else threshold
        results = []
        # getattr: наследники из 0.4.0, которые не зовут __init__, kind и
        # rounds не знают — для них всё как раньше.
        if getattr(self, "kind", "tagger") == "denoiser":
            found = run_rounds(texts, self.find_denoised, limit,
                               getattr(self, "rounds", 2))
            for source, edits in zip(texts, found):
                results.append(Result(apply_edits(source, edits), edits))
            return results[0] if single else results
        for source, edits in zip(texts, self.find(texts)):
            kept = [e for e in edits if e.confidence >= limit]
            results.append(Result(apply_edits(source, kept), kept))
        return results[0] if single else results
