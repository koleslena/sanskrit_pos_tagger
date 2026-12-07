"""Оценки головок и языковой модели по каждой позиции текста.

Код перенесён из sanskrit_nlp_models (пакет corrector), где модель
обучается и проверяется; здесь только то, что нужно для применения.
"""
import numpy as np

from sanskrit_tagger.corrector import decode
from sanskrit_tagger.corrector.channel import STRIDE, masked_positions
from sanskrit_tagger.corrector.vocab import (BOS_ID, MASK_ID, PAD_ID,
                                             UNK_ID)

#: Номера, которые нельзя ставить в текст: заполнитель, начало строки,
#: неизвестный символ. Для вставки заполнитель значит «ничего не
#: вставлять» и потому разрешён.
BANNED_REPLACE = (PAD_ID, UNK_ID, BOS_ID)
BANNED_INSERT = (UNK_ID, BOS_ID)
#: У денойзера заполнитель в голове знака — ответ «здесь ничего нет»
#: (убрать знак), а маска — служебный знак предобучения.
BANNED_DENOISE = (UNK_ID, BOS_ID, MASK_ID)

#: Сколько лучших символов замены и вставки хранить на позицию.
TOP = 8


def offsets(texts):
    """Номер первой строки каждого текста в общем массиве, плюс конец."""
    out = [0]
    for text in texts:
        out.append(out[-1] + len(text) + 1)
    return np.asarray(out, dtype=np.int64)


def plan(texts, max_len, margin=32):
    """Окна по всем текстам: (текст, начало, конец, начало и конец середины).
    """
    jobs = []
    for ti, text in enumerate(texts):
        if not text:
            continue
        for start, end, cs, ce in decode.windows(len(text), max_len, margin):
            jobs.append((ti, start, end, cs, ce))
    return jobs


def place(target, offs, job, rows):
    """Кладёт строки одного окна на их места в общем массиве.

    rows длиной «окно + 1». Берётся только середина окна; нулевая строка
    текста — только из его первого окна.
    """
    ti, start, _, cs, ce = job
    base = int(offs[ti])
    if start == 0 and cs == 0:
        target[base] = rows[0]
    target[base + cs + 1:base + ce + 1] = rows[cs - start + 1:ce - start + 1]


def batches(jobs, size):
    for a in range(0, len(jobs), size):
        yield jobs[a:a + size]


def tagger_scores(model, vocab, texts, device="cpu", batch_size=64, top=TOP,
                  margin=32):
    """Оценки головок правок: словарь массивов по строке на позицию."""
    import torch

    model = model.to(device).eval()
    offs = offsets(texts)
    n = int(offs[-1])
    top = min(top, len(vocab))
    # Вероятности головок хранятся без огрубления: по ним принимаются те же
    # решения, что и при обычном применении модели, и они должны совпасть.
    out = {"op": np.zeros((n, 3), np.float32),
           "rep_id": np.zeros((n, top), np.int16),
           "rep_p": np.zeros((n, top), np.float32),
           "ins_id": np.zeros((n, top), np.int16),
           "ins_p": np.zeros((n, top), np.float32)}
    jobs = sorted(plan(texts, model.max_len, margin),
                  key=lambda j: j[2] - j[1])
    with torch.no_grad():
        for group in batches(jobs, batch_size):
            seqs = [vocab.encode(texts[ti][start:end])
                    for ti, start, end, _, _ in group]
            width = max(len(s) for s in seqs)
            x = torch.tensor([s + [PAD_ID] * (width - len(s)) for s in seqs],
                             dtype=torch.long, device=device)
            op_logits, rep_logits, ins_logits = model(x)
            for j in BANNED_REPLACE:
                rep_logits[..., j] = float("-inf")
            for j in BANNED_INSERT:
                ins_logits[..., j] = float("-inf")
            found = {"op": op_logits.float().softmax(-1)}
            found["rep_p"], found["rep_id"] = (
                rep_logits.float().softmax(-1).topk(top, -1))
            found["ins_p"], found["ins_id"] = (
                ins_logits.float().softmax(-1).topk(top, -1))
            found = {k: v.cpu().numpy() for k, v in found.items()}
            for k, job in enumerate(group):
                m = len(seqs[k])
                for name, values in found.items():
                    place(out[name], offs, job, values[k, :m])
    return out


def lm_scores(model, vocab, texts, device="cpu", batch_size=128,
              stride=STRIDE, progress=True, margin=32):
    """log p языковой модели для каждой позиции, спрошенной под маской.

    Текст копируется stride раз, в каждой копии
    закрыта каждая stride-я позиция, так что каждая закрыта ровно один раз.
    """
    import torch

    model = model.to(device).eval()
    offs = offsets(texts)
    out = np.zeros((int(offs[-1]), len(vocab)), np.float16)
    jobs = [(job, group) for job in plan(texts, model.max_len, margin)
            for group in masked_positions(job[2] - job[1], stride)]
    jobs.sort(key=lambda item: item[0][2] - item[0][1])
    done = 0
    with torch.no_grad():
        for chunk in batches(jobs, batch_size):
            rows = []
            for (ti, start, end, _, _), group in chunk:
                ids = vocab.encode(texts[ti][start:end])
                for i in group:
                    ids[i + 1] = MASK_ID            # сдвиг на <bos>
                rows.append(ids)
            width = max(len(r) for r in rows)
            x = torch.tensor([r + [PAD_ID] * (width - len(r)) for r in rows],
                             dtype=torch.long, device=device)
            logp = model(x)[1].float().log_softmax(-1).cpu().numpy()
            for row, ((ti, start, _, cs, ce), group) in enumerate(chunk):
                inside = np.asarray([i for i in group
                                     if cs <= start + i < ce], dtype=np.int64)
                if len(inside):
                    out[int(offs[ti]) + start + inside + 1] = (
                        logp[row, inside + 1])
            done += len(chunk)
            if progress and (done // batch_size) % 50 == 0:
                print(f"  {done}/{len(jobs)} копий", flush=True)
    return out


def denoise_scores(model, vocab, texts, device="cpu", batch_size=64,
                   margin=32):
    """Ответы денойзера: по строке на позицию, как у tagger_scores.

    keep_p — вероятность знака, который стоит во входе; alt_id и alt_p —
    лучший другой ответ (номер заполнителя значит «убрать знак»); ins_id
    и ins_p — лучший знак вставки; known — есть ли знак входа в словаре.
    """
    import torch

    model = model.to(device).eval()
    offs = offsets(texts)
    n = int(offs[-1])
    out = {"keep_p": np.zeros(n, np.float32),
           "alt_id": np.zeros(n, np.int16),
           "alt_p": np.zeros(n, np.float32),
           "ins_id": np.zeros(n, np.int16),
           "ins_p": np.zeros(n, np.float32),
           "known": np.zeros(n, bool)}
    jobs = sorted(plan(texts, model.max_len, margin),
                  key=lambda j: j[2] - j[1])
    with torch.no_grad():
        for group in batches(jobs, batch_size):
            seqs = [vocab.encode(texts[ti][start:end])
                    for ti, start, end, _, _ in group]
            width = max(len(s) for s in seqs)
            x = torch.tensor([s + [PAD_ID] * (width - len(s)) for s in seqs],
                             dtype=torch.long, device=device)
            _, rep_logits, ins_logits = model(x)
            for j in BANNED_DENOISE:
                rep_logits[..., j] = float("-inf")
            for j in BANNED_INSERT:
                ins_logits[..., j] = float("-inf")
            probs = rep_logits.float().softmax(-1)
            here = x.unsqueeze(-1)
            found = {"keep_p": probs.gather(-1, here).squeeze(-1)}
            found["alt_p"], found["alt_id"] = (
                probs.scatter(-1, here, 0.0).max(-1))
            found["ins_p"], found["ins_id"] = (
                ins_logits.float().softmax(-1).max(-1))
            found["known"] = x != UNK_ID
            found = {k: v.cpu().numpy() for k, v in found.items()}
            for k, job in enumerate(group):
                m = len(seqs[k])
                for name, values in found.items():
                    place(out[name], offs, job, values[k, :m])
    return out

