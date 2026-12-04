"""От вероятностей модели к меткам; окна для длинных текстов.

Код перенесён из sanskrit_nlp_models (пакет corrector), где модель
обучается и проверяется; здесь только то, что нужно для применения.
"""
from sanskrit_tagger.corrector.edits import DELETE, KEEP, REPLACE

def pick_tags(op_probs, rep_chars, ins_chars, ins_probs,
              threshold=0.5, ins_threshold=None):
    """Метки по вероятностям модели.

    op_probs — по тройке (оставить, убрать, заменить) на позицию;
    rep_chars, ins_chars — лучший символ для замены и для вставки (пустая
    строка означает «ничего не вставлять»); ins_probs — уверенность вставки.
    Нулевая позиция служебная, её op всегда KEEP, но вставка в неё разрешена.

    Порог работает только в одну сторону. Правка должна быть ещё и вероятнее,
    чем «оставить», поэтому пороги ниже примерно трети ничего не меняют: это
    обычный argmax. Порогом модель можно сделать осторожнее, но не смелее.
    """
    if ins_threshold is None:
        ins_threshold = threshold
    ops, reps, ins = [], [], []
    for i, (p_keep, p_del, p_rep) in enumerate(op_probs):
        op, rep = KEEP, ""
        if i > 0:
            best = DELETE if p_del >= p_rep else REPLACE
            p_best = max(p_del, p_rep)
            if p_best >= threshold and p_best > p_keep:
                op = best
                rep = rep_chars[i] if op == REPLACE else ""
                if op == REPLACE and not rep:
                    op = KEEP          # голова символа промолчала — не трогаем
        ops.append(op)
        reps.append(rep)
        ins.append(ins_chars[i] if ins_probs[i] >= ins_threshold else "")
    return ops, reps, ins


def windows(length, max_len=512, margin=32):
    """Разбиение текста длиной length на окна.

    Возвращает список (начало окна, конец окна, начало середины, конец
    середины) в координатах текста. Метки берутся только из середины, поля
    нужны модели как контекст. Для текста, который влезает целиком, одно окно.
    """
    budget = max_len - 1                      # место под служебный символ
    if length <= budget:
        return [(0, length, 0, length)]
    step = max(1, budget - 2 * margin)
    out = []
    for core_start in range(0, length, step):
        core_end = min(core_start + step, length)
        start = max(0, core_start - margin)
        end = min(length, core_end + margin)
        out.append((start, end, core_start, core_end))
        if core_end >= length:
            break
    return out


def merge_windows(length, pieces):
    """Склейка меток из окон в один набор на весь текст.

    pieces — список (начало окна, начало середины, конец середины, метки окна),
    где метки — тройка (ops, reps, ins) длиной «длина окна + 1». Вставка в
    нулевую позицию берётся только из первого окна: в остальных она относится
    к символу, который уже покрыт предыдущим окном.
    """
    ops = [KEEP] * (length + 1)
    reps = [""] * (length + 1)
    ins = [""] * (length + 1)
    for start, core_start, core_end, (w_ops, w_reps, w_ins) in pieces:
        if start == 0 and core_start == 0:
            ins[0] = w_ins[0]
        for c in range(core_start, core_end):
            i = c - start + 1
            ops[c + 1] = w_ops[i]
            reps[c + 1] = w_reps[i]
            ins[c + 1] = w_ins[i]
    return ops, reps, ins
