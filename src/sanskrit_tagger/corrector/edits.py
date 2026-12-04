"""Метки правок: оставить, убрать, заменить — и вставка после символа.

Код перенесён из sanskrit_nlp_models (пакет corrector), где модель
обучается и проверяется; здесь только то, что нужно для применения.
"""


KEEP, DELETE, REPLACE = 0, 1, 2

OP_NAMES = ("KEEP", "DELETE", "REPLACE")

N_OPS = 3


def apply_tags(src, ops, reps, ins):
    """Применяет метки к src и возвращает исправленный текст."""
    out = [ins[0]]
    for i, ch in enumerate(src, 1):
        if ops[i] == KEEP:
            out.append(ch)
        elif ops[i] == REPLACE:
            out.append(reps[i] or ch)
        out.append(ins[i])
    return "".join(out)
