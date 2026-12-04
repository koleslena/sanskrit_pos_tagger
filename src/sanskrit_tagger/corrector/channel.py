"""Матрица путаницы распознавателя для выбора замены.

Код перенесён из sanskrit_nlp_models (пакет corrector), где модель
обучается и проверяется; здесь только то, что нужно для применения.
"""
import math

#: Пара «было — увидели» должна встретиться в обучающей части хотя бы
#: столько раз, чтобы считаться настоящей путаницей, а не случайностью.
MIN_COUNT = 5

#: Каждая stride-я позиция маскируется в своей копии текста.
STRIDE = 8


def build_channel(table, min_count=MIN_COUNT):
    """Матрица путаницы в виде «увидели -> {было: log p(увидели | было)}».

    В каждом наборе есть и сам увиденный символ с вероятностью того, что
    распознаватель его не тронул.
    """
    reverse = {}
    for true, info in table["per_char"].items():
        total = info["total"]
        if not total:
            continue
        keep = 1.0 - info["p_sub"] - info["p_del"]
        if keep > 0:
            reverse.setdefault(true, {})[true] = math.log(keep)
        for seen, n in info["subs"].items():
            if n >= min_count and seen != true:
                reverse.setdefault(seen, {})[true] = math.log(n / total)
    return reverse


def masked_positions(length, stride=STRIDE):
    """Разбиение позиций текста на stride групп: каждая позиция в одной."""
    groups = [list(range(k, length, stride)) for k in range(stride)]
    return [g for g in groups if g]
