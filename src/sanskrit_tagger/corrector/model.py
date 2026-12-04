"""Модель правок: энкодер трансформера и три головы.

Код перенесён из sanskrit_nlp_models (пакет corrector), где модель
обучается и проверяется; здесь только то, что нужно для применения.
"""
import math
import os

import torch
from torch import nn

from sanskrit_tagger.corrector import edits
from sanskrit_tagger.corrector.vocab import PAD_ID

DEFAULTS = {"d_model": 256, "n_layers": 6, "n_heads": 4, "d_ff": 1024,
            "dropout": 0.1, "max_len": 512,
            "input_norm": True, "scale_emb": False}

#: Чем было до: эмбеддинги умножались на sqrt(d), нормализации на входе не
#: было. Старые чекпоинты несут свою конфигурацию и грузятся по-прежнему,
#: см. load().
LEGACY = {"input_norm": False, "scale_emb": True}


class EditTagger(nn.Module):
    def __init__(self, vocab_size, **kw):
        super().__init__()
        cfg = dict(DEFAULTS, **kw)
        self.config = dict(cfg, vocab_size=vocab_size)
        d = cfg["d_model"]
        # Умножение эмбеддингов на sqrt(d) пришло из исходного
        # трансформера, где позиции синусоидальные и имеют фиксированный
        # масштаб около единицы. Здесь позиции обучаемые и стартуют из
        # N(0, 1), так что множитель 16 давит их в шестнадцать раз — модели
        # почти нечем отличать порядок символов от их состава. BERT и GPT-2
        # не умножают, а нормализуют сумму на входе; делаем так же.
        self.scale = math.sqrt(d) if cfg["scale_emb"] else 1.0
        self.max_len = cfg["max_len"]
        self.emb = nn.Embedding(vocab_size, d, padding_idx=PAD_ID)
        self.pos = nn.Embedding(cfg["max_len"], d)
        self.in_norm = nn.LayerNorm(d) if cfg["input_norm"] else nn.Identity()
        self.drop = nn.Dropout(cfg["dropout"])
        layer = nn.TransformerEncoderLayer(
            d, cfg["n_heads"], cfg["d_ff"], cfg["dropout"],
            activation="gelu", batch_first=True, norm_first=True)
        # enable_nested_tensor несовместим с norm_first и всё равно отключается
        # самим torch, просто с предупреждением на каждый запуск.
        self.encoder = nn.TransformerEncoder(layer, cfg["n_layers"],
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.op_head = nn.Linear(d, edits.N_OPS)
        self.rep_head = nn.Linear(d, vocab_size)
        self.ins_head = nn.Linear(d, vocab_size)

    def forward(self, x):
        """x: [B, T] номера символов. Возвращает три набора логитов."""
        if x.size(1) > self.max_len:
            raise ValueError(
                f"последовательность {x.size(1)} длиннее окна модели "
                f"{self.max_len}: данные надо фильтровать по длине "
                f"испорченного варианта, а не эталона")
        pad = x == PAD_ID
        # Нулевая позиция из маски исключается всегда. В настоящих данных
        # там служебный <bos>, так что ничего не меняется; но если строка
        # окажется целиком из заполнителя, внимание получит пустое
        # множество ключей и выдаст NaN вместо ошибки.
        pad = torch.cat([torch.zeros_like(pad[:, :1]), pad[:, 1:]], dim=1)
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.emb(x) * self.scale + self.pos(positions)
        h = self.drop(self.in_norm(h))
        h = self.norm(self.encoder(h, src_key_padding_mask=pad))
        return self.op_head(h), self.rep_head(h), self.ins_head(h)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def save(self, path, extra=None):
        """Веса и конфигурация рядом: модель поднимается без скрипта
        обучения."""
        state = {"config": self.config, "model_state_dict": self.state_dict()}
        if extra:
            state.update(extra)
        tmp = str(path) + ".part"
        torch.save(state, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        path = os.path.expanduser(path)
        try:
            state = torch.load(path, map_location=map_location,
                               weights_only=False)
        except TypeError:        # torch старее 2.0 не знает weights_only
            state = torch.load(path, map_location=map_location)
        cfg = dict(LEGACY, **state["config"])
        model = cls(cfg.pop("vocab_size"), **cfg)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        return model, state
