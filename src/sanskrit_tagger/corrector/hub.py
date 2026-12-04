"""Загрузка корректора с Hugging Face Hub."""
import json

from sanskrit_tagger.corrector.channel import build_channel
from sanskrit_tagger.corrector.corrector import Corrector
from sanskrit_tagger.corrector.model import EditTagger
from sanskrit_tagger.corrector.vocab import Vocab

REPO = "koleslena/sanskrit-ocr-corrector"

#: Имена файлов в репозитории весов.
TAGGER, ENCODER = "edit_tagger.pth", "encoder.pth"
VOCAB, TABLE = "vocab.json", "confusion.json"
LEXICON = "lexicon.txt"


def load_corrector(repo_id=REPO, revision=None, hybrid=True, device=None,
                   **kwargs):
    """Корректор с весами из репозитория моделей.

    hybrid=False — одни головки правок: один файл весов и один проход
    модели вместо девяти, но лишних правок больше. revision закрепляет
    версию весов (метка или номер коммита репозитория).
    """
    from huggingface_hub import hf_hub_download

    def fetch(name):
        return hf_hub_download(repo_id, name, revision=revision)

    model, _ = EditTagger.load(fetch(TAGGER))
    vocab = Vocab.load(fetch(VOCAB))
    lm = channel = None
    if hybrid:
        lm, _ = EditTagger.load(fetch(ENCODER))
        with open(fetch(TABLE), encoding="utf-8") as fh:
            channel = build_channel(json.load(fh))
    return Corrector(model, vocab, lm=lm, channel=channel, device=device,
                     **kwargs)


def load_lexicon(repo_id=REPO, revision=None):
    """Лексикон словоформ из того же репозитория, что и веса."""
    from huggingface_hub import hf_hub_download

    from sanskrit_tagger.corrector.lexicon import Lexicon
    return Lexicon.load(hf_hub_download(repo_id, LEXICON,
                                        revision=revision))
