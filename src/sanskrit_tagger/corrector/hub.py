"""Загрузка корректора с Hugging Face Hub."""
import json

from sanskrit_tagger.corrector.channel import build_channel
from sanskrit_tagger.corrector.corrector import Corrector, is_denoiser
from sanskrit_tagger.corrector.model import EditTagger
from sanskrit_tagger.corrector.vocab import Vocab

REPO = "koleslena/sanskrit-ocr-corrector"

#: Имена файлов в репозитории весов. Денойзер лежит в своём файле, а не
#: на месте модели правок: версии 0.4.0 и 0.4.1 читают edit_tagger.pth как
#: модель правок и на денойзере выдавали бы мусор.
TAGGER, ENCODER = "edit_tagger.pth", "encoder.pth"
DENOISER = "denoiser.pth"
VOCAB, TABLE = "vocab.json", "confusion.json"
LEXICON = "lexicon.txt"

MODELS = ("auto", "denoiser", "tagger")


def missing(error):
    """Ошибка Hub «такого файла нет» (имена классов менялись по версиям)."""
    return any("EntryNotFound" in cls.__name__
               for cls in type(error).__mro__)


def load_corrector(repo_id=REPO, revision=None, hybrid=True, device=None,
                   model="auto", **kwargs):
    """Корректор с весами из репозитория моделей.

    model — какую модель взять: "denoiser", "tagger" (модель правок, как в
    0.4.0) или "auto" — денойзер, если он есть в репозитории, иначе модель
    правок. hybrid касается только модели правок: hybrid=False — одни
    головки, один файл весов и один проход вместо девяти, но лишних правок
    больше. revision закрепляет версию весов (метка или номер коммита
    репозитория).
    """
    from huggingface_hub import hf_hub_download

    if model not in MODELS:
        raise ValueError(f"model: одно из {MODELS}, а не {model!r}")

    def fetch(name):
        return hf_hub_download(repo_id, name, revision=revision)

    net = None
    if model in ("auto", "denoiser"):
        try:
            net, _ = EditTagger.load(fetch(DENOISER))
        except Exception as error:  # noqa: BLE001 — разбор ниже
            if model == "denoiser" or not missing(error):
                raise
    if net is None:
        net, _ = EditTagger.load(fetch(TAGGER))
    vocab = Vocab.load(fetch(VOCAB))
    lm = channel = None
    if hybrid and not is_denoiser(net):
        lm, _ = EditTagger.load(fetch(ENCODER))
        with open(fetch(TABLE), encoding="utf-8") as fh:
            channel = build_channel(json.load(fh))
    return Corrector(net, vocab, lm=lm, channel=channel, device=device,
                     **kwargs)


def load_lexicon(repo_id=REPO, revision=None):
    """Лексикон словоформ из того же репозитория, что и веса."""
    from huggingface_hub import hf_hub_download

    from sanskrit_tagger.corrector.lexicon import Lexicon
    return Lexicon.load(hf_hub_download(repo_id, LEXICON,
                                        revision=revision))
