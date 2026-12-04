from sanskrit_tagger.pos_tagger import POSTagger
from sanskrit_tagger.segmenter import Segmenter

def get_pos_tagger(model, **kwargs):
    return POSTagger(model, model.char2id, model.unique_tags, **kwargs)

def get_segmenter(model, **kwargs):
    return Segmenter(model, model.char2id, **kwargs)



def get_corrector(model, vocab, **kwargs):
    """Корректор OCR из уже загруженной модели правок и её словаря."""
    from sanskrit_tagger.corrector.corrector import Corrector
    return Corrector(model, vocab, **kwargs)


def load_corrector(**kwargs):
    """Корректор OCR с весами с Hugging Face Hub."""
    from sanskrit_tagger.corrector.hub import load_corrector as load
    return load(**kwargs)


def load_lexicon(**kwargs):
    """Лексикон словоформ санскрита с Hugging Face Hub."""
    from sanskrit_tagger.corrector.hub import load_lexicon as load
    return load(**kwargs)
