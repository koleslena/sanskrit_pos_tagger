"""Лексикон: какие слова он признаёт и что помечает в тексте."""
from sanskrit_tagger.corrector.lexicon import Lexicon, suspicious
from sanskrit_tagger.corrector.translit import dev_to_slp1


def test_devanagari_goes_to_slp1():
    assert dev_to_slp1("धर्मक्षेत्रे") == "Darmakzetre"
    assert dev_to_slp1("कृष्णः") == "kfzRaH"
    assert dev_to_slp1("तत् त्वम् असि") == "tat tvam asi"


def test_known_whole_or_built_from_known_parts():
    lex = Lexicon(["Darma", "kzetre", "ca"])
    assert lex.known("Darma") and lex.known("Darmakzetre")
    assert not lex.known("Darmakzatre")
    # Короткие куски не в счёт: иначе признаётся что угодно.
    assert not lex.known("caca")
    assert not Lexicon(["ca"], sandhi=False).known("caca")
    assert lex.knows("धर्मक्षेत्रे") and not lex.knows("धर्मक्षत्रे")


def test_suspicious_words_with_their_places():
    lex = Lexicon(["Darma", "kzetre", "kuru"])
    text = "धर्मक्षेत्रे कुरु। कुरुक्षत्रे ॥१॥"
    found = suspicious(text, lex)
    assert [word for _, _, word in found] == ["कुरुक्षत्रे"]
    start, end, word = found[0]
    assert text[start:end] == word
    assert suspicious("123 abc ।।", lex) == []


def test_lexicon_is_read_from_a_file(tmp_path):
    path = tmp_path / "lexicon.txt"
    path.write_text("Darma\n\nkzetre\n", encoding="utf-8")
    lex = Lexicon.load(str(path))
    assert len(lex) == 2 and lex.known("Darma")


def test_vowels_merged_at_the_joint_of_a_compound():
    lex = Lexicon(["sArDa", "ekaka", "rUpyakam", "mahA", "ISvara",
                   "devAlaya"])
    assert lex.known("sArDEkaka")           # a + e -> E
    assert lex.known("maheSvara")           # A + I -> e
    assert lex.known("mahArUpyakam")
    assert not lex.known("sArDOkaka")       # a + e не даёт O
    assert not Lexicon(["sArDa", "ekaka"], sandhi=False).known(
        "sArDEkaka")


def test_glide_before_another_vowel():
    lex = Lexicon(["prati", "upakAra", "maDu", "ariH"])
    assert lex.known("pratyupakAra")        # i + u -> yu
    assert lex.known("maDvariH")            # u + a -> va
    assert not lex.known("pratvupakAra")


def test_word_end_changed_by_outer_sandhi():
    lex = Lexicon(["rAmaH", "punaH", "tat", "vAk", "rUpyakam"])
    for form in ("rAmo", "punar", "tad", "vAg", "rUpyakaM"):
        assert lex.known(form), form
    # Внутри составного слова конец части не меняется внешним сандхи.
    assert not lex.known("rAmorUpyakam")


def test_merge_in_devanagari_with_a_long_enough_right_part():
    lex = Lexicon(["sArDa", "eka", "ekarUpyakam", "rUpyakam"])
    assert lex.knows("सार्धैकरूप्यकं")
    # एक короче четырёх букв: без готовой формы ekarUpyakam не разбирается.
    assert not Lexicon(["sArDa", "eka", "rUpyakam"]).knows("सार्धैकरूप्यकं")
