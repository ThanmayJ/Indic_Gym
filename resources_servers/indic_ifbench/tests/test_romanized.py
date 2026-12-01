# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Romanized languages (<lang>_roman): Latin sentence rules, spelling-tolerant matching (R2), keyword stems (R3), Latin
script rules (R4), word lists, and a smoke run over the released romanized rows."""

import json
import os
from pathlib import Path

import pytest

from resources_servers.indic_ifbench import languages
from resources_servers.indic_ifbench.evaluation import evaluate, get_instruction, instruction_kwargs
from resources_servers.indic_ifbench.languages import match_form, split_sentences
from resources_servers.indic_ifbench.task_data import (
    ALL_LANGUAGES,
    LANGUAGES,
    ROMANIZED_LANGUAGES,
    TaskData,
    expand_languages,
    normalize_language,
    validate_instruction,
)


def check(instruction_id, value, kwargs, lang="hi_roman", resources=None):
    instruction = get_instruction(instruction_id, lang, resources or {})
    instruction.build_description(**instruction_kwargs(instruction, dict(kwargs)))
    return instruction.check_following(value)


def fixed(**strings):
    return {"_lang": {"fixed": strings}}


# ---------------------------------------------------------------- configs, word lists, task contract


def test_every_dataset_language_has_a_romanized_config():
    assert languages.romanized_languages() == sorted(ROMANIZED_LANGUAGES)
    assert not set(languages.dataset_languages()) & set(ROMANIZED_LANGUAGES)
    for lang in LANGUAGES:
        native, roman = languages.config(lang), languages.config(f"{lang}_roman")
        assert roman["script"] == "latin" and roman["romanized_from"] == lang
        assert roman.get("keyword_stem_matching") == native.get("keyword_stem_matching")
        assert roman["abbreviations_reviewed"] is False and roman["script_rules_reviewed"] is False


@pytest.mark.parametrize("lang", ROMANIZED_LANGUAGES)
def test_romanized_word_lists_load_and_are_flagged_unreviewed(lang):
    resources = languages.resources(lang)
    assert resources["reviewed"] is False
    for key in ("pronouns", "conjunctions", "stopwords"):
        assert resources[key] and all(isinstance(w, str) and w.strip() for w in resources[key])
    # the first pronoun of the list counts through the full evaluation path (word list loaded from data/languages)
    pronoun = resources["pronouns"][0]
    assert evaluate(["count:pronouns"], [{"N": 1}], language=lang, response=f"{pronoun} ...") == ([True], [True])


def test_language_codes_groups_and_ids():
    assert normalize_language("ka_roman") == "kn_roman"
    assert normalize_language("mal_roman") == "ml_roman"
    assert expand_languages(["roman"]) == list(ROMANIZED_LANGUAGES)
    assert expand_languages(["native"]) == list(LANGUAGES)
    assert expand_languages(["hi", "mar_roman"]) == ["hi", "mr_roman"]
    assert ALL_LANGUAGES[: len(LANGUAGES)] == LANGUAGES  # native task ids are unchanged
    with pytest.raises(ValueError):
        normalize_language("xx_roman")
    task = TaskData(
        id=1, language="hi_roman", prompt="Teen shabd likhiye.", instruction_id_list=["words:alphabet"], kwargs=[{}]
    )
    assert task.language == "hi_roman"


# ---------------------------------------------------------------- Latin sentence rules


@pytest.mark.parametrize(
    ("text", "n"),
    [
        ("Main ghar gaya. Tum kahan ho? Wah! Theek hai…", 4),
        ("Pehla vakya। Doosra vakya।", 2),  # danda kept by the model
        ("Pehla vakya।Doosra vakya।", 2),  # a danda needs no space
        ("Pehla vakya | doosra vakya |", 2),  # "|" typed for a danda
        ("| ek | do |\n| teen | char |", 1),  # Markdown table rows are not split
        ("Dr. Sharma aaye. Woh khush hain.", 2),  # English abbreviation
        ("Taapmaan 3.5 degree hai. Barish hogi.", 2),  # decimal point
    ],
)
def test_latin_sentence_splitting(text, n):
    assert len(split_sentences(text, "hi_roman")) == n


def test_latin_sentence_types():
    assert check("ratio:sentence_type", "Yeh ghar hai. Woh ped hai। Kya tum aaye?", {})
    assert check("ratio:sentence_balance", "Yeh ghar hai. Kya tum aaye? Wah!", {})
    assert len(split_sentences("Yeh kitab hai۔ Kya aap aaye؟", "ur_roman")) == 2  # Urdu marks for Roman Urdu


# ---------------------------------------------------------------- R2: spelling-tolerant matching


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("Bhaarat", "bharat", True),
        ("Bhārat", "BHARAT", True),
        ("Neela", "nila", True),
        ("Poojaa", "puja", True),
        ("Śvetaśīrṣa", "svetasirsa", True),
        ("Śvetaśīrṣa", "shvetashirsha", False),  # ś -> s, not sh: transliteration schemes are not unified
        ("Bharat", "Bharti", False),
        ("Pattar", "patar", False),  # doubled consonants are kept
        ("Nela", "nila", False),  # a single e is not i
    ],
)
def test_match_form(a, b, same):
    assert (match_form(a, "hi_roman") == match_form(b, "hi_roman")) == same


def test_match_form_leaves_native_text_and_native_languages_alone():
    assert match_form("Mera uttar: पानी कहाँ है?", "hi_roman") == "mera uttar: पानी कहाँ है?"
    assert match_form("ತಿನ್ನು ಕ್ಯಾಕ್ಟಸ್‌ರೂಪಿ", "kn_roman") == "ತಿನ್ನು ಕ್ಯಾಕ್ಟಸ್‌ರೂಪಿ"
    for lang in ("hi", "ur", "ta", "ru"):
        assert match_form("Bhaarat Neela Bhārat", lang) == "Bhaarat Neela Bhārat"


@pytest.mark.parametrize(
    ("instruction_id", "response", "kwargs", "expected"),
    [
        ("sentence:keyword", "Pehla vakya. Mera Bharat mahan hai.", {"word": "Bhaarat", "N": 2}, True),
        ("sentence:keyword", "Pehla vakya. Mera BHĀRAT mahan hai.", {"word": "Bhaarat", "N": 2}, True),
        ("sentence:keyword", "Pehla vakya. Mera Bharati mahan hai.", {"word": "Bhaarat", "N": 2}, False),  # whole word
        ("sentence:keyword", "Mera Bharat mahan hai. Doosra vakya.", {"word": "Bhaarat", "N": 2}, False),
        (
            "count:keywords_multiple",
            "nadi neela neela taara taaraa tara ped ped peD pēd ped phal phal phal phal phal phal phaal",
            {"keyword1": "Nadi", "keyword2": "Nila", "keyword3": "Tara", "keyword4": "Ped", "keyword5": "Phal"},
            True,
        ),
        ("words:words_position", "Main Kitaab padhta hoon kitab abhi", {"keyword": "Kitab"}, True),
        ("words:words_position", "Main Kitaabein padhta hoon kitab abhi", {"keyword": "Kitab"}, False),
        (
            "words:keywords_specific_position",
            "Ek vakya hai. Mera Ghar bada hai.",
            {"keyword": "Gharr", "n": 2, "m": 2},
            False,  # doubled consonants are not collapsed
        ),
        ("count:person_names", "Raam aur Shyaam aaye", {"N": 2, "_lang": {"names": ["Ram", "Shyam", "Mohan"]}}, True),
        ("count:person_names", "Ramesh aur Shyamal aaye", {"N": 1, "_lang": {"names": ["Ram", "Shyam"]}}, False),
        ("format:options", "haan.", {"options": "Haan/nahin/shayad", **fixed(or_word="Ya")}, True),
        (
            "format:options",
            "Mujhe pataa hai",
            {"options": "Mujhe pata hai Ya mujhe nahi pata", **fixed(or_word="Ya")},
            True,
        ),
        ("format:options", "Haan, shayad", {"options": "Haan/nahin/shayad", **fixed(or_word="Ya")}, False),
        (
            "repeat:repeat_simple",
            "Yahaan keval yahi vaakya likhein.",
            fixed(repeat_simple_sentence="Yahan keval yahi vakya likhein."),
            True,
        ),
        (
            "repeat:repeat_simple",
            "Yahan keval yeh vakya likhein.",
            fixed(repeat_simple_sentence="Yahan keval yahi vakya likhein."),
            False,
        ),
        (
            "format:output_template",
            "Meraa Uttar: x Mera nishkarsh: y Bhavishya ka paridrishya: z",
            fixed(
                my_answer="Mera uttar:", my_conclusion="Mera nishkarsh:", future_outlook="Bhavishya ka paridrishya:"
            ),
            True,
        ),
        (
            "custom:european_capitals_sort",
            "reykjavik, Helsinki",
            fixed(european_capitals=["Rekyavik", "Helsinki"]),
            False,
        ),
        (
            "custom:european_capitals_sort",
            "Rekyaavik, HELSINKI",
            fixed(european_capitals=["Rekyavik", "Helsinki"]),
            True,
        ),
        ("custom:word_reverse", "Eegal bald", fixed(bald_eagle="Bald igal"), True),
        (
            "custom:csv_city",
            "id,desh,shahar,varsh,sankhyaa\n" + "1,a,b,2020,3\n" * 7,
            fixed(csv_city_cols=["ID", "Desh", "Shahar", "Varsh", "Sankhya"]),
            True,
        ),
        ("words:last_first", "Main ghar gaya. Gayaa woh khel. Khel achha hai.", {}, True),
        ("words:paragraph_last_first", "Ghar achha hai ghaar.\nMain jata hoon main.", {}, True),
    ],
)
def test_spelling_tolerant_matching(instruction_id, response, kwargs, expected):
    assert check(instruction_id, response, kwargs) == expected


def test_word_lists_match_spelling_variants():
    resources = {"pronouns": ["Main", "Tum", "Woh"], "conjunctions": ["Aur", "Lekin"], "stopwords": ["Hai", "Ka"]}
    assert check("count:pronouns", "MAIN aur tum", {"N": 2}, resources=resources)
    assert not check("count:pronouns", "Mainne aur tumhara", {"N": 1}, resources=resources)
    assert check("count:conjunctions", "Raam aaur Shyam lēkin Mohan", {"small_n": 2}, resources=resources)
    assert not check("ratio:stop_words", "Yeh ghar haai", {"percentage": 30}, resources=resources)  # haai = hai


def test_mcq_label_spelling_variant_keeps_question_lengths():
    questions = ["Kya hai?", "Yeh kya cheez hai bhai?", "Bisvin sadi ki kala ka itihas kya hai?"]
    questions.append("Bisvin sadi ki kala ka itihas kis andolan se shuru hota hai bhai?")
    options = "\nA. ek\nB. do\nC. teen\nD. char\nE. paanch\n"
    body = "".join(
        f"{label} {i + 1}. {q}{options}"
        for i, (label, q) in enumerate(zip(["PRASHNA", "Prashnaa", "Prashna", "prashna"], questions))
    )
    assert check("custom:mcq_count_length", body, fixed(question_label="Prashna"))
    reordered = "".join(f"Prashna {i + 1}. {q}{options}" for i, q in enumerate(reversed(questions)))
    assert not check("custom:mcq_count_length", reordered, fixed(question_label="Prashna"))


@pytest.mark.parametrize(
    ("instruction_id", "response", "kwargs", "expected"),
    [
        # character and word counts are taken from the text as written (no vowel collapsing, no diacritic removal)
        ("words:prime_lengths", "Bhaarat ki", {}, True),  # 7 and 2 characters
        ("words:prime_lengths", "Bharat ki", {}, False),  # 6 characters
        ("custom:character_reverse", "elgae dlab", fixed(bald_eagle="Bald eagle"), True),
        ("custom:character_reverse", "elgee dlab", fixed(bald_eagle="Bald eagle"), False),
        ("ratio:sentence_words", "Raam aaya. Shyam gya. Sitaa gai.", {}, True),  # 10 characters each, as written
        ("words:repeats", "Bhaarat Bharat Bhārat", {"small_n": 1}, True),  # different spellings are different words
        ("count:unique_word_count", "Bhaarat Bharat Bhārat", {"N": 3}, True),
    ],
)
def test_counting_checks_use_the_text_as_written(instruction_id, response, kwargs, expected):
    assert check(instruction_id, response, kwargs) == expected


def test_native_languages_do_not_normalize_spellings():
    # Latin words inside a Hindi (Devanagari) answer still match exactly, as before
    assert check("sentence:keyword", "Mera Bhaarat mahan hai।", {"word": "Bhaarat", "N": 1}, lang="hi")
    assert not check("sentence:keyword", "Mera Bharat mahan hai।", {"word": "Bhaarat", "N": 1}, lang="hi")
    assert not check(
        "repeat:repeat_simple", "केवल यही वाक्य लिखे।", fixed(repeat_simple_sentence="केवल यही वाक्य लिखें।"), lang="hi"
    )


# ---------------------------------------------------------------- R3: keyword suffixes in ta / ml / te / kn


@pytest.mark.parametrize(
    ("lang", "keyword", "word", "expected"),
    [
        ("ta_roman", "Puthagam", "puthagaththai", True),
        ("ta_roman", "Kiraganam", "Kiraganangal", True),
        ("ml_roman", "Pusthakam", "pusthakathe", True),
        ("te_roman", "Pustakam", "pustakaanni", True),
        ("kn_roman", "Badalayisu", "badalayisuva", True),
        ("kn_roman", "Pustaka", "Pustakavannu", False),  # stem "pusta" has 5 letters: exact match only
        ("ta_roman", "Kathavu", "kathai", False),  # door vs story: the 5-letter stem is too short
        ("ta_roman", "Thaalam", "thalai", False),  # rhythm vs head
        ("ta_roman", "Maram", "maram", True),
        ("ta_roman", "Maram", "marathil", False),
        ("hi_roman", "Kitaab", "kitaabein", False),  # other languages: whole words only
        ("ta_roman", "Puthagam", "Puthagam", True),
    ],
)
def test_romanized_keyword_stems(lang, keyword, word, expected):
    assert languages.is_keyword(word, keyword, lang) == expected
    assert check("sentence:keyword", f"Naan {word} padithen.", {"word": keyword, "N": 1}, lang=lang) == expected


# ---------------------------------------------------------------- R4: Latin script rules


def test_latin_script_rules():
    assert languages.alphabet_ends("hi_roman") == ("a", "z")
    assert languages.vowel_types("Bhārat", "hi_roman") == {"a"}
    assert languages.vowel_types("Kitaabein", "hi_roman") == {"a", "e", "i"}
    assert languages.has_consonant_cluster("prashna", "hi_roman")
    assert languages.has_consonant_cluster("Kṣatriya", "hi_roman")  # ṣ is the consonant s
    assert not languages.has_consonant_cluster("kamala", "hi_roman")
    syllables = {w: languages.count_syllables(w, "hi_roman") for w in ("bhaarat", "kya", "aaiye", "hmm", "2024")}
    assert syllables == {"bhaarat": 2, "kya": 1, "aaiye": 2, "hmm": 1, "2024": 0}  # aai-ye; no vowel but letters: 1


@pytest.mark.parametrize(
    ("instruction_id", "response", "expected"),
    [
        ("words:alphabet", "Aam bhi Chalo, dekho ekdam.", True),
        ("words:alphabet", "yeh zara Apna", True),  # loops after z
        ("words:alphabet", "Aam Chalo", False),
        ("words:consonants", "Prashna sthiti, mitra!", True),
        ("words:consonants", "Prashna kamala", False),
        ("words:vowel", "Kamal ka ghar Bhārat mein", True),  # a, e
        ("words:vowel", "Kamal ki kitab pe uska", False),  # a, i, e, u
        ("words:odd_even_syllables", "Kya bharat ka sundar", True),  # 1 2 1 2 vowel groups
        ("words:odd_even_syllables", "Kya bhaarat kamala", True),  # 1 2 3
        ("words:odd_even_syllables", "Kya hai", False),  # 1 1
        ("words:no_consecutive", "Kamal kitab", False),
        ("sentence:alliteration_increment", "Ram aaya. Kamal kapda kal laya.", True),
    ],
)
def test_latin_script_checkers(instruction_id, response, expected):
    assert check(instruction_id, response, {}) == expected


# ---------------------------------------------------------------- smoke run over the released rows

DATASET_DIR = os.environ.get("INDIC_IFBENCH_DATASET_DIR")


@pytest.mark.skipif(not DATASET_DIR, reason="set INDIC_IFBENCH_DATASET_DIR to a local copy of ai4bharat/IndicIFBench")
@pytest.mark.parametrize("lang", ROMANIZED_LANGUAGES)
def test_released_romanized_rows_validate_and_score(lang):
    root = Path(DATASET_DIR)
    path = next(p for p in (root / "data" / lang / "train.jsonl", root / lang / "train.jsonl") if p.is_file())
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert rows
    for row in rows:
        kwargs = [validate_instruction(i, k, language=lang) for i, k in zip(row["instruction_id_list"], row["kwargs"])]
        # no MissingResource / verifier error; the prompt as a response gives ordinary pass/fail decisions
        strict, loose = evaluate(
            row["instruction_id_list"], kwargs, language=lang, response=row["prompt"], prompt=row["prompt"]
        )
        assert len(strict) == len(loose) == len(kwargs)
        assert all(loose_value for strict_value, loose_value in zip(strict, loose) if strict_value)
