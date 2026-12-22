"""ROUND 22 — the fleet: all fifty micro-modules, the stateful
companions and the six addons. See FEATURES3.md for the catalog."""

import datetime

from cognify import MindBuilder
from cognify.core.fleet import FLEET_ALL, fleet_catalog
from cognify.emotions.emotion_state import EmotionalState


def build(*methods):
    b = MindBuilder("fleet")
    for method in methods:
        b = getattr(b, method)()
    return b.with_memory().with_reasoning().with_emotions().build()


ROWS = [
    ("rhyme", "with_rhyme_book", "rhyme with cat", "hat"),
    ("opposite", "with_opposites", "what is the opposite of hot?", "cold"),
    ("synonym", "with_synonyms", "another word for happy?", "glad"),
    ("translate", "with_translator", "how do you say hello in spanish?", "hola"),
    ("acronym-meaning", "with_acronym_meanings", "what does NASA stand for?", "Aeronautics"),
    ("capital", "with_capital_cities", "what is the capital of France?", "Paris"),
    ("currency", "with_currency_book", "what is the currency of Japan?", "yen"),
    ("language", "with_language_book", "what language do they speak in Brazil?", "Portuguese"),
    ("emoji", "with_emoji_book", "emoji for coffee", "☕"),
    ("zodiac", "with_zodiac", "zodiac sign for march 15?", "Pisces"),
    ("birthstone", "with_birthstones", "birthstone for april?", "diamond"),
    ("color-mix", "with_color_mixing", "what do red and blue make?", "purple"),
    ("metaphor", "with_metaphors", "metaphor for love?", "fire"),
    ("simile", "with_similes", "simile for brave?", "lion"),
    ("morse", "with_morse", "morse code for sos", "---"),
    ("spelling", "with_spelling_bee", "spell elephant", "e-l-e-p-h-a-n-t"),
    ("leetspeak", "with_leetspeak", "say elephant in leetspeak", "3l3ph4n7"),
    ("pig-latin", "with_pig_latin", "pig latin for elephant", "elephantway"),
    ("backwards", "with_backwards_speaker", "say python backwards", "nohtyp"),
    ("acronymize", "with_acronym_maker", "acronym for mind built with code", "MBWC"),
    ("letter-count", "with_letter_counter", "how many letters in elephant?", "8 letters"),
    ("word-count", "with_word_counter", "how many words in the quick brown fox?", "4 words"),
    ("palindrome", "with_palindrome_check", "is level a palindrome?", "is yes"),
    ("pluralize", "with_pluralizer", "what is the plural of leaf?", "leaves"),
    ("shout", "with_shouter", "shout hello there", "HELLO THERE"),
    ("whisper", "with_whisperer", "whisper HELLO THERE", "... hello there."),
    ("reading-time", "with_reading_time", "reading time for " + "word " * 45, "1 minute"),
    ("roman-to", "with_roman_numerals", "roman numeral for 49?", "XLIX"),
    ("roman-from", "with_roman_numerals", "what is XIV in numbers?", "14"),
    ("binary-to", "with_binary", "binary for 42?", "101010"),
    ("binary-from", "with_binary", "what is 101010 in decimal?", "42"),
    ("prime", "with_prime_check", "is 97 prime?", "97 is"),
    ("factors", "with_prime_check", "prime factors of 84?", "2 × 2 × 3 × 7"),
    ("gcd", "with_gcd_lcm", "gcd of 12 and 18?", "is 6."),
    ("lcm", "with_gcd_lcm", "lcm of 4 and 6?", "is 12."),
    ("percent", "with_percent_of", "what percent of 120 is 30?", "25%"),
    ("tip", "with_tip_calc", "tip on a 40 dollar bill at 15 percent?", "46.00"),
    ("split", "with_split_bill", "split 90 dollars between 4 people?", "22.50"),
    ("age", "with_age_from_year", "how old is someone born in 1990?",
     str(datetime.date.today().year - 1990)),
    ("weekday", "with_weekday_of", "what weekday was 2024-01-01?", "Monday"),
    ("days-between", "with_days_between", "how many days between 2024-01-01 and 2024-03-01?",
     "60 days"),
    ("today", "with_date_today", "what is the date today?",
     str(datetime.date.today().year)),
    ("nickname", "with_nickname_forge", "nickname for alexandra?", "lexi"),
    ("joke", "with_joke_book", "tell me a joke", "scarecrow"),
    ("pun", "with_pun_book", "pun about time", "unwind"),
    ("magic8", "with_magic_8ball", "magic 8 ball, will it rain?", "certain"),
    ("dice", "with_dice_roller", "roll a dice", "5"),
    ("coin", "with_coin_flipper", "flip a coin", "heads"),
    ("rps", "with_rock_paper_scissors", "rock paper scissors rock", "I win"),
    ("riddle-ask", "with_riddle_book", "tell me a riddle", "keys"),
]


def test_fleet_registry_has_exactly_fifty():
    assert len(FLEET_ALL) == 50
    assert len(set(fleet_catalog())) == 50


def test_all_fifty_fleet_modules_respond():
    for name, method, text, expect in ROWS:
        mind = build(method)
        reply = mind.observe(text).text.lower()
        assert expect.lower() in reply, f"{name}: got {reply!r}"


def test_notes_round_trip():
    mind = build("with_note_keeper")
    assert "noted" in mind.observe("note to self: buy milk").text.lower()
    assert "buy milk" in mind.observe("what are my notes?").text.lower()


def test_list_round_trip():
    mind = build("with_list_book")
    mind.observe("add milk to my list")
    assert "milk" in mind.observe("show my list").text.lower()
    mind.observe("remove milk from my list")
    assert "empty" in mind.observe("show my list").text.lower()


def test_pronouns_round_trip():
    mind = build("with_pronoun_book")
    mind.observe("my pronouns are they/them")
    assert "they/them" in mind.observe("what are my pronouns?").text.lower()


def test_riddle_answer_reveal():
    mind = build("with_riddle_book")
    mind.observe("tell me a riddle")
    assert "piano" in mind.observe("what is the answer to the riddle?").text.lower()


def test_number_guess_round():
    mind = build("with_number_guess")
    assert "1 and 100" in mind.observe("play number guess").text
    assert "got it" in mind.observe("is it 42").text.lower()


def test_dice_multi_and_coin_multi():
    mind = build("with_dice_roller", "with_coin_flipper")
    reply = mind.observe("roll 3 dice").text
    assert "total" in reply.lower()
    reply = mind.observe("flip 4 coins").text
    assert "heads" in reply.lower() and "tails" in reply.lower()


# ---- the six addons -------------------------------------------------

def test_kb_access_tracking():
    mind = build()
    mind.observe("a quokka is a marsupial")
    mind.observe("what do you know about a quokka?")
    assert "quokka" in mind.kb.most_accessed(3)
    assert mind.kb.touch("quokka") >= 2


def test_tool_audit():
    mind = MindBuilder("audit").with_memory().with_reasoning().with_tools().build()
    mind.observe("what is 2 + 3?")
    assert sum(mind.tool_audit().values()) > 0


def test_emotion_bias():
    state = EmotionalState()
    applied = state.apply_bias("this is wonderful news")
    assert applied.get("joy", 0) > 0
    assert state.dominant(0.1) == "joy"


def test_confidence_trend_and_snapshot():
    mind = build("with_joke_book")
    for _ in range(4):
        mind.observe("tell me a joke")
    assert isinstance(mind.confidence_trend(), float)
    snapshot = mind.stats_snapshot()
    assert {"cycles", "facts", "memories", "fleet_modules", "tools_used"} <= set(snapshot)
    assert snapshot["fleet_modules"] == 1


def test_set_induction():
    mind = build()
    before = mind.reasoning_options.allow_induction
    mind.set_induction(not before)
    assert mind.reasoning_options.allow_induction == (not before)
