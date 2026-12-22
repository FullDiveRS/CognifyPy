"""ROUND 22 — fleet modules 1-16: word tables, world tables and text
tricks (rhymes, opposites, synonyms, translation, acronyms, capitals,
currencies, languages, emoji, zodiac, birthstones, colour mixing,
metaphors, similes, morse, spelling). All content is real, checked
reference material; unknown payloads get the honest fallback."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .fleet_base import MicroModule, after, honest, month_day, month_only

# 1 ------------------------------------------------------------------
class FleetRhymeModule(MicroModule):
    name = "rhyme-book"
    _RHYMES = {"cat": ["hat", "mat", "sat", "bat"], "night": ["light", "right", "sight", "bright"],
               "day": ["play", "say", "way", "stay"], "star": ["far", "car", "bar"],
               "love": ["above", "dove"], "sun": ["fun", "run", "one"],
               "tree": ["free", "see", "sea"], "cake": ["bake", "lake", "make", "take"]}
    def matches(self, low: str) -> bool:
        return "rhyme with" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        word = after(low, "rhyme with ")
        if not word:
            return None
        got = self._RHYMES.get(word.strip())
        if not got:
            return honest(f"rhymes for '{word.strip()}'")
        return f"{', '.join(got)} rhyme with {word.strip()}."


# 2 ------------------------------------------------------------------
class FleetOppositeModule(MicroModule):
    name = "opposite-book"
    _OPP = {"hot": "cold", "cold": "hot", "big": "small", "small": "big",
            "fast": "slow", "slow": "fast", "up": "down", "down": "up",
            "happy": "sad", "sad": "happy", "day": "night", "night": "day",
            "open": "closed", "black": "white", "white": "black",
            "loud": "quiet", "quiet": "loud", "early": "late", "late": "early"}
    def matches(self, low: str) -> bool:
        return "opposite of" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        word = after(low, "opposite of ").strip(" .?!") if "opposite of " in low else None
        if not word:
            return None
        got = self._OPP.get(word)
        if not got:
            return honest(f"an opposite for '{word}'")
        return f"The opposite of {word} is {got}."


# 3 ------------------------------------------------------------------
class FleetSynonymModule(MicroModule):
    name = "synonym-book"
    _SYN = {"happy": ["glad", "joyful", "cheerful"], "sad": ["unhappy", "down", "blue"],
            "big": ["large", "huge", "enormous"], "small": ["little", "tiny", "petite"],
            "fast": ["quick", "rapid", "swift"], "smart": ["clever", "bright", "sharp"],
            "angry": ["mad", "furious", "cross"], "tired": ["sleepy", "weary", "drained"]}
    def matches(self, low: str) -> bool:
        return "another word for" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        word = after(low, "another word for ")
        if not word:
            return None
        got = self._SYN.get(word.strip(" .?!"))
        if not got:
            return honest(f"synonyms for '{word.strip()}'")
        return f"{word.strip()} - try {', '.join(got)}."


# 4 ------------------------------------------------------------------
class FleetTranslateModule(MicroModule):
    name = "translator"
    _WORDS = {"hello": {"spanish": "hola", "french": "bonjour", "german": "hallo", "italian": "ciao"},
              "thank you": {"spanish": "gracias", "french": "merci", "german": "danke", "italian": "grazie"},
              "cat": {"spanish": "gato", "french": "chat", "german": "katze", "italian": "gatto"},
              "dog": {"spanish": "perro", "french": "chien", "german": "hund", "italian": "cane"},
              "water": {"spanish": "agua", "french": "eau", "german": "wasser", "italian": "acqua"},
              "friend": {"spanish": "amigo", "french": "ami", "german": "freund", "italian": "amico"},
              "yes": {"spanish": "sí", "french": "oui", "german": "ja", "italian": "sì"},
              "good night": {"spanish": "buenas noches", "french": "bonne nuit",
                             "german": "gute nacht", "italian": "buonanotte"}}
    def matches(self, low: str) -> bool:
        return "how do you say" in low and " in " in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "how do you say ")
        if not payload or " in " not in payload:
            return None
        phrase, lang = payload.rsplit(" in ", 1)
        phrase, lang = phrase.strip(), lang.strip(" .?!")
        got = self._WORDS.get(phrase, {}).get(lang)
        if not got:
            return honest(f"'{phrase}' in {lang}")
        return f"'{phrase}' in {lang} is {got}."


# 5 ------------------------------------------------------------------
class FleetAcronymMeaningModule(MicroModule):
    name = "acronym-meanings"
    _MEANINGS = {"nasa": "National Aeronautics and Space Administration",
                 "laser": "Light Amplification by Stimulated Emission of Radiation",
                 "radar": "Radio Detection and Ranging",
                 "ram": "Random Access Memory", "cpu": "Central Processing Unit",
                 "url": "Uniform Resource Locator", "wifi": "Wireless Fidelity",
                 "gif": "Graphics Interchange Format", "atm": "Automated Teller Machine",
                 "gps": "Global Positioning System"}
    def matches(self, low: str) -> bool:
        return "stand for" in low and "what does" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "what does ")
        if not payload or " stand for" not in payload:
            return None
        word = payload.split(" stand for")[0].strip(" .?!")
        got = self._MEANINGS.get(word)
        if not got:
            return honest(f"what '{word.upper()}' stands for")
        return f"{word.upper()} stands for {got}."


# 6 ------------------------------------------------------------------
class FleetCapitalCityModule(MicroModule):
    name = "capital-cities"
    _CAPITALS = {"france": "Paris", "japan": "Tokyo", "italy": "Rome",
                 "spain": "Madrid", "germany": "Berlin", "canada": "Ottawa",
                 "australia": "Canberra", "brazil": "Brasilia", "egypt": "Cairo",
                 "kenya": "Nairobi", "india": "New Delhi", "norway": "Oslo"}
    def matches(self, low: str) -> bool:
        return "capital of" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        country = after(low, "capital of ")
        if not country:
            return None
        country = country.strip(" .?!").title()
        got = self._CAPITALS.get(country.lower())
        if not got:
            return honest(f"the capital of '{country}'")
        return f"The capital of {country} is {got}."


# 7 ------------------------------------------------------------------
class FleetCurrencyModule(MicroModule):
    name = "currency-book"
    _CURRENCY = {"japan": "the yen", "france": "the euro", "germany": "the euro",
                 "italy": "the euro", "spain": "the euro", "usa": "the US dollar",
                 "united states": "the US dollar", "uk": "the pound sterling",
                 "britain": "the pound sterling", "india": "the rupee",
                 "brazil": "the real", "kenya": "the shilling", "norway": "the krone"}
    def matches(self, low: str) -> bool:
        return "currency of" in low or "currency in" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        country = after(low, "currency of ") or after(low, "currency in ")
        if not country:
            return None
        country = country.strip(" .?!").title()
        got = self._CURRENCY.get(country.lower())
        if not got:
            return honest(f"the currency of '{country}'")
        return f"{country} uses {got}."


# 8 ------------------------------------------------------------------
class FleetLanguageModule(MicroModule):
    name = "language-book"
    _LANG = {"brazil": "Portuguese", "japan": "Japanese", "france": "French",
             "germany": "German", "italy": "Italian", "spain": "Spanish",
             "egypt": "Arabic", "kenya": "Swahili and English",
             "india": "Hindi and English", "china": "Mandarin Chinese",
             "norway": "Norwegian", "canada": "English and French"}
    def matches(self, low: str) -> bool:
        return "what language" in low and ("speak in" in low or "spoken in" in low)
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        marker = "speak in " if "speak in " in low else "spoken in "
        country = after(low, marker)
        if not country:
            return None
        country = country.strip(" .?!").title()
        got = self._LANG.get(country.lower())
        if not got:
            return honest(f"the language of '{country}'")
        return f"They speak {got} in {country}."


# 9 ------------------------------------------------------------------
class FleetEmojiModule(MicroModule):
    name = "emoji-book"
    _EMOJI = {"coffee": "☕", "rain": "🌧️", "sun": "☀️", "cat": "🐱", "dog": "🐶",
              "book": "📚", "heart": "❤️", "pizza": "🍕", "music": "🎵", "fire": "🔥",
              "moon": "🌙", "flower": "🌸", "plane": "✈️", "car": "🚗",
              "bicycle": "🚲", "ghost": "👻"}
    def matches(self, low: str) -> bool:
        return "emoji for" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        word = after(low, "emoji for ")
        if not word:
            return None
        got = self._EMOJI.get(word.strip(" .?!"))
        if not got:
            return honest(f"an emoji for '{word.strip()}'")
        return f"{word.strip()} {got}"


# 10 -----------------------------------------------------------------
class FleetZodiacModule(MicroModule):
    name = "zodiac-book"
    _STARTS = [(1, 20, "Aquarius"), (2, 19, "Pisces"), (3, 21, "Aries"),
               (4, 20, "Taurus"), (5, 21, "Gemini"), (6, 21, "Cancer"),
               (7, 23, "Leo"), (8, 23, "Virgo"), (9, 23, "Libra"),
               (10, 23, "Scorpio"), (11, 22, "Sagittarius"), (12, 22, "Capricorn")]
    def matches(self, low: str) -> bool:
        return "zodiac sign for" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "zodiac sign for ")
        if not payload:
            return None
        md = month_day(payload)
        if not md:
            return "Give me the birthday like 'march 15' and I will name the sign."
        month, day = md
        sign = "Capricorn"  # the wrap-around window: Dec 22 through Jan 19
        for sm, sd, name in self._STARTS:
            if (month, day) >= (sm, sd):
                sign = name
        return f"Born {payload.strip()} - that makes a {sign}."


# 11 -----------------------------------------------------------------
class FleetBirthstoneModule(MicroModule):
    name = "birthstone-book"
    _STONES = {1: "garnet", 2: "amethyst", 3: "aquamarine", 4: "diamond",
               5: "emerald", 6: "pearl", 7: "ruby", 8: "peridot",
               9: "sapphire", 10: "opal", 11: "topaz", 12: "turquoise"}
    def matches(self, low: str) -> bool:
        return "birthstone for" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "birthstone for ")
        if not payload:
            return None
        month = month_only(payload)
        if month is None:
            return "Name a month and I will name its birthstone."
        return f"The birthstone for month {month} is the {self._STONES[month]}."


# 12 -----------------------------------------------------------------
class FleetColorMixModule(MicroModule):
    name = "color-mixing"
    _COLORS = ["red", "blue", "yellow", "green", "white", "black", "orange", "purple", "pink"]
    _MIX = {frozenset(["red", "blue"]): "purple", frozenset(["red", "yellow"]): "orange",
            frozenset(["blue", "yellow"]): "green", frozenset(["red", "green"]): "brown",
            frozenset(["blue", "green"]): "teal", frozenset(["red", "white"]): "pink",
            frozenset(["black", "white"]): "gray", frozenset(["blue", "black"]): "navy"}
    def matches(self, low: str) -> bool:
        return "what do" in low and " and " in low and any(c in low for c in self._COLORS)
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "what do ")
        if not payload or " and " not in payload:
            return None
        a, b = payload.split(" and ", 1)
        a = a.strip()
        b = b.strip(" .?!")
        if b.endswith(" make"):
            b = b[:-5].strip()
        got = self._MIX.get(frozenset([a, b]))
        if not got:
            return honest(f"what {a} and {b} make together")
        return f"{a.title()} and {b} make {got}."


# 13 -----------------------------------------------------------------
class FleetMetaphorModule(MicroModule):
    name = "metaphor-book"
    _META = {"love": "a fire that warms and burns", "time": "a river that only flows one way",
             "life": "a journey with no map", "memory": "an attic that keeps what matters",
             "hope": "a light left on in the window", "anger": "a storm that passes if you let it",
             "learning": "a garden you keep weeding", "trust": "a bridge built one plank at a time"}
    def matches(self, low: str) -> bool:
        return "metaphor for" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        word = after(low, "metaphor for ")
        if not word:
            return None
        got = self._META.get(word.strip(" .?!"))
        if not got:
            return honest(f"a metaphor for '{word.strip()}'")
        return f"{word.strip()} is {got}."


# 14 -----------------------------------------------------------------
class FleetSimileModule(MicroModule):
    name = "simile-book"
    _SIMILE = {"brave": "as brave as a lion", "quiet": "as quiet as a falling leaf",
               "fast": "as fast as a startled hare", "stubborn": "as stubborn as a mule",
               "busy": "as busy as a bee", "calm": "as calm as deep water",
               "bright": "as bright as a struck match", "slow": "as slow as honey in winter"}
    def matches(self, low: str) -> bool:
        return "simile for" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        word = after(low, "simile for ")
        if not word:
            return None
        got = self._SIMILE.get(word.strip(" .?!"))
        if not got:
            return honest(f"a simile for '{word.strip()}'")
        return f"{got}."


# 15 -----------------------------------------------------------------
class FleetMorseModule(MicroModule):
    name = "morse-code"
    _MORSE = {"a": ".-", "b": "-...", "c": "-.-.", "d": "-..", "e": ".", "f": "..-.",
              "g": "--.", "h": "....", "i": "..", "j": ".---", "k": "-.-", "l": ".-..",
              "m": "--", "n": "-.", "o": "---", "p": ".--.", "q": "--.-", "r": ".-.",
              "s": "...", "t": "-", "u": "..-", "v": "...-", "w": ".--", "x": "-..-",
              "y": "-.--", "z": "--..", "0": "-----", "1": ".----", "2": "..---",
              "3": "...--", "4": "....-", "5": ".....", "6": "-....", "7": "--...",
              "8": "---..", "9": "----."}
    def matches(self, low: str) -> bool:
        return "morse" in low and " for " in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, " for ")
        if not payload:
            return None
        word = payload.strip(" .?!\"'")
        if not word or any(ch not in self._MORSE and ch != " " for ch in word):
            return "Morse works for letters A-Z and digits 0-9 - give me one of those."
        coded = " ".join(self._MORSE[ch] for ch in word if ch != " ")
        return f"{word.upper()} in morse is {coded}."


# 16 -----------------------------------------------------------------
class FleetSpellingModule(MicroModule):
    name = "spelling-bee"
    _NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                     "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    def matches(self, low: str) -> bool:
        return low.startswith("spell ") or "spell the word" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        word = after(low, "spell the word ") or after(low, "spell ")
        if not word:
            return None
        word = word.strip(" .?!\"'")
        if not word.isalpha():
            return "Give me a single word and I will spell it letter by letter."
        n = self._NUMBER_WORDS.get(word, len(word))
        return f"{word.title()}: " + "-".join(word) + f" - {n} letters."
