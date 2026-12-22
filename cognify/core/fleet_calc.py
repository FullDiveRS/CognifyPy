"""ROUND 22 — fleet modules 17-38: text transforms (leetspeak, pig
latin, backwards, acronyms, counts, palindromes, plurals, shout,
whisper, reading time), numbers (roman, binary, primes, gcd/lcm,
percent, tip, split) and dates (age, weekday, days between, today).
Every answer is computed, never guessed."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, List, Optional

from .fleet_base import MicroModule, after, count_word, fmt2, number, rotate

_ROMAN_VALUES = [("M", 1000), ("CM", 900), ("D", 500), ("CD", 400), ("C", 100),
                 ("XC", 90), ("L", 50), ("XL", 40), ("X", 10), ("IX", 9),
                 ("V", 5), ("IV", 4), ("I", 1)]
_ROMAN_INDEX = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def to_roman(n: int) -> str:
    out: List[str] = []
    for symbol, value in _ROMAN_VALUES:
        while n >= value:
            out.append(symbol)
            n -= value
    return "".join(out)


def from_roman(text: str) -> Optional[int]:
    total, prev = 0, 0
    for ch in reversed(text.strip().upper()):
        v = _ROMAN_INDEX.get(ch)
        if v is None:
            return None
        total += v if v >= prev else -v
        prev = max(prev, v)
    return total or None


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def prime_factors(n: int) -> List[int]:
    out: List[int] = []
    rest, f = n, 2
    while f * f <= rest:
        while rest % f == 0:
            out.append(f)
            rest //= f
        f += 1 if f == 2 else 2
    if rest > 1:
        out.append(rest)
    return out


def gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


_LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"})

_IRREGULAR = {"child": "children", "person": "people", "foot": "feet",
              "tooth": "teeth", "mouse": "mice", "goose": "geese", "leaf": "leaves"}

_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def parse_date(text: str) -> Optional[date]:
    try:
        return datetime.strptime(text.strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


# 17 -----------------------------------------------------------------
class FleetLeetModule(MicroModule):
    name = "leetspeak"
    def matches(self, low: str) -> bool:
        return "in leetspeak" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "say ") or after(low, "leetspeak for ")
        if not payload:
            return None
        word = payload.rsplit(" in leetspeak", 1)[0].strip(" .?!")
        if not word.isalpha():
            return "Leetspeak works on plain words - letters only."
        return f"{word} in leetspeak: {word.translate(_LEET)}"


# 18 -----------------------------------------------------------------
class FleetPigLatinModule(MicroModule):
    name = "pig-latin"
    def matches(self, low: str) -> bool:
        return "pig latin" in low and " for " in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        marker = "pig latin for "
        payload = after(low, marker)
        if not payload:
            return None
        out = []
        for word in payload.strip(" .?!").split():
            if not word.isalpha():
                out.append(word)
                continue
            if word[0] in "aeiou":
                out.append(word + "way")
            else:
                cluster = 0
                while cluster < len(word) and word[cluster] not in "aeiou":
                    cluster += 1
                out.append(word[cluster:] + word[:cluster] + "ay")
        return "Pig latin: " + " ".join(out)


# 19 -----------------------------------------------------------------
class FleetBackwardsModule(MicroModule):
    name = "backwards"
    def matches(self, low: str) -> bool:
        return "backwards" in low and ("say " in low or "spell " in low)
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "say ") or after(low, "spell ")
        if not payload:
            return None
        word = payload.split(" backwards")[0].strip(" .?!")
        if not word:
            return None
        return f"{word} backwards is {word[::-1]}."


# 20 -----------------------------------------------------------------
class FleetAcronymizeModule(MicroModule):
    name = "acronym-maker"
    def matches(self, low: str) -> bool:
        return ("acronym for" in low or "make an acronym" in low) and "stand for" not in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "acronym for ") or after(low, "make an acronym of ")
        if not payload:
            return None
        words = [w for w in payload.strip(" .?!").split() if w.isalpha()]
        if len(words) < 2:
            return "Give me a phrase of two or more words and I will build the acronym."
        return f"The acronym for that phrase is {''.join(w[0].upper() for w in words)}."


# 21 -----------------------------------------------------------------
class FleetLetterCountModule(MicroModule):
    name = "letter-counter"
    def matches(self, low: str) -> bool:
        return "how many letters in" in low or "how many letters are in" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "how many letters are in ") or after(low, "how many letters in ")
        if not payload:
            return None
        word = payload.strip(" .?!")
        letters = sum(1 for ch in word if ch.isalpha())
        return f"'{word}' has {letters} letters."


# 22 -----------------------------------------------------------------
class FleetWordCountModule(MicroModule):
    name = "word-counter"
    def matches(self, low: str) -> bool:
        return "how many words in" in low or "how many words are in" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "how many words are in ") or after(low, "how many words in ")
        if not payload:
            return None
        count = len(payload.strip(" .?!").split())
        return f"That is {count} word{'s' if count != 1 else ''}."


# 23 -----------------------------------------------------------------
class FleetPalindromeModule(MicroModule):
    name = "palindrome-check"
    def matches(self, low: str) -> bool:
        return "palindrome" in low and "is " in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "is ")
        if not payload or " a palindrome" not in payload:
            return None
        word = payload.split(" a palindrome")[0].strip(" .?!")
        if not word:
            return None
        flat = "".join(ch for ch in word.lower() if ch.isalpha())
        verdict = "yes" if flat == flat[::-1] and flat else "not"
        return f"'{word}' is {verdict} a palindrome - {word} reversed reads {''.join(reversed(flat))}."


# 24 -----------------------------------------------------------------
class FleetPluralizeModule(MicroModule):
    name = "pluralizer"
    def matches(self, low: str) -> bool:
        return "plural of" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        word = after(low, "plural of ")
        if not word:
            return None
        word = word.strip(" .?!").lower()
        if word in _IRREGULAR:
            return f"The plural of {word} is {_IRREGULAR[word]}."
        if word.endswith(("s", "x", "z", "ch", "sh")):
            plural = word + "es"
        elif word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
            plural = word[:-1] + "ies"
        else:
            plural = word + "s"
        return f"The plural of {word} is {plural}."


# 25 -----------------------------------------------------------------
class FleetShoutModule(MicroModule):
    name = "shouter"
    def matches(self, low: str) -> bool:
        return low.startswith("shout ") or "shout this:" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "shout this:") or after(low, "shout ")
        if not payload:
            return None
        return payload.strip().upper() + "!"


# 26 -----------------------------------------------------------------
class FleetWhisperModule(MicroModule):
    name = "whisperer"
    def matches(self, low: str) -> bool:
        return low.startswith("whisper ") or "whisper this:" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "whisper this:") or after(low, "whisper ")
        if not payload:
            return None
        return "... " + payload.strip().lower() + "."


# 27 -----------------------------------------------------------------
class FleetReadingTimeModule(MicroModule):
    name = "reading-time"
    def matches(self, low: str) -> bool:
        return "reading time for" in low or "how long to read" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "reading time for ") or after(low, "how long to read ")
        if not payload:
            return None
        words = len(payload.split())
        minutes = max(1, round(words / 200))
        return f"{words} words - about {minutes} minute{'s' if minutes != 1 else ''} at reading speed."


# 28 -----------------------------------------------------------------
class FleetRomanModule(MicroModule):
    name = "roman-numerals"
    def matches(self, low: str) -> bool:
        return "roman numeral" in low or (" in numbers" in low and "what is" in low)
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "roman numeral for ")
        if payload:
            n = number(payload.strip(" .?!"))
            if n is not None and 0 < n < 4000 and float(n).is_integer():
                return f"{int(n)} is {to_roman(int(n))} in roman numerals."
            return "Roman numerals work from 1 to 3999 here."
        payload = after(low, "what is ")
        if payload and " in numbers" in payload:
            roman = payload.split(" in numbers")[0].strip(" .?!")
            value = from_roman(roman)
            if value is not None:
                return f"{roman.upper()} is {value} in numbers."
        return None


# 29 -----------------------------------------------------------------
class FleetBinaryModule(MicroModule):
    name = "binary"
    def matches(self, low: str) -> bool:
        return "binary" in low or (" in decimal" in low and "what is" in low)
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "binary for ") or after(low, "binary of ")
        if payload:
            n = number(payload.strip(" .?!"))
            if n is not None and 0 <= n < 2 ** 31 and float(n).is_integer():
                return f"{int(n)} in binary is {bin(int(n))[2:]}."
        payload = after(low, "what is ")
        if payload and " in decimal" in payload:
            bits = payload.split(" in decimal")[0].strip(" .?!")
            if bits and set(bits) <= {"0", "1"}:
                return f"{bits} in decimal is {int(bits, 2)}."
        return None


# 30 -----------------------------------------------------------------
class FleetPrimeModule(MicroModule):
    name = "prime-check"
    def matches(self, low: str) -> bool:
        if "prime" not in low:
            return False
        return any(number(t.strip(" .?!")) is not None for t in low.replace("?", "").split())
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        if "factors of" in low:
            n = number(after(low, "factors of ").strip(" .?!") if after(low, "factors of ") else "")
            if n is None or not float(n).is_integer() or n < 2:
                return "Give me a whole number of 2 or more and I will factor it."
            parts = prime_factors(int(n))
            shown = " × ".join(str(p) for p in parts)
            return f"{int(n)} = {shown}" + (" (prime)" if len(parts) == 1 else "")
        tokens = [number(t.strip(" .?!")) for t in low.replace("?", "").split()]
        tokens = [t for t in tokens if t is not None and float(t).is_integer()]
        if not tokens:
            return None
        value = int(tokens[-1])
        return f"{value} is{' ' if is_prime(value) else ' not '}a prime number."


# 31 -----------------------------------------------------------------
class FleetGcdLcmModule(MicroModule):
    name = "gcd-lcm"
    def matches(self, low: str) -> bool:
        return ("gcd of" in low or "lcm of" in low) and " and " in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        marker = "gcd of " if "gcd of " in low else "lcm of "
        payload = after(low, marker)
        if not payload or " and " not in payload:
            return None
        a, b = payload.split(" and ", 1)
        a, b = number(a.strip()), number(b.strip(" .?!"))
        if a is None or b is None or not (float(a).is_integer() and float(b).is_integer()):
            return "Give me two whole numbers."
        a, b = int(a), int(b)
        g = gcd(a, b)
        if marker.startswith("gcd"):
            return f"The greatest common divisor of {a} and {b} is {g}."
        lcm = abs(a * b) // g if g else 0
        return f"The least common multiple of {a} and {b} is {lcm}."


# 32 -----------------------------------------------------------------
class FleetPercentModule(MicroModule):
    name = "percent-of"
    def matches(self, low: str) -> bool:
        return "what percent of" in low and " is " in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "what percent of ")
        if not payload or " is " not in payload:
            return None
        total, part = payload.split(" is ", 1)
        total, part = number(total.strip()), number(part.strip(" .?!"))
        if not total or part is None or total == 0:
            return "Give me two numbers, like 'what percent of 120 is 30'."
        return f"{fmt2(part)} is {fmt2(part / total * 100).rstrip('0').rstrip('.')}% of {fmt2(total)}."


# 33 -----------------------------------------------------------------
class FleetTipModule(MicroModule):
    name = "tip-calc"
    def matches(self, low: str) -> bool:
        return "tip" in low and "percent" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        on = after(low, "tip on a ") or after(low, "tip on ") or ""
        first = on.split()[0] if on.split() else ""
        bill = number(first.strip(" .?!"))
        pct = None
        if " percent" in low:
            before = low.split(" percent")[0].split()
            pct = number(before[-1]) if before else None
        if bill is None or pct is None:
            return "Try 'tip on a 40 dollar bill at 15 percent'."
        tip = bill * pct / 100.0
        return f"On {fmt2(bill)}, a {int(pct) if float(pct).is_integer() else pct}% tip is {fmt2(tip)} - total {fmt2(bill + tip)}."


# 34 -----------------------------------------------------------------
class FleetSplitModule(MicroModule):
    name = "split-bill"
    def matches(self, low: str) -> bool:
        return "split" in low and " between " in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "split ")
        if not payload or " between " not in payload:
            return None
        total, people_part = payload.split(" between ", 1)
        total = number(total.strip().split()[0]) if total.strip() else None
        people = None
        for tok in people_part.replace("?", "").replace(",", " ").split():
            people = count_word(tok.strip(" .?!"))
            if people:
                break
        if total is None or not people:
            return "Try 'split 90 dollars between 4 people'."
        each = total / people
        return f"{fmt2(total)} between {people} is {fmt2(each)} each."


# 35 -----------------------------------------------------------------
class FleetAgeModule(MicroModule):
    name = "age-from-year"
    def matches(self, low: str) -> bool:
        return "born in" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "born in ")
        if not payload:
            return None
        year = number(payload.strip(" .?!").split()[-1])
        if year is None or not 1900 <= year <= 2100:
            return None
        now = datetime.utcnow().year
        age = now - int(year)
        return f"Born in {int(year)} - that turns {age} in {now}."


# 36 -----------------------------------------------------------------
class FleetWeekdayModule(MicroModule):
    name = "weekday-of"
    def matches(self, low: str) -> bool:
        return "weekday" in low or "what day of the week" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        day = next((parse_date(tok.strip(" .?!")) for tok in low.replace("?", "").split()
                    if parse_date(tok.strip(" .?!"))), None)
        if day is None:
            return "Give me a date like 2024-01-01 and I will name the weekday."
        return f"{day.isoformat()} was a {_WEEKDAYS[day.weekday()]}."


# 37 -----------------------------------------------------------------
class FleetDaysBetweenModule(MicroModule):
    name = "days-between"
    def matches(self, low: str) -> bool:
        return "days between" in low and " and " in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        dates = [parse_date(tok.strip(" .?!")) for tok in low.split()
                 if parse_date(tok.strip(" .?!"))]
        if len(dates) < 2:
            return "Give me two dates, like 'days between 2024-01-01 and 2024-03-01'."
        span = abs((dates[1] - dates[0]).days)
        return f"That is {span} days from {dates[0].isoformat()} to {dates[1].isoformat()}."


# 38 -----------------------------------------------------------------
class FleetTodayModule(MicroModule):
    name = "date-today"
    def matches(self, low: str) -> bool:
        return "date today" in low or "today's date" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        today = mind._clock().date() if hasattr(mind, "_clock") else date.today()
        return f"Today is {today.isoformat()} (a {_WEEKDAYS[today.weekday()]})."
