"""Round 16 — quick math and feedback loops (python mirror of the C#
Core/QuickMath.cs; see FEATURES2.md).

FEATURE 65 number-word comprehension, 75 unit conversion, 76 percentage
math, 77 date math, 100 self-checked arithmetic, 85 joke feedback loop.
"""

from __future__ import annotations

import datetime as _dt
import re

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}


# ---- FEATURE 65: number words ------------------------------------------------

def try_number_word(word: str):
    """Return int or None. "twenty-two" → 22, "two hundred five" → 205."""
    if not word or not word.strip():
        return None
    flat = word.lower().replace("-", " ")
    result = 0
    any_part = False
    for part in flat.split():
        if part == "hundred":
            result = max(1, result) * 100
            any_part = True
            continue
        if part not in _NUMBER_WORDS:
            return None
        result += _NUMBER_WORDS[part]
        any_part = True
    return result if any_part else None


# ---- FEATURE 75: unit conversion ----------------------------------------------

_UNIT_NAMES = {
    "km": "kilometers", "mi": "miles", "kg": "kilograms", "lb": "pounds",
    "m": "meters", "ft": "feet", "c": "°C", "f": "°F",
}


def _norm_unit(u: str) -> str:
    flat = u.strip().strip("°").strip().lower()
    for canon, names in {
        "km": ("km", "kilometer", "kilometers"),
        "mi": ("mi", "mile", "miles"),
        "kg": ("kg", "kilogram", "kilograms"),
        "lb": ("lb", "lbs", "pound", "pounds"),
        "m": ("m", "meter", "meters"),
        "ft": ("ft", "foot", "feet"),
        "c": ("c", "celsius"),
        "f": ("f", "fahrenheit"),
    }.items():
        if flat in names:
            return canon
    return ""


_CONVERT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(km|kilometers?|miles?|mi|kg|kilograms?|pounds?|lbs?|"
    r"meters?|feet|foot|ft|°?\s*c(?:elsius)?|°?\s*f(?:ahrenheit)?)\s+"
    r"(?:to|in|into)\s+(km|miles?|mi|kg|kilograms?|pounds?|lbs?|meters?|"
    r"feet|foot|ft|°?\s*c(?:elsius)?|°?\s*f(?:ahrenheit)?)\b", re.I)


def try_convert(text: str):
    """Return a sentence or None ("5 km to miles", "100 f to c")."""
    m = _CONVERT_RE.search(text)
    if not m:
        return None
    v = float(m.group(1))
    src, dst = _norm_unit(m.group(2)), _norm_unit(m.group(3))
    table = {
        ("km", "mi"): (v * 0.621371, "miles"), ("mi", "km"): (v * 1.609344, "kilometers"),
        ("kg", "lb"): (v * 2.20462, "pounds"), ("lb", "kg"): (v / 2.20462, "kilograms"),
        ("m", "ft"): (v * 3.28084, "feet"), ("ft", "m"): (v / 3.28084, "meters"),
        ("c", "f"): (v * 1.8 + 32, "°F"), ("f", "c"): ((v - 32) / 1.8, "°C"),
    }
    if (src, dst) not in table:
        return None
    outv, outunit = table[(src, dst)]
    return (f"{v} {_UNIT_NAMES[src]} is about {round(outv, 2)} {outunit}.")


# ---- FEATURE 76: percentages ----------------------------------------------------

_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", re.I)


def try_percent(text: str):
    m = _PERCENT_RE.search(text)
    if not m:
        return None
    p, whole = float(m.group(1)), float(m.group(2))
    return f"{p}% of {whole} is {round(p / 100.0 * whole, 4)}."


# ---- FEATURE 77: date math ---------------------------------------------------------

_DATE_RE = re.compile(r"days?\s+(until|till|since|from)\s+(\d{4}-\d{2}-\d{2})", re.I)


def try_date_math(text: str, today: _dt.date):
    m = _DATE_RE.search(text)
    if not m:
        return None
    try:
        target = _dt.date.fromisoformat(m.group(2))
    except ValueError:
        return None
    days = (target - today).days
    since = m.group(1).lower() in ("since", "from")
    if since:
        return f"That was {abs(days)} day(s) ago ({m.group(2)})."
    return f"That's {days} day(s) from now ({m.group(2)})."


# ---- FEATURE 100: self-checked arithmetic --------------------------------------------

_ARITH_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*([+\-*x/]|plus|minus|times|multiplied by|divided by)\s*"
    r"(-?\d+(?:\.\d+)?)", re.I)


def try_arithmetic(text: str):
    """Compute twice (float and decimal) before speaking; None on mismatch."""
    m = _ARITH_RE.search(text)
    if not m:
        return None
    a, op, b = float(m.group(1)), m.group(2).lower(), float(m.group(3))
    if op in ("+", "plus"):
        val, sym = a + b, "+"
    elif op in ("-", "minus"):
        val, sym = a - b, "-"
    elif op in ("*", "x", "times", "multiplied by"):
        val, sym = a * b, "×"
    elif op in ("/", "divided by"):
        if b == 0:
            return "Division by zero is undefined."
        val, sym = a / b, "/"
    else:
        return None
    if op not in ("/", "divided by"):
        from decimal import Decimal
        da, db = Decimal(m.group(1)), Decimal(m.group(3))
        if op in ("+", "plus"):
            dv = da + db
        elif op in ("-", "minus"):
            dv = da - db
        else:
            dv = da * db
        if abs(float(dv) - val) > 1e-9:
            return None  # self-check failed
    shown = (str(int(val)) if val == int(val) else str(round(val, 4)))
    return f"{m.group(1)} {sym} {m.group(3)} = {shown} (checked twice)."


# ---- FEATURE 85: joke feedback ---------------------------------------------------------

def is_joke_laughter(text: str) -> bool:
    flat = text.lower()
    return any(k in flat for k in ("haha", "lol", "good one", "made me laugh",
                                   "was funny", "so funny"))


def is_joke_groan(text: str) -> bool:
    flat = text.lower()
    return any(k in flat for k in ("not funny", "bad joke", "meh"))
