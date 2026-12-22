"""ROUND 22 — the fleet aggregator: fifty micro-modules in one registry.
MindBuilder's with_* methods instantiate these; the mind's band consults
them in order as a last resort. See fleet_base.py for the contract and
FEATURES3.md for the catalog."""

from __future__ import annotations

from .fleet_base import MicroModule, after, honest, rotate  # noqa: F401
from .fleet_text import (FleetAcronymMeaningModule, FleetBirthstoneModule,
                         FleetCapitalCityModule, FleetColorMixModule,
                         FleetEmojiModule, FleetLanguageModule,
                         FleetMetaphorModule, FleetMorseModule,
                         FleetOppositeModule, FleetRhymeModule,
                         FleetSimileModule, FleetSpellingModule,
                         FleetSynonymModule, FleetTranslateModule,
                         FleetZodiacModule, FleetCurrencyModule)
from .fleet_calc import (FleetAcronymizeModule, FleetAgeModule,
                         FleetBackwardsModule, FleetBinaryModule,
                         FleetDaysBetweenModule,
                         FleetGcdLcmModule, FleetLeetModule,
                         FleetLetterCountModule, FleetPigLatinModule,
                         FleetPluralizeModule, FleetPrimeModule,
                         FleetPercentModule, FleetReadingTimeModule,
                         FleetRomanModule, FleetShoutModule,
                         FleetSplitModule, FleetTipModule,
                         FleetTodayModule, FleetWeekdayModule,
                         FleetWhisperModule, FleetWordCountModule,
                         FleetPalindromeModule)
from .fleet_fun import (FleetCoinModule, FleetDiceModule, FleetJokeModule,
                        FleetListModule, FleetMagic8Module,
                        FleetNicknameModule, FleetNotesModule,
                        FleetNumberGuessModule, FleetPronounModule,
                        FleetPunModule, FleetRiddleModule,
                        FleetRpsModule)

FLEET_ALL = [
    FleetRhymeModule, FleetOppositeModule, FleetSynonymModule,
    FleetTranslateModule, FleetAcronymMeaningModule, FleetCapitalCityModule,
    FleetCurrencyModule, FleetLanguageModule, FleetEmojiModule,
    FleetZodiacModule, FleetBirthstoneModule, FleetColorMixModule,
    FleetMetaphorModule, FleetSimileModule, FleetMorseModule,
    FleetSpellingModule,
    FleetLeetModule, FleetPigLatinModule, FleetBackwardsModule,
    FleetAcronymizeModule, FleetLetterCountModule, FleetWordCountModule,
    FleetPalindromeModule, FleetPluralizeModule, FleetShoutModule,
    FleetWhisperModule, FleetReadingTimeModule, FleetRomanModule,
    FleetBinaryModule, FleetPrimeModule, FleetGcdLcmModule,
    FleetPercentModule, FleetTipModule, FleetSplitModule,
    FleetAgeModule, FleetWeekdayModule, FleetDaysBetweenModule,
    FleetTodayModule,
    FleetNotesModule, FleetListModule, FleetPronounModule,
    FleetRiddleModule, FleetNumberGuessModule, FleetNicknameModule,
    FleetJokeModule, FleetPunModule, FleetMagic8Module,
    FleetDiceModule, FleetCoinModule, FleetRpsModule,
]

assert len(FLEET_ALL) == 50, f"the fleet must be exactly 50, got {len(FLEET_ALL)}"


def fleet_catalog() -> list:
    """Names of all fifty fleet modules, in registry order."""
    return [c.name for c in FLEET_ALL]
