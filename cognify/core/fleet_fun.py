"""ROUND 22 — fleet modules 39-50: stateful companions (notes, list,
pronouns, riddles, number guess, nicknames) and fun with a deterministic
rotation instead of a random source, so every reply is reproducible."""

from __future__ import annotations

import re
from typing import Any, List, Optional

from .fleet_base import MicroModule, after, count_word, honest, rotate


# 39 -----------------------------------------------------------------
class FleetNotesModule(MicroModule):
    name = "note-keeper"
    def matches(self, low: str) -> bool:
        return "note to self" in low or "my notes" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        if "note to self" in low:
            payload = after(low, "note to self:") or after(low, "note to self ")
            if not payload:
                return "Add a colon - 'note to self: buy milk' - and I will keep it."
            notes = mind._fleet_state.setdefault("notes", [])
            notes.append(payload.strip(" .?!"))
            return f"Noted - that is {len(notes)} note(s) on file."
        notes = mind._fleet_state.get("notes", [])
        if not notes:
            return "Your note list is empty - try 'note to self: buy milk'."
        shown = "; ".join(f"{i + 1}) {n}" for i, n in enumerate(notes))
        return f"Your notes: {shown}."


# 40 -----------------------------------------------------------------
class FleetListModule(MicroModule):
    name = "list-book"
    def matches(self, low: str) -> bool:
        return "my list" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        items = mind._fleet_state.setdefault("list", [])
        if "add" in low and " to my list" in low:
            payload = after(low, "add ")
            if not payload:
                return None
            item = payload.split(" to my list")[0].strip(" .?!")
            if not item:
                return None
            items.append(item)
            return f"Added {item} - {len(items)} item(s) on your list."
        if "remove" in low and " from my list" in low:
            payload = after(low, "remove ")
            if not payload:
                return None
            item = payload.split(" from my list")[0].strip(" .?!")
            if item in items:
                items.remove(item)
                return f"Removed {item} - {len(items)} left."
            return f"{item} was not on your list."
        if "clear" in low:
            mind._fleet_state["list"] = []
            return "List cleared."
        if "show" in low or "what is on" in low or "what's on" in low:
            if not items:
                return "Your list is empty - add something with 'add milk to my list'."
            return "Your list: " + ", ".join(items) + "."
        return None


# 41 -----------------------------------------------------------------
class FleetPronounModule(MicroModule):
    name = "pronoun-book"
    def matches(self, low: str) -> bool:
        return "pronouns" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        if "my pronouns are" in low or "use the pronouns" in low:
            marker = "my pronouns are " if "my pronouns are " in low else "use the pronouns "
            payload = after(low, marker)
            if not payload:
                return None
            pronouns = payload.strip(" .?!")
            mind._fleet_state["pronouns"] = pronouns
            return f"Got it - I will use {pronouns} for you."
        if "what are my pronouns" in low or "which pronouns" in low:
            pronouns = mind._fleet_state.get("pronouns")
            if not pronouns:
                return ("I don't know your pronouns yet - tell me with "
                        "'my pronouns are they/them'.")
            return f"You use {pronouns}."
        return None


# 42 -----------------------------------------------------------------
class FleetRiddleModule(MicroModule):
    name = "riddle-book"
    _RIDDLES = [("What has keys but can't open locks?", "A piano"),
                ("What gets wetter the more it dries?", "A towel"),
                ("What has a head and a tail but no body?", "A coin"),
                ("What has hands but cannot clap?", "A clock"),
                ("What goes up but never comes down?", "Your age")]
    def matches(self, low: str) -> bool:
        return "riddle" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        pending = mind._fleet_state.get("riddle")
        if "answer" in low or "give up" in low or "i give up" in low:
            if not pending:
                return "No riddle in play yet - ask me for one."
            mind._fleet_state["riddle"] = None
            return f"{pending[1]} - that is the answer to '{pending[0]}'"
        if "tell me a riddle" in low or "another riddle" in low or low.strip() == "riddle":
            riddle = rotate(mind, "riddle#i", [r[0] for r in self._RIDDLES])
            answer = next(a for q, a in self._RIDDLES if q == riddle)
            mind._fleet_state["riddle"] = (riddle, answer)
            return f"{riddle} ... say 'answer' when you give up."
        if pending and "?" in low:
            guess = low.strip(" .?!")
            if guess.lower() == pending[1].lower():
                mind._fleet_state["riddle"] = None
                return f"{pending[1]} - exactly right!"
            return "Not it - say 'answer' if you want the solution."
        return None


# 43 -----------------------------------------------------------------
class FleetNumberGuessModule(MicroModule):
    name = "number-guess"
    _TARGETS = [42, 17, 81, 7, 96, 33]
    def matches(self, low: str) -> bool:
        if "number guess" in low or "guessing game" in low or "give up" in low:
            return True
        # Any small number is a candidate guess — morphology may have
        # rewritten "is it 42" into "is guess 42", so stay broad; the
        # reply passes turns on when no round is in play.
        return bool(re.findall(r"\b\d{1,3}\b", low))
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        state = mind._fleet_state.get("guess")
        if "number guess" in low or "guessing game" in low:
            if "rules" in low or "how" in low:
                return ("I think of a number from 1 to 100; you guess, "
                        "I say higher or lower. Say 'give up' to stop.")
            target = self._TARGETS[mind._fleet_state.get("guess#i", 0) % len(self._TARGETS)]
            mind._fleet_state["guess#i"] = mind._fleet_state.get("guess#i", 0) + 1
            mind._fleet_state["guess"] = {"target": target, "tries": 0}
            return f"I thought of a number between 1 and 100 - take a guess!"
        if not state:
            return None  # a bare number with no round in play — pass it on
        if "give up" in low:
            mind._fleet_state["guess"] = None
            return f"It was {state['target']} - better luck next round."
        nums = re.findall(r"\d{1,3}", low)
        if not nums:
            return None
        state["tries"] += 1
        n = int(nums[-1])
        if n == state["target"]:
            mind._fleet_state["guess"] = None
            return f"{n} - got it, in {state['tries']} guess(es)!"
        if n < state["target"]:
            return f"{n} is too low - go higher."
        return f"{n} is too high - come down."


# 44 -----------------------------------------------------------------
class FleetNicknameModule(MicroModule):
    name = "nickname-forge"
    _NICKNAMES = {"alexandra": "Lexi", "benjamin": "Benji", "elizabeth": "Liz",
                  "frederick": "Freddie", "katherine": "Kate", "william": "Will",
                  "theodore": "Theo", "penelope": "Penny"}
    def matches(self, low: str) -> bool:
        return "nickname for" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        name = after(low, "nickname for ")
        if not name:
            return None
        name = name.strip(" .?!").capitalize()
        got = self._NICKNAMES.get(name.lower())
        if got:
            return f"{name}? Friends call them {got}."
        if len(name) >= 4:
            return f"{name}? How about {name[:3]}ie."
        return honest(f"a nickname for '{name}'")


# 45 -----------------------------------------------------------------
class FleetJokeModule(MicroModule):
    name = "joke-book"
    _JOKES = ["Why did the scarecrow win an award? He was outstanding in his field.",
              "Why don't skeletons fight each other? They don't have the guts.",
              "What do you call a bear with no teeth? A gummy bear.",
              "Why did the bicycle fall over? It was two-tired.",
              "What do you call cheese that isn't yours? Nacho cheese.",
              "Why can't your nose be 12 inches long? Then it would be a foot."]
    def matches(self, low: str) -> bool:
        return "joke" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        return rotate(mind, "joke#i", self._JOKES)


# 46 -----------------------------------------------------------------
class FleetPunModule(MicroModule):
    name = "pun-book"
    _PUNS = {"time": "Clocks are too wound up to relax - they really need to unwind.",
             "fish": "Fish are the best listeners - they never close their mouths.",
             "bread": "Bread bakers rise to every occasion, they knead the work.",
             "cats": "Cats refuse to deal with mice - they consider it beneath them.",
             "coffee": "Coffee has a latte problems but it keeps things brewing.",
             "space": "Space is not so far out after all - it has its own atmosphere."}
    def matches(self, low: str) -> bool:
        return "pun about" in low or low.strip() == "make a pun"
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        topic = after(low, "pun about ")
        if not topic:
            return rotate(mind, "pun#i", list(self._PUNS.values()))
        got = self._PUNS.get(topic.strip(" .?!"))
        if not got:
            return honest(f"a pun about '{topic.strip()}'")
        return got


# 47 -----------------------------------------------------------------
class FleetMagic8Module(MicroModule):
    name = "magic-8ball"
    _ANSWERS = ["It is certain.", "Signs point to yes.", "Reply hazy - ask again.",
                "Don't count on it.", "Absolutely.", "Ask again later.",
                "My sources say no.", "Outlook good."]
    def matches(self, low: str) -> bool:
        return "magic 8" in low or "8 ball" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        return "The 8 ball says: " + rotate(mind, "8ball#i", self._ANSWERS)


# 48 -----------------------------------------------------------------
class FleetDiceModule(MicroModule):
    name = "dice-roller"
    _SEQUENCE = [5, 2, 6, 1, 4, 3]
    def matches(self, low: str) -> bool:
        return "roll" in low and "dice" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "roll ")
        count = 1
        if payload:
            first = payload.split()[0]
            n = count_word(first) if not first.isdigit() else int(first)
            if n:
                count = n
        rolls = [self._SEQUENCE[(mind._fleet_state.get("dice#i", 0) + i) % len(self._SEQUENCE)]
                 for i in range(count)]
        mind._fleet_state["dice#i"] = mind._fleet_state.get("dice#i", 0) + count
        if count == 1:
            return f"I rolled a {rolls[0]}."
        return f"{count} dice: {', '.join(str(r) for r in rolls)} - total {sum(rolls)}."


# 49 -----------------------------------------------------------------
class FleetCoinModule(MicroModule):
    name = "coin-flipper"
    _FLIPS = ["heads", "tails"]
    def matches(self, low: str) -> bool:
        return "flip" in low and "coin" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        payload = after(low, "flip ")
        count = 1
        if payload and payload.split()[0].isdigit():
            count = min(10, int(payload.split()[0]))
        flips = [self._FLIPS[(mind._fleet_state.get("coin#i", 0) + i) % 2] for i in range(count)]
        mind._fleet_state["coin#i"] = mind._fleet_state.get("coin#i", 0) + count
        if count == 1:
            return f"It landed {flips[0]}."
        heads = flips.count("heads")
        return f"{count} flips: {heads} heads, {count - heads} tails."


# 50 -----------------------------------------------------------------
class FleetRpsModule(MicroModule):
    name = "rock-paper-scissors"
    _OPPONENT = ["paper", "scissors", "rock", "paper", "rock", "scissors"]
    def matches(self, low: str) -> bool:
        return "rock paper scissors" in low
    def reply(self, text: str, mind: Any) -> Optional[str]:
        low = (text or "").lower()
        mine = rotate(mind, "rps#i", self._OPPONENT)
        payload = low.split("rock paper scissors")[-1].strip(" .?!").split()
        if not payload:
            return ("Rock, paper or scissors? Say 'rock paper scissors rock' "
                    "and I will play my hand.")
        theirs = payload[0]
        if theirs not in ("rock", "paper", "scissors"):
            return "That hand does not exist - rock, paper or scissors?"
        if mine == theirs:
            return f"I played {mine} too - a draw!"
        beats = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
        if beats[mine] == theirs:
            return f"I played {mine} - {mine} beats {theirs}, I win this one!"
        return f"I played {mine} - {theirs} beats {mine}, that round is yours."

