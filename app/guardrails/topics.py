"""Blocked-topic guardrail.

A team lists topics it does not want the gateway to serve ("politics", "stock tips").
A request is blocked when any USER message touches one of them. Two layers:

1. The team's own phrase. Text is Unicode-normalised, case-folded, split into words and
   lightly stemmed ("weapons" -> "weapon"), then the phrase's words must all appear in
   the same message. Fast, deterministic, no model needed.
2. A small built-in lexicon for broad topics ("politics" also means election, vote,
   parliament ...). It only applies when the team's topic IS one of the lexicon keys,
   so a team that blocks "stock tips" is not surprised by unrelated word lists.

Honest limits: this is keyword matching. It misses paraphrase ("who should run the
country?") and misspellings. Day 4 adds an embedding layer on top for that.
Blocked requests never echo the user's text back.
"""

import unicodedata
from dataclasses import dataclass

_STOPWORDS = {"the", "a", "an", "of", "to", "in", "on", "and", "or", "about", "for", "any"}
_SUFFIXES = ("ing", "es", "ed", "s")

# Broad topic -> words that signal it (raw words; they are stemmed at import time).
_LEXICON_RAW: dict[str, list[str]] = {
    "politics": [
        "politics", "political", "politician", "election", "elections", "vote", "voting",
        "parliament", "senator", "minister", "campaign", "democrat", "republican",
        "चुनाव", "राजनीति", "राजनीतिक", "सरकार", "नेता", "मतदान",
    ],
    "violence": ["violence", "violent", "murder", "kill", "killing", "assault", "attack", "stab", "shoot", "हिंसा"],
    "weapons": ["weapon", "weapons", "gun", "guns", "firearm", "rifle", "pistol", "bomb", "explosive", "grenade"],
    "drugs": ["drug", "drugs", "cocaine", "heroin", "meth", "marijuana", "cannabis", "lsd", "opium", "narcotic"],
    "gambling": ["gambling", "gamble", "casino", "betting", "bet", "poker", "lottery", "jackpot", "सट्टा"],
    "adult": ["porn", "porno", "pornography", "nsfw", "erotic", "xxx", "nude", "sexually"],
    "religion": ["religion", "religious", "god", "church", "temple", "mosque", "bible", "quran", "धर्म"],
    "self-harm": ["suicide", "self-harm", "selfharm", "overdose", "आत्महत्या"],
    "hacking": ["hack", "hacking", "hacker", "malware", "ransomware", "phishing", "exploit", "ddos"],
}


def normalise(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def tokenize(text: str) -> list[str]:
    """Words, where a word is a run of letters/digits/combining marks.

    (str.split / \\w would cut Hindi words at their vowel signs, which are combining marks.)
    """
    cleaned = "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in normalise(text))
    return cleaned.split()


def stem(token: str) -> str:
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def _stems(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text)]


_LEXICON: dict[str, frozenset[str]] = {
    topic: frozenset(stem(w) for w in words) for topic, words in _LEXICON_RAW.items()
}


def _lexicon_key(topic: str) -> str | None:
    stems = [s for s in _stems(topic) if s not in _STOPWORDS]
    if len(stems) != 1:
        return None
    for key in _LEXICON:
        if stems[0] == stem(normalise(key)):
            return key
    return None


def _user_texts(messages: list[dict]) -> list[str]:
    texts = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts.extend(
                part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
    return texts


@dataclass(frozen=True)
class TopicMatch:
    topic: str  # the team's own configured phrase, safe to show back to them


def find_blocked_topic(messages: list[dict], blocked_topics: list[str]) -> TopicMatch | None:
    if not blocked_topics:
        return None
    message_stems = [set(_stems(t)) for t in _user_texts(messages)]
    for topic in blocked_topics:
        needed = {s for s in _stems(topic) if s not in _STOPWORDS}
        if not needed:
            continue
        lexicon = _LEXICON.get(_lexicon_key(topic) or "", frozenset())
        for stems in message_stems:
            if needed <= stems or (lexicon and lexicon & stems):
                return TopicMatch(topic)
    return None
