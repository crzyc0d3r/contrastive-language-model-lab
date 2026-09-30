"""Synthetic data for the three-stage curriculum.

The reference model is pre-trained on tens of millions of Q&A pairs,
mid-trained on synthetic hard negatives and post-trained on agent
trajectories. This module generates tiny, fully reproducible stand-ins for
each stage so the whole curriculum runs in seconds on a CPU:

* Stage 1 - ``qa_pairs``: question -> answer from a small knowledge base,
  asked through several phrasings. In-batch negatives only.
* Stage 2 - ``qa_with_hard_negatives``: the same questions, each paired with
  plausible wrong answers of the same type (other capitals, other symbols).
* Stage 3 - agent steps: tool routing (``tool_steps``) and T-Rex runner game
  steps (see ``dino.py``).

Every generator splits train/test so evaluation uses unseen phrasings (stage
1-2) or unseen slot values (tool routing).
"""
from __future__ import annotations

import random

KB = {
    "capital": {
        "France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Spain": "Madrid", "Germany": "Berlin",
        "Canada": "Ottawa", "Egypt": "Cairo", "Kenya": "Nairobi", "Peru": "Lima", "Norway": "Oslo",
        "Poland": "Warsaw", "Greece": "Athens", "Chile": "Santiago", "Cuba": "Havana", "Iran": "Tehran",
        "Ireland": "Dublin", "Portugal": "Lisbon", "Austria": "Vienna", "Thailand": "Bangkok",
        "Argentina": "Buenos Aires", "Sweden": "Stockholm", "Finland": "Helsinki", "Hungary": "Budapest",
        "Vietnam": "Hanoi", "Mexico": "Mexico City",
    },
    "symbol": {
        "hydrogen": "H", "helium": "He", "carbon": "C", "nitrogen": "N", "oxygen": "O", "sodium": "Na",
        "iron": "Fe", "gold": "Au", "silver": "Ag", "copper": "Cu", "lead": "Pb", "tin": "Sn",
        "potassium": "K", "calcium": "Ca", "zinc": "Zn", "mercury": "Hg", "neon": "Ne", "sulfur": "S",
    },
    "young": {
        "dog": "puppy", "cat": "kitten", "cow": "calf", "horse": "foal", "sheep": "lamb", "goat": "kid",
        "frog": "tadpole", "kangaroo": "joey", "swan": "cygnet", "owl": "owlet", "deer": "fawn",
        "goose": "gosling", "bear": "cub", "pig": "piglet", "eagle": "eaglet",
    },
    "opposite": {
        "hot": "cold", "tall": "short", "fast": "slow", "early": "late", "heavy": "light",
        "open": "closed", "empty": "full", "rich": "poor", "loud": "quiet", "wet": "dry",
        "hard": "soft", "strong": "weak", "happy": "sad", "cheap": "expensive", "young": "old",
    },
}

TEMPLATES = {
    "capital": ["What is the capital of {x}?", "Which city is the capital of {x}?",
                "Name the capital city of {x}.", "{x}'s seat of government is which city?"],
    "symbol": ["What is the chemical symbol for {x}?", "Which symbol does {x} have on the periodic table?",
               "Give the element symbol of {x}.", "On a periodic table, {x} is written as?"],
    "young": ["What is a baby {x} called?", "What do you call a young {x}?",
              "Name the offspring of a {x}.", "A newborn {x} is known as a what?"],
    "opposite": ["What is the opposite of {x}?", "Give an antonym for {x}.",
                 "Which word means the reverse of {x}?", "The contrary of {x} is?"],
}
HELD_OUT_TEMPLATE = 3          # last phrasing of each relation is never trained on


def _answer_text(rel: str, ans: str) -> str:
    return f"{ans}"


def qa_pairs(split: str = "train"):
    """List of (question, answer, relation)."""
    out = []
    for rel, facts in KB.items():
        tpls = TEMPLATES[rel]
        use = tpls[:HELD_OUT_TEMPLATE] if split == "train" else tpls[HELD_OUT_TEMPLATE:]
        for x, y in facts.items():
            for t in use:
                out.append((t.format(x=x), _answer_text(rel, y), rel))
    return out


def hard_negatives(rel: str, answer: str, k: int, rng: random.Random) -> list[str]:
    pool = [_answer_text(rel, a) for a in KB[rel].values() if a != answer]
    return rng.sample(pool, k)


def qa_candidates(rel: str) -> list[str]:
    return [_answer_text(rel, a) for a in KB[rel].values()]


# ------------------------------------------------------------------ tool routing
TOOLS = {
    "get_weather(city, date): current conditions or forecast for a city":
        ["Will it rain in {c} tomorrow?", "What's the weather like in {c} right now?",
         "Do I need a jacket in {c} this evening?", "Forecast for {c} this weekend please"],
    "search_flights(origin, destination, date): find flights between two cities":
        ["Find me a flight to {c} next Friday", "Any cheap flights to {c} in March?",
         "I need to fly to {c} on Monday", "Show flights heading to {c} tomorrow morning"],
    "convert_currency(amount, from, to): convert money between currencies":
        ["How much is 50 euros in dollars for my trip to {c}?", "Convert 200 USD to the currency used in {c}",
         "What's 1000 yen worth in pounds before I visit {c}?", "Exchange rate for my {c} budget of 300 dollars"],
    "book_restaurant(city, party_size, time): reserve a table":
        ["Book a table for four in {c} at 8pm", "Reserve dinner for two in {c} tonight",
         "Get us a restaurant booking in {c} for six people", "Can you reserve a lunch spot in {c} tomorrow?"],
    "local_time(city): current local time in a city":
        ["What time is it in {c}?", "Is it night in {c} at the moment?",
         "Tell me the current hour in {c}", "Would my friend in {c} be awake now?"],
    "translate(text, target_language): translate text":
        ["How do I say thank you in the language spoken in {c}?", "Translate 'where is the station' for my {c} trip",
         "What's 'good morning' in the local language of {c}?", "Translate this menu I found in {c}"],
}
TRAIN_CITIES = ["Paris", "Tokyo", "Rome", "Madrid", "Berlin", "Cairo", "Lima", "Oslo", "Athens", "Dublin"]
TEST_CITIES = ["Nairobi", "Hanoi", "Lisbon", "Vienna", "Havana"]


def tool_steps(split: str = "train"):
    """List of (state, tool_description). State = conversation + the routing question."""
    cities = TRAIN_CITIES if split == "train" else TEST_CITIES
    out = []
    for tool, asks in TOOLS.items():
        for a in asks:
            for c in cities:
                out.append((f"User: {a.format(c=c)}\nQuestion: which tool should the agent call next?", tool))
    return out


def tool_candidates() -> list[str]:
    return list(TOOLS)
