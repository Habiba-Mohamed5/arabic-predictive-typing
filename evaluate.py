"""What a suggestion is worth to the person typing.

Two measurements, and the second is the one this project is about:

- next-word accuracy: how often the right word is in the top 1 or top 3.
- keystrokes: simulate typing every word of held-out text. The user types
  characters until the word they want appears among the three suggestions,
  then accepts it. The keystrokes counted are the characters typed, so a word
  completed after two letters costs 2 instead of its full length.

The simulation assumes the user only ever accepts a correct suggestion. That
flatters the model, and the README says so: it measures the ceiling a perfect
user could reach, not what a distracted one does.
"""

from __future__ import annotations

import statistics

import normalize


def score(model, sentences: list[str], limit: int | None = None, context_size: int = 2) -> dict:
    top1 = top3 = 0
    positions = 0
    manual = 0
    with_model = 0
    completed = 0
    context_only = 0
    by_length: dict[int, list[int]] = {}
    for sentence in (sentences[:limit] if limit else sentences):
        ws = normalize.words(sentence)
        for i, word in enumerate(ws):
            context = tuple(ws[max(0, i - context_size):i]) if context_size else ()
            candidates = model.candidates(context, k=50)
            ranked = [w for w, _ in candidates[:3]]
            positions += 1
            manual += len(word)
            if candidates and candidates[0][0] == word:
                top1 += 1
            if word in ranked:
                top3 += 1
            if context and candidates and candidates[0][0] == word:
                context_only += 1
            strokes = len(word)
            for length in range(1, len(word) + 1):
                prefix = word[:length]
                offered = [w for w, _ in candidates if w.startswith(prefix)][:3]
                if word in offered:
                    strokes = length
                    completed += 1
                    break
            with_model += strokes
            bucket = by_length.setdefault(min(len(word), 10), [0, 0])
            bucket[0] += len(word)
            bucket[1] += strokes
    lengths = {k: {"manual": v[0], "with_model": v[1], "saved": 1 - v[1] / v[0]}
               for k, v in sorted(by_length.items())}
    return {
        "positions": positions,
        "top1": top1 / positions,
        "top3": top3 / positions,
        "keystrokes_manual": manual,
        "keystrokes_with_model": with_model,
        "keystrokes_saved": 1 - with_model / manual,
        "completed": completed / positions,
        "mean_word_length": manual / positions,
        "mean_keystrokes": with_model / positions,
        "by_word_length": lengths,
    }


def baseline(sentences: list[str], limit: int | None = None) -> dict:
    """The same keystroke simulation with no context: most frequent words only."""
    manual = 0
    with_model = 0
    for sentence in (sentences[:limit] if limit else sentences):
        for word in normalize.words(sentence):
            manual += len(word)
            with_model += len(word)
    return {"keystrokes_manual": manual, "keystrokes_with_model": with_model, "keystrokes_saved": 0.0}
