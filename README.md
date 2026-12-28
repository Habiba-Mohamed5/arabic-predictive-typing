# لوحة مفاتيح تتوقع الكلمة التالية · Arabic predictive keyboard

Arabic words are long, and a phone keyboard does nothing to help: no completion,
no next-word suggestion, nothing that knows what usually follows what. This is a
word-level model that does, shipped as a page you can type into:
**https://habiba-mohamed5.github.io/arabic-predictive-typing/**

It is judged on the number that matters to a person typing, not on accuracy:
**how many keystrokes it saves**.

| | Formal writing | Chat |
| --- | --- | --- |
| Corpus | 20,000 Tashkeela lines, classical prose | 103,375 tweets |
| Held out | 2,000 lines (117,671 word positions) | 22,152 tweets (307,113 positions) |
| Top-1 next word | 11.7% | 6.1% |
| Top-3 next word | 18.7% | 10.5% |
| Words completed early | **42.1%** | **29.5%** |
| Keystrokes saved | **20.8%** | **12.9%** |
| Keystrokes saved by a frequency list alone | 10.5% | 6.8% |

One keystroke in five, in formal writing. One in eight in chat. Context roughly
doubles what a list of the most common words already gets:

![keystrokes saved](reports/keystrokes_saved.png)

## The part that decides how it should behave

The top suggestion is **wrong 88% of the time** in formal writing and **94%** in
chat. A keyboard that pushed that suggestion, or autocorrected to it, would be
worse than no keyboard at all.

What works is the other half: 42% of words in formal text are completed before
the last letter is typed, because the model only has to rank words that start
with what the user has already typed. The suggestion is useful when the person
is already heading toward the word, and noise when they are not.

That is the design the demo follows: suggestions sit quietly in a row, nothing is
ever inserted without a tap, and the model never corrects what was typed.

## Where the help lands

![saved by word length](reports/saved_by_length.png)

The savings are largest on two- and three-letter words, which is also where the
model is most confident, and they fall away almost to nothing on words of eight
letters or more. Those long words are the ones a person would most like help
with. A word-level model cannot help there, because each long word is rare enough
that its context never repeats; a morphological model that knows Arabic's
prefixes and suffixes could.

## The demo

`docs/` is the same model pruned to what a browser can hold, and it is what the
GitHub Pages site runs: no server, no network calls, one 4.2 MB `model.js`.

Pruning costs accuracy, and the demo's numbers are its own, not the table's:
typed through the same held-out sentences, the shipped model saves **17.1%** in
formal writing and **10.3%** in chat. The page states those numbers rather than
the better ones above, and `docs/parity.mjs` is the script that measured them.

The page counts the keystrokes you actually save while you type there.

## How it works

1. **Words, as a person would type them** (`normalize.py`). Vowel marks are
   stripped, because almost nobody types them. Surface spellings are kept as they
   appear in the corpus, because the suggestion has to be spelled the way the
   user would type it.
2. **Trigram, backing off to bigram, then to the 200 most common words**
   (`model.py`). The weights are fixed (0.4 per level, 0.16 for the unigram
   floor) — stupid backoff rather than Kneser-Ney, which is stated as a
   limitation below.
3. **Pruning that fits the box.** Words seen once are dropped, contexts keep
   their 200 best continuations, and a context needs two occurrences before it
   counts. That takes the trigram table from 1.18M distinct trigrams on the tweet
   corpus to 20,016 usable contexts, in under 2 GB of RAM on one core.
4. **Scored by typing** (`evaluate.py`). Every word of held-out text is typed:
   the model offers three suggestions after each letter, and the simulation
   counts the characters needed before the wanted word appears. A word completed
   after two letters costs 2 keystrokes instead of its full length.

## Limits, stated plainly

* **The keystroke numbers are a simulation, not a study.** The simulated user
  only ever accepts a correct suggestion, so 20.8% is a ceiling. A real user
  reads three suggestions, hesitates, and sometimes taps the wrong one. Nobody
  typed in front of this measurement.
* **It is a word-level model, and Arabic is not word-level.** Clitics (و، ب، ال،
  ها) attach to the front of words and case endings to the back, so the same stem
  appears as many surface forms, each of them rare. A morphological analyzer
  would see one word where this sees fifteen.
* **Nothing personal.** A keyboard on your phone learns the names and words you
  use; this one only knows its corpus.
* **Register matters.** A chat model and a formal model are shipped separately
  because one does not cover the other, and the demo makes you pick.
* **No correction.** Typos are out of scope; this suggests, it does not fix.
* **Stupid backoff.** Kneser-Ney smoothing would move next-word accuracy by a
  point or so, and would not change the shape of the result.

## Run it

```bash
pip install -r requirements.txt
python download_data.py        # both corpora from Hugging Face, with checksums
python train.py tweets         # fit + score the chat model   (~25 s)
python train.py prose --test-lines 2000   # fit + score the formal model
python report.py               # the two figures above
python export_demo.py          # prune both models into docs/model.js
node docs/parity.mjs           # what the shipped model saves
python -m http.server -d docs 8000   # then open http://localhost:8000
```

## Tests

```bash
pytest -q
```

The tests cover the things that would quietly break the numbers: that the
tokenizer keeps surface spellings and drops only the marks, that backoff returns
the trigram continuation when it exists and the bigram one when it does not, that
a context the model has never seen still produces candidates, and that the
keystroke counter charges a completed word for the letters actually typed.

## Files

```
normalize.py     text to the words a person would type
model.py         trigram with backoff, pruning, candidate ranking
evaluate.py      next-word accuracy and the keystroke simulation
train.py         fit, score, write reports/<register>.json and the model
report.py        the two figures
export_demo.py   prune both models into docs/model.js and docs/sample.json
docs/            the page (served by GitHub Pages), the model it loads, the parity check
data/            not committed; download_data.py fetches it
```

## Data

| Dataset | Used | License |
| --- | --- | --- |
| [amgadhasan/arabic_tweets_dialects](https://huggingface.co/datasets/amgadhasan/arabic_tweets_dialects) | 147,679 tweets, split 103k/22k/22k | MIT |
| [arbml/tashkeela](https://huggingface.co/datasets/arbml/tashkeela) | 20,000 training lines, 2,000 held out | **the dataset card states no license** |

Neither corpus is redistributed here: `data/` is ignored and `download_data.py`
fetches both and records a sha256 per file.

## License

MIT for the code — see `LICENSE`.
