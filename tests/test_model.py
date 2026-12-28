import model

CORPUS = [
    "الطالب يقرأ الكتاب في المكتبة",
    "الطالب يقرأ الكتاب في المكتبة",
    "الطالب يكتب الدرس في البيت",
    "الطالب يكتب الدرس في البيت",
    "المعلمة تقرأ الكتاب في الصف",
    "المعلمة تقرأ الكتاب في الصف",
]


def fitted():
    return model.WordModel.fit(CORPUS)


def test_trigram_continuation_wins():
    m = fitted()
    words = [w for w, _ in m.candidates(("الطالب", "يقرأ"), k=5)]
    assert words[0] == "الكتاب"


def test_backoff_to_bigram_when_the_trigram_is_unseen():
    m = fitted()
    words = [w for w, _ in m.candidates(("المعلمة", "يكتب"), k=5)]
    assert "الدرس" in words


def test_unseen_context_still_offers_the_common_words():
    m = fitted()
    words = [w for w, _ in m.candidates(("كلمة", "غريبة"), k=5)]
    assert words, "an unseen context must still produce candidates"


def test_candidates_are_ranked_best_first():
    m = fitted()
    scores = [score for _, score in m.candidates(("في",), k=10)]
    assert scores == sorted(scores, reverse=True)


def test_words_seen_once_are_not_in_the_vocabulary():
    m = model.WordModel.fit(["كلمة نادرة جدا", "كلمة أخرى تماما"], min_count=2)
    assert m.vocabulary == 0 or "نادرة" not in m.uni
