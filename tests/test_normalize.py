import normalize


def test_marks_are_stripped_and_letters_kept():
    assert normalize.clean("كَتَبَ") == "كتب"


def test_surface_spelling_is_kept():
    # The suggestion has to look like the word the user is typing, so the
    # hamza forms are not folded away.
    assert normalize.words("أحمد إبراهيم آمنة") == ["أحمد", "إبراهيم", "آمنة"]


def test_tatweel_is_removed():
    assert normalize.clean("كتـــاب") == "كتاب"


def test_punctuation_is_not_a_word():
    assert normalize.words("قال: «لا»!") == ["قال", "لا"]


def test_digits_and_latin_survive():
    assert normalize.words("2026 python") == ["2026", "python"]
