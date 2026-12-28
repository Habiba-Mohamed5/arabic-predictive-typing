import evaluate
import model


class Fixed:
    """A stand-in model: the same three suggestions for every context."""

    def __init__(self, suggestions):
        self.suggestions = suggestions

    def candidates(self, context, k=20):
        return [(w, 1.0) for w in self.suggestions][:k]


def test_a_completed_word_is_charged_for_the_letters_typed():
    result = evaluate.score(Fixed(["كتاب"]), ["كتاب"], context_size=0)
    assert result["positions"] == 1
    assert result["mean_keystrokes"] == 1  # ك was enough to offer كتاب


def test_a_word_never_suggested_costs_its_full_length():
    result = evaluate.score(Fixed(["شيء"]), ["مدرسة"], context_size=0)
    assert result["mean_keystrokes"] == len("مدرسة")
    assert result["keystrokes_saved"] == 0.0


def test_savings_are_the_difference_against_typing_everything():
    result = evaluate.score(Fixed(["كتاب"]), ["كتاب"], context_size=0)
    assert result["keystrokes_manual"] == 4
    assert result["keystrokes_with_model"] == 1
    assert result["keystrokes_saved"] == 0.75


def test_top1_counts_only_the_first_suggestion():
    result = evaluate.score(Fixed(["شيء", "كتاب"]), ["كتاب"], context_size=0)
    assert result["top1"] == 0.0
    assert result["top3"] == 1.0


def test_the_simulation_reports_savings_by_word_length():
    result = evaluate.score(Fixed(["كتاب"]), ["كتاب"], context_size=0)
    assert 4 in result["by_word_length"]
    assert result["by_word_length"][4]["saved"] == 0.75
