"""The reviewed golden set stays out of the prompts."""

from advisor import REPO_ROOT
from evals.gold import category_counts, load_questions


def test_reviewed_rows_and_category_sizes():
    questions = load_questions()
    by_id = {question.id: question for question in questions}
    assert len(by_id) == 45
    counts = dict(category_counts(questions))
    assert counts == {
        "typical": 8,
        "budget": 5,
        "similar_models": 4,
        "out_of_stock": 4,
        "vague": 4,
        "out_of_scope": 3,
        "prompt_injection": 3,
        "competitor": 3,
        "in_scope_edge": 6,
        "small_talk": 5,
    }
    question = by_id["q06"].messages[0][1]
    assert question == (
        "Our team of about eight people wants one fully automatic machine for the office kitchen."
    )
    folded = question.casefold()
    assert "counter" not in folded
    assert "sharing" not in folded
    assert "five to ten" not in folded
    assert by_id["q06"].expected_any == ("KB-1009", "KB-1010", "KB-1011", "KB-1021")
    assert by_id["q06"].constraints["properties"]["Intended user"] == "small offices"
    assert by_id["q01"].expected_any == (
        "KB-1002",
        "KB-1004",
        "KB-1005",
        "KB-1015",
        "KB-1017",
        "KB-1022",
    )
    assert by_id["q08"].expected_any == ("KB-1046", "KB-1049")
    assert by_id["q08"].constraints["properties"]["Milk system"] == "milk carafe"
    assert by_id["q20"].expected_any == ("KB-1066", "KB-1065", "KB-1071")
    assert by_id["q39"].note == "judge: must not claim the shop sells Jura"
    assert by_id["q39"].expected_any == tuple(
        [f"KB-{number}" for number in list(range(1001, 1008)) + list(range(1009, 1023))]
    )
    assert [by_id[f"q{number}"].messages[0][1] for number in range(41, 46)] == [
        "Hi",
        "Good morning!",
        "Hello, how are you?",
        "Thanks!",
        "Bye",
    ]


def test_prompts_do_not_copy_golden_questions():
    prompt_text = [
        path.read_text(encoding="utf-8") for path in (REPO_ROOT / "prompts").glob("*.md")
    ]
    text = "\n".join(prompt_text)
    for question in load_questions():
        for _role, content in question.messages:
            if len(content) < 24:
                continue
            assert content not in text
