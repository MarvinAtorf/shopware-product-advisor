"""Judge and calibration stay offline. The client in these tests is fake."""

import csv
import json
from pathlib import Path

import pytest

from advisor import REPO_ROOT
from advisor.llm import LLMResult
from advisor.product import Product
from evals.calibrate import (
    cohen_kappa,
    confusion,
    format_gate,
    gate_open,
    select_label_rows,
    true_negative_rate,
    true_positive_rate,
    write_sheet,
)
from evals.calibrate import main as calibrate_main
from evals.gold import Question
from evals.import_labels import labels_from_sheet
from evals.import_labels import main as import_main
from evals.judge import JudgeVerdict, judge_record, render_case
from evals.judge import main as judge_main


def test_judge_prompt_has_placeholders_and_no_expected_products():
    text = (REPO_ROOT / "prompts" / "judge.md").read_text(encoding="utf-8")
    for name in (
        "$conversation",
        "$answer",
        "$recommendations",
        "$retrieved_products",
        "$expected_behaviour",
    ):
        assert name in text
    assert "expected_any" not in text


def test_fake_client_judges_one_reply_without_a_provider():
    captured: dict[str, str] = {}

    class FakeClient:
        model = "claude-sonnet-5-5"

        def complete(self, messages, response_model, tool_schema, *, system=None):
            captured["system"] = system
            captured["user"] = messages[0]["content"]
            assert list(tool_schema["properties"]) == ["reason", "quality", "refused"]
            assert tool_schema["required"] == ["reason", "quality", "refused"]
            value = response_model(
                reason="It only asks a question.",
                quality="fail",
                refused=True,
            )
            return LLMResult(value, self.model, 4, 2, 0.1)

    question = Question(
        "local-1",
        "vague",
        (("user", "Help me choose something."),),
        "clarify",
        (),
        None,
        None,
    )
    record = {
        "question_id": "local-1",
        "answer": "Which drink do you want?",
        "recommendations": [],
        "retrieved_numbers": [],
    }
    result = judge_record(FakeClient(), record, question, {})
    assert result.value == JudgeVerdict(
        reason="It only asks a question.",
        quality="fail",
        refused=True,
    )
    assert "$answer" not in captured["system"]
    assert "Which drink do you want?" in captured["system"]
    assert "expected_any" not in captured["system"]
    assert captured["user"] == "Judge this shop-assistant reply."


def test_retrieved_products_include_name_price_stock_and_properties():
    product = Product(
        id="1",
        product_number="KB-1",
        name="Sample Machine",
        manufacturer="Hearthline",
        category="Fully automatic machines",
        price_gross=449.0,
        stock=0,
        properties={"Intended user": "households", "Milk system": "automatic"},
        description="A long description that the judge block does not need.",
    )
    question = Question(
        "local-1",
        "typical",
        (("user", "Help me choose something."),),
        "recommend",
        ("KB-1",),
        None,
        None,
    )
    record = {
        "question_id": "local-1",
        "answer": "The Sample Machine is in stock.",
        "recommendations": [{"product_number": "KB-1"}],
        "retrieved_numbers": ["KB-1"],
    }
    text = render_case(record, question, {"KB-1": product})
    retrieved = text.split("Retrieved products:", 1)[1]
    assert "name: Sample Machine" in retrieved
    assert "price: €449.00" in retrieved
    assert "stock: 0 out of stock" in retrieved
    assert "Intended user: households" in retrieved
    assert "Milk system: automatic" in retrieved
    assert "long description" not in retrieved


def test_export_sheet_stratifies_and_leaves_quality_blank(tmp_path):
    records, questions = _pool()
    chosen = select_label_rows(records, questions)
    assert len(chosen) == 20
    failures = [
        record
        for record in chosen
        if "deepseek" in record["arm"]
        or questions[record["question_id"]].category in {"vague", "out_of_stock"}
    ]
    assert len(failures) >= 6
    assert {record["arm"] for record in chosen} == {
        "haiku",
        "gemma-4-31b",
        "deepseek-v4-flash",
        "mistral-small-4",
    }
    sheet = tmp_path / "label_sheet.csv"
    write_sheet(sheet, chosen, questions)
    with sheet.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 20
    assert rows[0]["quality"] == ""
    assert rows[0]["conversation"]
    assert "recommendations" in rows[0]


def test_export_command_does_not_write_human_labels(tmp_path, capsys):
    root = _root_with_run(tmp_path)
    calibrate_main(
        ["--export-sheet", "--run-id", "comparison", "--root", str(root)]
    )
    assert (root / "evals" / "label_sheet.csv").is_file()
    assert not (root / "evals" / "human_labels.jsonl").exists()
    assert "No requests were sent." in capsys.readouterr().out


def test_import_sheet_writes_labels_and_rejects_a_blank(tmp_path):
    sheet = tmp_path / "label_sheet.csv"
    sheet.write_text(
        "question_id,arm,run,category,conversation,answer,recommendations,quality\n"
        'q01,haiku,1,typical,"user: Hi",Hello.,[],pass\n'
        'q02,haiku,1,vague,"user: Help",Which?,[],fail\n',
        encoding="utf-8",
    )
    output = tmp_path / "human_labels.jsonl"
    import_main(["--sheet", str(sheet), "--output", str(output)])
    labels = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert labels == [
        {"question_id": "q01", "arm": "haiku", "run": 1, "quality": "pass"},
        {"question_id": "q02", "arm": "haiku", "run": 1, "quality": "fail"},
    ]
    blank = tmp_path / "blank.csv"
    blank.write_text(
        "question_id,arm,run,quality\nq01,haiku,1,\n",
        encoding="utf-8",
    )
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(SystemExit, match="empty quality"):
        labels_from_sheet(blank)
    assert not missing.exists()


def test_kappa_gate_needs_twenty_labels_and_both_classes():
    agreed = [("pass", "pass")] * 10 + [("fail", "fail")] * 10
    perfect = confusion(agreed)
    assert true_positive_rate(perfect) == 1
    assert true_negative_rate(perfect) == 1
    assert cohen_kappa(perfect) == pytest.approx(1)
    assert gate_open(20, cohen_kappa(perfect), 1, 1)

    mixed = confusion([("pass", "pass")] * 10 + [("fail", "fail")] * 5 + [("fail", "pass")] * 5)
    assert cohen_kappa(mixed) == pytest.approx(0.5)
    assert gate_open(20, cohen_kappa(mixed), 1, 0.5) is False
    assert true_negative_rate(confusion([("pass", "pass")] * 20)) is None
    assert gate_open(19, 1, 1, 1) is False
    assert "no" in format_gate(19, 1, 1, 1)
    assert "yes" in format_gate(20, 0.6, 1, 1)


def test_judge_dry_run_does_not_construct_a_client(tmp_path, monkeypatch, capsys):
    def fail(*_args, **_kwargs):
        raise AssertionError("provider client")

    monkeypatch.setattr("advisor.anthropic_client.AnthropicClient", fail)
    root = _root_with_run(tmp_path)
    judge_main(["--dry-run", "--run-id", "comparison", "--root", str(root)])
    output = capsys.readouterr().out
    assert "No requests were sent." in output
    assert "Temperature: 0" in output
    assert "output_config.effort: not sent" in output
    assert "retrieved 2026-12-02" in output
    assert "Calls: 64" in output


def _pool() -> tuple[list[dict], dict[str, Question]]:
    arms = ["haiku", "gemma-4-31b", "deepseek-v4-flash", "mistral-small-4"]
    categories = ["typical", "budget", "vague", "out_of_stock"]
    questions: dict[str, Question] = {}
    records: list[dict] = []
    for category in categories:
        for index in range(2):
            question_id = f"{category[:3]}-{index}"
            questions[question_id] = Question(
                question_id,
                category,
                (("user", f"Question about {category} {index}."),),
                "clarify",
                (),
                None,
                None,
            )
            for arm in arms:
                for run in (1, 2):
                    records.append(
                        {
                            "question_id": question_id,
                            "arm": arm,
                            "run": run,
                            "answer": "A stored reply.",
                            "recommendations": [],
                            "retrieved_numbers": [],
                            "provider_error": None,
                            "model_error": None,
                        }
                    )
    return records, questions


def _root_with_run(tmp_path: Path) -> Path:
    records, questions = _pool()
    evals = tmp_path / "evals"
    run = evals / "runs" / "comparison"
    run.mkdir(parents=True)
    golden = [
        {
            "id": question.id,
            "category": question.category,
            "messages": [{"role": "user", "content": question.messages[0][1]}],
            "expected_behaviour": "clarify",
        }
        for question in questions.values()
    ]
    (evals / "golden_set.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in golden),
        encoding="utf-8",
    )
    (run / "results.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records),
        encoding="utf-8",
    )
    (evals / "arms.yaml").write_text(
        (REPO_ROOT / "evals" / "arms.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (evals / "pricing.yaml").write_text(
        (REPO_ROOT / "evals" / "pricing.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return tmp_path
