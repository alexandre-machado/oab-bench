"""Regression test for bug #3: check_data must actually validate OAB
reference answers (evaluation guidelines).

Before the fix, check_data's ref-answer loop skipped every OAB category
(NEED_REF_CATS and OAB_CATS never intersect), so a question missing its
guideline never failed the check. Even if it had matched, the code indexed
ref_answers[jg.model_name], but OAB guidelines are loaded under the key
"guidelines" (from reference_answer/guidelines.jsonl), which would have
raised a KeyError instead of the intended AssertionError.
"""
import pytest

from common import check_data, Judge, OAB_CATS


def _make_question(question_id, category):
    return {
        "question_id": question_id,
        "category": category,
        "turns": ["some question text"],
    }


def _make_model_answers(model_names, question_ids):
    return {
        model: {qid: {"question_id": qid, "choices": []} for qid in question_ids}
        for model in model_names
    }


def test_check_data_passes_when_oab_guideline_present():
    category = OAB_CATS[0]
    questions = [_make_question(1, category)]
    model_answers = _make_model_answers(["some-model"], [1])
    ref_answers = {"guidelines": {1: {"question_id": 1, "choices": []}}}
    judges = {
        "oab": Judge("gpt-5.2", {}, ref_based=True),
    }

    # Should not raise.
    check_data(questions, model_answers, ref_answers, ["some-model"], judges)


def test_check_data_detects_missing_oab_guideline():
    category = OAB_CATS[0]
    questions = [_make_question(1, category)]
    model_answers = _make_model_answers(["some-model"], [1])
    # No "guidelines" entry for question_id=1 at all.
    ref_answers = {"guidelines": {}}
    judges = {
        "oab": Judge("gpt-5.2", {}, ref_based=True),
    }

    with pytest.raises(AssertionError):
        check_data(questions, model_answers, ref_answers, ["some-model"], judges)


def test_check_data_detects_missing_guidelines_key_entirely():
    category = OAB_CATS[0]
    questions = [_make_question(1, category)]
    model_answers = _make_model_answers(["some-model"], [1])
    # reference_answer/guidelines.jsonl was never loaded at all.
    ref_answers = {}
    judges = {
        "oab": Judge("gpt-5.2", {}, ref_based=True),
    }

    with pytest.raises(AssertionError):
        check_data(questions, model_answers, ref_answers, ["some-model"], judges)
