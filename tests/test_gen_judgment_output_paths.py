"""Regression test for bug #1: structured and non-structured single-mode
judgment runs must resolve to different output files.

Before the fix, gen_judgment.py always wrote to
`{judge_model}_single.jsonl` for mode=="single" regardless of --structured,
and common.py opens that file in append mode without dedup. Running both
modes in sequence silently mixed judgments of different formats in the same
file.
"""
from gen_judgment import single_judgment_output_file


def test_structured_and_nonstructured_paths_differ():
    structured_path = single_judgment_output_file("oab_bench", "gpt-5.2", structured=True)
    nonstructured_path = single_judgment_output_file("oab_bench", "gpt-5.2", structured=False)

    assert structured_path != nonstructured_path


def test_nonstructured_path_matches_distributed_file_name():
    # The repo ships data/oab_bench/model_judgment/gpt-5.2_nonstructured_single.jsonl;
    # the code must produce exactly this name for non-structured runs.
    path = single_judgment_output_file("oab_bench", "gpt-5.2", structured=False)
    assert path == "data/oab_bench/model_judgment/gpt-5.2_nonstructured_single.jsonl"


def test_structured_path_matches_distributed_file_name():
    # The repo ships data/oab_bench/model_judgment/gpt-5.2_single.jsonl for the
    # (recommended) structured runs.
    path = single_judgment_output_file("oab_bench", "gpt-5.2", structured=True)
    assert path == "data/oab_bench/model_judgment/gpt-5.2_single.jsonl"
