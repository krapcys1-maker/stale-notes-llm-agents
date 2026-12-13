"""Test setup of the public release: the repository root on sys.path, no bytecode, and an open list of the tests that cannot run here.

The listed tests read files that are not released: run directories, the code of earlier experiments and the decision log.
They pass in the private repository. They are skipped by name, so every other failure is a real one.
"""
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRIVATE = {
    "test_configs": ["test_config_is_valid", "test_primary_contrasts_name_real_arms"],
    "test_experience_transfer": ["test_verify_design_matches_units_files_and_config"],
    "test_newstruct_budget": ["test_haiku_config_entry", "test_haiku_run_on_hard_units_books_the_ledger", "test_haiku_cap_counts_every_spend_dir_and_stops_before_a_unit", "test_haiku_lab_form_books_a_ledger_next_to_out", "test_analysis_of_a_haiku_run"],
    "test_newstruct_confirm": ["test_no_haiku_run_used_cohort_b", "test_freeze_refuses_when_the_cap_would_be_exceeded", "test_haiku_run_books_the_ledger_and_writes_confirm_records", "test_lab_form_refuses_the_api_model_without_spend_dirs"],
    "test_newstruct_confirm_local": ["test_config_decoding_and_calibration_equal_budget_experiments", "test_symmetric_none_and_generic_never_ran_on_cohort_b"],
    "test_newstruct_confirm_v2": ["test_every_request_of_a_run_is_byte_identical_to_the_v1_request", "test_design_and_family_subset_are_v1s", "test_full_freeze_cap_and_calibration_freeze", "test_freeze_refuses_a_family_subset_other_than_v1s", "test_calibration_families_are_one_per_cell_plus_the_refusal_family", "test_lab_form", "test_v1_gaps_are_reproduced_by_the_new_rule_on_the_frozen_v1_data"],
    "test_newstruct_hard": ["test_units_files_shapes_and_config_hashes", "test_haiku_config_entry_and_cap", "test_calibration_snapshot_revision_only_for_haiku"],
    "test_note_control": ["test_verify_design_matches_units_files_and_config"],
    "test_probe_newstruct": ["test_verify_design_matches_units_files_and_config", "test_d019_not_admitted_model_freezes_only_as_secondary_under_a_decision"],
    "test_syntax_control": ["test_units_files_match_generator", "test_verify_design", "test_runner_stop_resume_and_retry", "test_runner_runs_selected_parts_first", "test_runner_stops_without_recording_when_server_is_down"],
}


def pytest_collection_modifyitems(items):
    for item in items:
        if getattr(item, "originalname", item.name) in PRIVATE.get(item.path.stem, ()):
            item.add_marker(pytest.mark.skip(reason="needs files that are not released (see README)"))
