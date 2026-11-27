"""Algebraic checks only; these fixtures are not research observations."""

import numpy as np
import pandas as pd

from scripts.check_dr_selection import bootstrap_comparison, selected_rounds
from uplift_policy.evaluation import paired_row_bootstrap


def test_selection_uses_separate_criteria_and_smallest_round_ties() -> None:
    table = pd.DataFrame({
        "rounds": [50, 5, 10],
        "pseudo_outcome_mse": [0.2, 0.1, 0.1],
        "policy_value": [0.3, 0.1, 0.3],
    })
    assert selected_rounds(table) == {"dr_mse": 5, "dr_policy_value": 10}


def test_bootstrap_matches_main_estimator_and_identical_rules_cancel() -> None:
    row_ids = np.arange(20)
    psi = np.linspace(-1, 1, 20)
    baseline = {"response": row_ids, "t_learner": -row_ids, "dr_learner": row_ids % 3}
    config = {"seed": 17, "bootstrap": {"replicates": 20, "seed": 23}}
    main = paired_row_bootstrap(
        baseline, {"conversion": psi}, row_ids, [0.1],
        replicates=20, seed=23, tie_seed=17,
    )
    extended = bootstrap_comparison(
        {**baseline, "dr_mse": baseline["dr_learner"], "dr_policy_value": baseline["dr_learner"]},
        psi, row_ids, config,
    ).set_index("name")
    for record in main.summary:
        if record["estimand_type"] == "policy_value":
            for metric in ("estimate", "bootstrap_standard_error", "ci_lower", "ci_upper"):
                np.testing.assert_allclose(extended.loc[record["name"], metric], record[metric], atol=1e-15)
    difference = extended.loc["dr_policy_value_minus_dr_mse"]
    assert difference[["estimate", "bootstrap_standard_error", "ci_lower", "ci_upper"]].eq(0).all()
