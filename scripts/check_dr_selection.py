"""Compare validation-MSE and policy-value selection of DR boosting rounds.

This exploratory check uses only the prepared official Criteo data. It leaves
the main analysis unchanged and evaluates the two selected rules on the same
previously reported test set. Intervals are conditional on the fitted models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from uplift_policy import models
from uplift_policy.data import apply_category_maps, load_config, load_splits
from uplift_policy.evaluation import (
    _weighted_top_k_sums_ordered,
    aipw_scores,
    bootstrap_count_vectors,
    capacity_count,
    percentile_interval,
    policy_order,
    policy_value,
)
from uplift_policy.pipeline import _category_maps, _load_models


ROUND_GRID = (5, 10, 25, 50, 100, 200)
CAPACITY = 0.10


def selected_rounds(validation: pd.DataFrame) -> dict[str, int]:
    """Use the smallest round count when a selection criterion ties."""
    ordered = validation.sort_values("rounds")
    return {
        "dr_mse": int(ordered.loc[ordered["pseudo_outcome_mse"].idxmin(), "rounds"]),
        "dr_policy_value": int(ordered.loc[ordered["policy_value"].idxmax(), "rounds"]),
    }


def bootstrap_comparison(scores: dict, psi: np.ndarray, row_ids: np.ndarray, config: dict) -> pd.DataFrame:
    """Paired exact-capacity bootstrap for the selected rules and baselines."""
    n = len(psi)
    k = np.array([capacity_count(n, CAPACITY)])
    orders = {name: policy_order(score, row_ids, config["seed"]) for name, score in scores.items()}
    ordered_psi = {name: psi[order, None] for name, order in orders.items()}
    points = {name: float(values[:k[0]].sum() / n) for name, values in ordered_psi.items()}
    points["random"] = float(k[0] / n * psi.mean())
    repeats = int(config["bootstrap"]["replicates"])
    samples = {name: np.empty(repeats) for name in points}
    for b, counts in enumerate(bootstrap_count_vectors(n, repeats, config["bootstrap"]["seed"])):
        total = np.array([counts @ psi])
        samples["random"][b] = k[0] / n * total[0] / n
        for name, order in orders.items():
            samples[name][b] = _weighted_top_k_sums_ordered(
                counts[order], ordered_psi[name], k, total, n
            )[0, 0] / n

    value_names = set(points)
    for baseline in ("dr_mse", "dr_learner", "response"):
        name = f"dr_policy_value_minus_{baseline}"
        points[name] = points["dr_policy_value"] - points[baseline]
        samples[name] = samples["dr_policy_value"] - samples[baseline]
    rows = []
    for name, estimate in points.items():
        lower, upper = percentile_interval(samples[name])
        rows.append({
            "name": name,
            "estimand_type": "policy_value" if name in value_names else "contrast",
            "estimate": estimate,
            "bootstrap_standard_error": float(samples[name].std(ddof=1)),
            "ci_lower": float(lower),
            "ci_upper": float(upper),
            "capacity": CAPACITY,
            "selected_rows": int(k[0]),
            "test_rows": n,
            "bootstrap_replicates": repeats,
            "unit": "incremental_conversions_per_test_row",
            "sample_scope": "held_out_test",
        })
    return pd.DataFrame(rows)


def run(config: dict) -> dict:
    started = monotonic()
    bundle = _load_models(config)
    features = bundle.feature_names
    categorical = config["features"]["categorical"]
    maps = _category_maps(Path(config["paths"]["model_dir"]) / "category_map.json")
    development = apply_category_maps(
        load_splits(config, ["train", "validation"],
                    columns=["row_id", *features, "treatment", "conversion", "split"]),
        maps, categorical,
    )
    train = development.loc[development["split"] == "train"]
    validation = development.loc[development["split"] == "validation"]
    rows = {"train": len(train), "validation": len(validation), "development": len(development)}
    nuisance_rounds = {name: bundle.manifest["selected_rounds"][name]
                       for name in ("conversion_m0", "conversion_m1")}
    print("Fitting training-only nuisance models and out-of-fold pseudo-outcomes", flush=True)
    binary_params = models._lightgbm_params(
        config, objective="binary", metric="binary_logloss", seed=config["seed"]
    )
    validation_nuisance = []
    for arm in (0, 1):
        nuisance = models._fit_fixed_rounds(
            train, train["treatment"].to_numpy() == arm, "conversion", features,
            categorical, binary_params, nuisance_rounds[f"conversion_m{arm}"],
        )
        validation_nuisance.append(models._predict(nuisance, validation, features))
    del nuisance
    validation_pseudo = aipw_scores(
        validation["conversion"], validation["treatment"],
        *validation_nuisance, config["propensity"],
    )
    del validation_nuisance
    train_pseudo = models._cross_fitted_conversion_pseudo_outcomes(
        train, features, categorical, nuisance_rounds, config,
    )
    regression_params = models._lightgbm_params(
        config, objective="regression", metric="l2", seed=config["seed"]
    )
    selection_model = models._fit_fixed_rounds(
        train, np.ones(len(train), dtype=bool), train_pseudo,
        features, categorical, regression_params, max(ROUND_GRID),
    )
    validation_rows = []
    for rounds in ROUND_GRID:
        prediction = models._predict(selection_model, validation, features, rounds)
        validation_rows.append({
            "rounds": rounds,
            "pseudo_outcome_mse": float(np.mean((prediction - validation_pseudo) ** 2)),
            "policy_value": policy_value(
                validation_pseudo, prediction, validation["row_id"], CAPACITY, config["seed"]
            ),
            "capacity": CAPACITY,
            "validation_rows": len(validation),
        })
    validation_table = pd.DataFrame(validation_rows)
    chosen = selected_rounds(validation_table)
    print(f"Validation-selected rounds: {chosen}", flush=True)
    del train, validation, train_pseudo, validation_pseudo, selection_model, prediction

    print("Refitting selected DR rules on the development sample", flush=True)
    development_pseudo = models._cross_fitted_conversion_pseudo_outcomes(
        development, features, categorical, nuisance_rounds, config,
    )
    final_model = models._fit_fixed_rounds(
        development, np.ones(len(development), dtype=bool), development_pseudo,
        features, categorical, regression_params, max(chosen.values()),
    )
    del development, development_pseudo

    # Both round counts are fixed before any test features or outcomes are read.
    test_features = apply_category_maps(
        load_splits(config, ["test"], columns=["row_id", *features]), maps, categorical,
    )
    scores = {name: values.to_numpy() for name, values in bundle.predict_policy_scores(test_features).items()}
    for name, rounds in chosen.items():
        scores[name] = models._predict(final_model, test_features, features, rounds)
    m1 = scores["response"]
    m0 = m1 - scores["t_learner"]
    row_ids = test_features["row_id"].to_numpy()
    del test_features, final_model
    test_outcomes = load_splits(config, ["test"], columns=["row_id", "treatment", "conversion"])
    if not np.array_equal(row_ids, test_outcomes["row_id"]):
        raise RuntimeError("Test feature and outcome rows are not aligned")
    psi = aipw_scores(test_outcomes["conversion"], test_outcomes["treatment"], m0, m1, config["propensity"])
    print("Computing paired test intervals", flush=True)
    comparison = bootstrap_comparison(scores, psi, row_ids, config)

    results = Path(config["paths"]["results_dir"])
    tables = results / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    validation_table.to_csv(tables / "dr_selection_validation.csv", index=False)
    comparison.to_csv(tables / "dr_selection_test.csv", index=False)
    metadata = {
        "analysis_status": "exploratory_follow_up_on_previously_reported_test_set",
        "round_grid": list(ROUND_GRID),
        "capacity": CAPACITY,
        "selected_rounds": chosen,
        "nuisance_rounds": nuisance_rounds,
        "rows": {**rows, "test": len(row_ids)},
        "seed": config["seed"],
        "fold_seed": config["dr_learner"]["fold_seed"],
        "bootstrap_seed": config["bootstrap"]["seed"],
        "bootstrap_replicates": config["bootstrap"]["replicates"],
        "interval_scope": "pointwise_paired_row_bootstrap_conditional_on_fitted_models",
        "elapsed_seconds": round(monotonic() - started, 1),
    }
    (results / "dr_selection_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/analysis.yaml"))
    print(json.dumps(run(load_config(parser.parse_args().config)), indent=2))
