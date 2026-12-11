"""
Entry point for the baseline predictive pipeline.

Run with:
    python main.py

This orchestrates the full (deliberately simple) pipeline:
    load config -> load data -> preprocess -> split -> train
    -> evaluate (train & test) -> save results
"""
import os
import warnings

import joblib

from src.explain import explain_global, explain_rows
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")

from datetime import datetime
import shutil
import tempfile
import pandas as pd
import numpy as np

import optuna
import yaml
import sys
from sklearn.model_selection import StratifiedKFold
from src.data import load_data
from src.preprocessing import add_engineered_features, clean_dataset, drop_duplicate_rows, split_features_target, split_dev_test
from src.model import build_pipeline
from src.evaluate import build_scorers, cross_validate_pipeline, cv_report, oof_classification_report, fairness_report
from src.tuning import tune_pipeline, nested_cross_validate, tuning_report
from src.results import save_run, save_scores


def load_config() -> dict:
    # usa "config.yaml" por defeito
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    config = load_config()
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]

    train_path = config["data"].get("train_path") or config["data"]["path"]
    test_path = config["data"].get("test_path")
    
    df = load_data(train_path)
    df_clean = clean_dataset(df, config["diagnostics"])
    df_clean = drop_duplicate_rows(df_clean, id_column=config["data"].get("id_column")) # only on train

    print(df_clean.columns.tolist())

    if config["preprocessing"].get("add_engineered_features", False):
       df_clean = add_engineered_features(df_clean)

    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    X, y, extras = split_features_target(df_clean, config["data"], mnar_sources)

    if test_path:
    # Adult Income (2 files) 
        X_dev, y_dev, extras_dev = X, y, extras
        df_test = load_data(test_path)
        df_test_clean = clean_dataset(df_test, config["diagnostics"])
        # split_features_target returns (X, y, extras). 
        # adult_new.csv does not have the target column, y_test will be automatically None.
        X_test, y_test, extras_test = split_features_target(df_test_clean, config["data"], mnar_sources)
    
    else:
    # COMPAS (1 file)
     # week 4: the final test set is set aside HERE and never used again in this script.
    # Every decision from now on (preprocessing, model, hyperparameters) is made on the
    # development set only. The test set is used only for the final assessment.
        X_dev, X_test, y_dev, y_test, extras_dev, extras_test = split_dev_test(
            X, y, extras,
            test_size=config["split"]["test_size"],
            random_state=config["split"]["random_state"],
        )


    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedKFold(n_splits=cv_config["n_splits"], shuffle=shuffle,
                         random_state=cv_config.get("random_state") if shuffle else None)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)

    n_jobs = cv_config.get("n_jobs", 1)

    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    anomaly_config = config.get("anomaly") or {}
    anomaly_method = anomaly_config.get("method", "none")
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV   |   feature selection: "
          f"{'min_votes ' + str(selection_config.get('min_votes', 2)) if selection_enabled else 'off'}   |   "
          f"numeric imputer: {config['preprocessing'].get('imputation', {}).get('numeric_strategy', 'median')}   |   "
          f"anomaly score: {anomaly_method}")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")       # deleted at the end of the run
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config, memory=cache_dir,
                              anomaly_config=anomaly_config)
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)

    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from config.yaml: {config['model'].get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
        search_space = dict(search_spaces[model_type])
        if selection_enabled:
            search_space.update(selection_config.get("search_space") or {})
        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = StratifiedKFold(n_splits=tuning_config["n_splits"], shuffle=True, random_state=tuning_seed)

        # Honest estimate on the same outer folds; its out-of-fold predictions feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ...", flush=True)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
            search_space, n_trials, tuning_seed, n_jobs=n_jobs,
        )
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                  else f"    {name.replace('model__', ''):<20s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    report += "\n\n" + oof_classification_report(y_dev, oof_proba)
    report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"])

    pipeline.fit(X_dev, y_dev)
    if anomaly_method == "none":
        anomaly_report = (
            "Reoffending among the most unusual development rows: not available "
            "(anomaly method is 'none'; no anomaly scores were produced)."
        )
    else:
        anomaly_step = pipeline.named_steps["anomaly"]
        if anomaly_method == "lof":
            anomaly_scores = -anomaly_step.detector_.negative_outlier_factor_
        else:
            prepared = pipeline.named_steps["prep"].transform(X_dev)
            anomaly_scores = anomaly_step.transform(prepared)[:, -1]

        labels = y_dev.to_numpy()
        top_count = int(np.ceil(0.05 * len(labels)))
        top_indices = np.argsort(-anomaly_scores)[:top_count]
        top_mask = np.zeros(len(labels), dtype=bool)
        top_mask[top_indices] = True
        top_labels, other_labels = labels[top_mask], labels[~top_mask]
        anomaly_report = (
            f"Reoffending among the most unusual development rows (method={anomaly_method}):\n"
            f"Top 5%: {int(top_labels.sum())}/{len(top_labels)} "
            f"({top_labels.mean():.2%})\n"
            f"Other 95%: {int(other_labels.sum())}/{len(other_labels)} "
            f"({other_labels.mean():.2%})"
        )
    print(f"\n{anomaly_report}")
    report += f"\n\n{anomaly_report}\n"

    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."

    # For Adult Income Dataset prediction:
    if test_path and y_test is None:
        y_test_proba = pipeline.predict_proba(X_test)[:, 1]
        y_test_pred = (y_test_proba >= 0.5).astype(int)

        id_col = config["diagnostics"].get("id_column", "id")
        test_ids = df_test[id_col].values if id_col in df_test.columns else df_test.index

        predictions_df = pd.DataFrame({
            "id": test_ids,
            "probability": y_test_proba,
            "prediction": y_test_pred,
        })
        results_dir = config.get("output", {}).get("results_dir", "results")
        os.makedirs(results_dir, exist_ok=True)
        pred_file = f"{results_dir}/predictions.csv"
        predictions_df.to_csv(f"{results_dir}/predictions_{run}_{model_type}.csv", index=False)
        print(f"Predictions saved to '{pred_file}' ({len(predictions_df)} rows).")

    if selection_enabled:
        all_features = pipeline.named_steps["prep"].get_feature_names_out()
        if "anomaly" in pipeline.named_steps:
            all_features = pipeline.named_steps["anomaly"].get_feature_names_out(all_features)
        kept = pipeline.named_steps["select"].get_feature_names_out(all_features)
        refit += f"\nFeatures kept: {len(kept)} of {len(all_features)}: {', '.join(kept)}"
    report += "\n" + refit + "\n"

    row = {"run": run, "data": train_path, "model": model_type, "tuned": tuning_enabled,
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "imputer": config["preprocessing"].get("imputation", {}).get("numeric_strategy", "median"),
           "anomaly": anomaly_method,
           "feature_selection": (f"min_votes {pipeline.named_steps['select'].min_votes}" if selection_enabled else "off"),
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "imputer", "anomaly", "feature_selection", "mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    explain_config = config.get("explain") or {}
    if explain_config.get("enabled", False):
        print("\nExplaining the final model ... (permutation importance refits it on each fold)", flush=True)
        explain_dir = os.path.join(config.get("output", {}).get("results_dir", "results"), f"explain_{run}")
        explanations = explain_global(pipeline, X_dev, y_dev, cv, config, explain_dir)
        id_column = config["diagnostics"]["id_column"]
        ids = df_clean.loc[X_dev.index, id_column]
        rows = X_dev[ids.isin(explain_config.get("ids") or []).to_numpy()]
        rows.index = ids[rows.index]
        explanations += explain_rows(pipeline, X_dev, rows, config, explain_dir)
        print(explanations)
        report += explanations

    shutil.rmtree(cache_dir, ignore_errors=True)
    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)

    # predict.py needs the model to be saved in a known location, so we save it here too.
    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder was deleted; the saved model doesn't need it
    joblib.dump(pipeline, model_path)
    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}"
          f"\nModel saved for predict.py: {model_path}")

if __name__ == "__main__":
    main()