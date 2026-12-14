"""Phase 5: Recording-grouped cross-validation, model comparison, final refit, and evaluation.

Compares Random Forest, Extra Trees, SVC (RBF), and XGBoost across 1s and 2s windows
and across 152 base vs. 222 engineered self-contained features using strict
StratifiedGroupKFold(n_splits=4) on the 16 development recordings (H1-H8, D1-D8).
Also trains an unsupervised Isolation Forest strictly on Healthy development windows
(H1-H8) as an out-of-distribution / anomaly benchmark.

Evaluates once on the 4 held-out test recordings (H9, H10, D9, D10) and saves
models, metadata, metrics JSON, and evaluation figures.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
    _XGBOOST_ERROR = None
except Exception as _xgb_exc:  # e.g. missing libomp.dylib on macOS
    XGBClassifier = None  # type: ignore[assignment]
    _XGBOOST_AVAILABLE = False
    _lines = [ln.strip() for ln in str(_xgb_exc).splitlines() if ln.strip()]
    _XGBOOST_ERROR = _lines[0] if _lines else repr(_xgb_exc)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import AMP_FLOOR, CHANNELS, FEATURE_NAMES as BASE_152_FEATURES, SAMPLING_RATE_HZ, WINDOW_CONFIGS
from src.feature_engineering import SELF_CONTAINED_FEATURE_NAMES

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

DEV_RECORDINGS = {f"H{i}" for i in range(1, 9)} | {f"D{i}" for i in range(1, 9)}
TEST_RECORDINGS = {"H9", "H10", "D9", "D10"}
HEALTHY_DEV_RECORDINGS = {f"H{i}" for i in range(1, 9)}
DIAGNOSTIC_STATS = ("rms", "kurtosis_excess", "crest_factor")


def _build_candidate_factories() -> dict[str, callable]:
    factories: dict[str, callable] = {
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "ExtraTrees": lambda: ExtraTreesClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "SVM_RBF": lambda: SVC(
            C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=42
        ),
        "GradientBoosting": lambda: GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=42
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=200, max_depth=4, learning_rate=0.05, random_state=42
        ),
    }
    if _XGBOOST_AVAILABLE and XGBClassifier is not None:
        factories["XGBoost"] = lambda: XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    return factories


def _make_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("variance_threshold", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, object]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _compute_recording_metrics(df_meta: pd.DataFrame, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, object]:
    tmp = df_meta[["recording_id", "label"]].copy()
    tmp["prob"] = y_prob
    tmp["pred"] = (y_prob >= threshold).astype(int)
    rec = tmp.groupby("recording_id", sort=False).agg(
        label=("label", "first"),
        mean_prob=("prob", "mean"),
        vote_frac=("pred", "mean"),
    )
    y_true_r = rec["label"].to_numpy(dtype=int)
    prob_r = rec["mean_prob"].to_numpy(dtype=float)
    primary = _compute_metrics(y_true_r, prob_r, threshold=threshold)
    vote_pred = (rec["vote_frac"].to_numpy(dtype=float) >= 0.5).astype(int)
    vote_acc = float(accuracy_score(y_true_r, vote_pred))
    per_rec = {
        rid: {
            "true_label": int(row["label"]),
            "mean_prob": round(float(row["mean_prob"]), 6),
            "vote_frac_damaged": round(float(row["vote_frac"]), 4),
            "pred_label_mean_prob": int(row["mean_prob"] >= threshold),
        }
        for rid, row in rec.iterrows()
    }
    return {
        "primary_mean_prob": primary,
        "secondary_majority_vote_accuracy": vote_acc,
        "per_recording": per_rec,
    }


def _compute_healthy_baseline(df_healthy: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    baseline: dict[str, dict[str, dict[str, float]]] = {}
    for ch in CHANNELS:
        baseline[ch] = {}
        for stat in DIAGNOSTIC_STATS:
            col = f"{ch}_{stat}"
            vals = df_healthy[col].to_numpy(dtype=np.float64)
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1))
            baseline[ch][stat] = {"mean": mu, "std": max(sd, AMP_FLOOR)}
    return baseline


def _evaluate_iforest_cv(dev_df: pd.DataFrame, feature_cols: list[str], cv_splits: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, object]:
    """Train IsolationForest ONLY on Healthy windows inside each fold and score OOF windows."""
    oof_scores = np.zeros(len(dev_df), dtype=float)
    y_dev = dev_df["label"].to_numpy(dtype=int)
    x_dev = dev_df[feature_cols].to_numpy(dtype=np.float64)

    for tr_idx, va_idx in cv_splits:
        healthy_tr = tr_idx[y_dev[tr_idx] == 0]
        pipe = Pipeline(
            [
                ("variance_threshold", VarianceThreshold(threshold=0.0)),
                ("scaler", StandardScaler()),
                ("iforest", IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)),
            ]
        )
        pipe.fit(x_dev[healthy_tr])
        # Negate score_samples so higher = more anomalous
        oof_scores[va_idx] = -pipe.score_samples(x_dev[va_idx])

    # Threshold calibrated strictly on Healthy OOF 95th percentile
    healthy_oof_scores = oof_scores[y_dev == 0]
    thr_p95 = float(np.percentile(healthy_oof_scores, 95.0))
    y_pred = (oof_scores >= thr_p95).astype(int)
    cm = confusion_matrix(y_dev, y_pred, labels=[0, 1])
    return {
        "roc_auc": float(roc_auc_score(y_dev, oof_scores)),
        "pr_auc": float(average_precision_score(y_dev, oof_scores)),
        "healthy_p95_threshold": thr_p95,
        "accuracy_at_p95": float(accuracy_score(y_dev, y_pred)),
        "precision_at_p95": float(precision_score(y_dev, y_pred, zero_division=0)),
        "recall_at_p95": float(recall_score(y_dev, y_pred, zero_division=0)),
        "f1_at_p95": float(f1_score(y_dev, y_pred, zero_division=0)),
        "confusion_matrix_at_p95": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }


def _extract_feature_importance(pipe: Pipeline, feature_cols: list[str]) -> list[dict[str, float]]:
    vt = pipe.named_steps["variance_threshold"]
    kept_mask = vt.get_support()
    kept_names = [name for name, keep in zip(feature_cols, kept_mask) if keep]
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
    elif hasattr(model, "coef_"):
        imps = np.abs(model.coef_).ravel()
    else:
        return []
    pairs = sorted(zip(kept_names, imps), key=lambda x: x[1], reverse=True)
    return [{"feature": name, "importance": float(val)} for name, val in pairs]


def run_training_and_evaluation() -> dict[str, object]:
    """Execute Phase 5 CV comparison, single final refit, and single held-out evaluation."""
    factories = _build_candidate_factories()
    sgkf = StratifiedGroupKFold(n_splits=4)

    cv_records: list[dict[str, object]] = []
    feature_sets = {
        "base_152": list(BASE_152_FEATURES),
        "engineered_222": list(SELF_CONTAINED_FEATURE_NAMES),
    }

    datasets_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for cfg_name in WINDOW_CONFIGS:
        df = pd.read_csv(PROCESSED_DIR / f"features_engineered_{cfg_name}.csv")
        dev_df = df[df["recording_id"].isin(DEV_RECORDINGS)].reset_index(drop=True)
        test_df = df[df["recording_id"].isin(TEST_RECORDINGS)].reset_index(drop=True)
        datasets_cache[cfg_name] = (dev_df, test_df)

    # 1. Run 4-fold recording-grouped CV strictly on the 16 development recordings
    iforest_cv_summary: dict[str, object] = {}
    for cfg_name in WINDOW_CONFIGS:
        dev_df, _ = datasets_cache[cfg_name]
        y_dev = dev_df["label"].to_numpy(dtype=int)
        groups_dev = dev_df["recording_id"].to_numpy()
        splits = list(sgkf.split(dev_df, y_dev, groups_dev))

        for feat_key, feat_cols in feature_sets.items():
            x_dev = dev_df[feat_cols].to_numpy(dtype=np.float64)
            iforest_cv_summary[f"{cfg_name}_{feat_key}"] = _evaluate_iforest_cv(dev_df, feat_cols, splits)

            for model_name, factory in factories.items():
                t0 = time.perf_counter()
                oof_probs = np.zeros(len(dev_df), dtype=float)
                for tr_idx, va_idx in splits:
                    pipe = _make_pipeline(factory())
                    pipe.fit(x_dev[tr_idx], y_dev[tr_idx])
                    oof_probs[va_idx] = pipe.predict_proba(x_dev[va_idx])[:, 1]
                elapsed = time.perf_counter() - t0

                win_m = _compute_metrics(y_dev, oof_probs, threshold=0.5)
                rec_m = _compute_recording_metrics(dev_df, oof_probs, threshold=0.5)
                cv_records.append(
                    {
                        "window_config": cfg_name,
                        "feature_set": feat_key,
                        "n_features": len(feat_cols),
                        "model": model_name,
                        "cv_time_sec": round(elapsed, 3),
                        "window_metrics": win_m,
                        "recording_metrics": rec_m,
                    }
                )
                print(
                    f"[CV {cfg_name} | {feat_key} | {model_name}] "
                    f"win_acc={win_m['accuracy']:.4f}, win_f1={win_m['f1']:.4f}, "
                    f"win_auc={win_m['roc_auc']:.4f}, rec_acc={rec_m['primary_mean_prob']['accuracy']:.4f}"
                )

    # 2. Select winning configuration strictly from development CV metrics
    # On exact CV ties, prefer: higher recording F1 -> higher window F1 -> higher ROC-AUC ->
    # 1s window (2x finer resolution & smaller upload) -> engineered_222 -> RandomForest (interpretable + fast)
    model_priority = {
        "RandomForest": 5,
        "XGBoost": 4,
        "GradientBoosting": 3,
        "HistGradientBoosting": 3,
        "ExtraTrees": 2,
        "SVM_RBF": 1,
    }
    best_cv = max(
        cv_records,
        key=lambda r: (
            round(r["recording_metrics"]["primary_mean_prob"]["f1"], 6),
            round(r["window_metrics"]["f1"], 6),
            round(r["window_metrics"]["roc_auc"], 6),
            1 if r["window_config"] == "1s" else 0,
            1 if r["feature_set"] == "engineered_222" else 0,
            model_priority.get(r["model"], 0),
        ),
    )

    win_cfg = best_cv["window_config"]
    win_feat_key = best_cv["feature_set"]
    win_model_name = best_cv["model"]
    win_feat_cols = feature_sets[win_feat_key]
    win_samples = WINDOW_CONFIGS[win_cfg]

    print(f"\nSelected from Dev CV: window={win_cfg} ({win_samples}), features={win_feat_key}, model={win_model_name}")

    # 3. Single Final Refit on all 16 development recordings (H1-H8, D1-D8)
    dev_df, test_df = datasets_cache[win_cfg]
    x_dev_final = dev_df[win_feat_cols].to_numpy(dtype=np.float64)
    y_dev_final = dev_df["label"].to_numpy(dtype=int)
    x_test_final = test_df[win_feat_cols].to_numpy(dtype=np.float64)
    y_test_final = test_df["label"].to_numpy(dtype=int)

    # Refit all 4 candidate models on dev for transparent held-out comparison + feature importance
    # NOTE: Selection was already locked from Dev CV above!
    final_models_test_eval: dict[str, object] = {}
    roc_curves_test: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    best_pipeline = None
    best_test_probs = None

    for m_name, factory in factories.items():
        pipe = _make_pipeline(factory())
        pipe.fit(x_dev_final, y_dev_final)
        test_probs = pipe.predict_proba(x_test_final)[:, 1]
        win_test_m = _compute_metrics(y_test_final, test_probs, threshold=0.5)
        rec_test_m = _compute_recording_metrics(test_df, test_probs, threshold=0.5)
        imp = _extract_feature_importance(pipe, win_feat_cols)

        final_models_test_eval[m_name] = {
            "window_metrics": win_test_m,
            "recording_metrics": rec_test_m,
            "top_20_features": imp[:20],
        }
        fpr, tpr, _ = roc_curve(y_test_final, test_probs)
        roc_curves_test[m_name] = (fpr, tpr, win_test_m["roc_auc"])

        if m_name == win_model_name:
            best_pipeline = pipe
            best_test_probs = test_probs

    assert best_pipeline is not None and best_test_probs is not None

    # Refit unsupervised Isolation Forest strictly on Healthy dev recordings (H1-H8)
    healthy_dev_mask = dev_df["recording_id"].isin(HEALTHY_DEV_RECORDINGS).to_numpy()
    x_healthy_dev = x_dev_final[healthy_dev_mask]
    iforest_pipe = Pipeline(
        [
            ("variance_threshold", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            ("iforest", IsolationForest(n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1)),
        ]
    )
    iforest_pipe.fit(x_healthy_dev)
    healthy_dev_scores = -iforest_pipe.score_samples(x_healthy_dev)
    iforest_thr_p95 = float(np.percentile(healthy_dev_scores, 95.0))
    iforest_thr_p99 = float(np.percentile(healthy_dev_scores, 99.0))
    iforest_test_scores = -iforest_pipe.score_samples(x_test_final)
    iforest_test_pred = (iforest_test_scores >= iforest_thr_p95).astype(int)
    cm_if = confusion_matrix(y_test_final, iforest_test_pred, labels=[0, 1])
    iforest_test_eval = {
        "healthy_p95_threshold": iforest_thr_p95,
        "healthy_p99_threshold": iforest_thr_p99,
        "roc_auc": float(roc_auc_score(y_test_final, iforest_test_scores)),
        "pr_auc": float(average_precision_score(y_test_final, iforest_test_scores)),
        "accuracy_at_p95": float(accuracy_score(y_test_final, iforest_test_pred)),
        "precision_at_p95": float(precision_score(y_test_final, iforest_test_pred, zero_division=0)),
        "recall_at_p95": float(recall_score(y_test_final, iforest_test_pred, zero_division=0)),
        "f1_at_p95": float(f1_score(y_test_final, iforest_test_pred, zero_division=0)),
        "confusion_matrix_at_p95": {"tn": int(cm_if[0, 0]), "fp": int(cm_if[0, 1]), "fn": int(cm_if[1, 0]), "tp": int(cm_if[1, 1])},
    }

    # Compute Healthy baseline strictly from H1-H8
    healthy_baseline = _compute_healthy_baseline(dev_df[healthy_dev_mask])

    # Save models and metadata
    joblib.dump(best_pipeline, MODELS_DIR / "best_pipeline.joblib")
    joblib.dump(iforest_pipe, MODELS_DIR / "isolation_forest_healthy.joblib")

    metadata = {
        "selected_window_config": win_cfg,
        "window_samples": int(win_samples),
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "selected_feature_set": win_feat_key,
        "n_features": len(win_feat_cols),
        "feature_names": win_feat_cols,
        "selected_model": win_model_name,
        "xgboost_available": _XGBOOST_AVAILABLE,
        "xgboost_unavailable_reason": _XGBOOST_ERROR,
        "class_labels": {"0": "Healthy", "1": "Damaged (Potential Anomaly)"},
        "decision_threshold": 0.5,
        "dev_recordings": sorted(DEV_RECORDINGS),
        "test_recordings": sorted(TEST_RECORDINGS),
        "healthy_baseline_recordings": sorted(HEALTHY_DEV_RECORDINGS),
        "healthy_baseline_stats": healthy_baseline,
        "iforest_thresholds": {
            "p95_warning": iforest_thr_p95,
            "p99_anomaly": iforest_thr_p99,
            "healthy_dev_min": float(np.min(healthy_dev_scores)),
            "healthy_dev_max": float(np.max(healthy_dev_scores)),
        },
        "selected_model_dev_cv": best_cv,
        "selected_model_heldout_test": final_models_test_eval[win_model_name],
        "iforest_heldout_test": iforest_test_eval,
        "all_models_heldout_test": final_models_test_eval,
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    fpr_if, tpr_if, _ = roc_curve(y_test_final, iforest_test_scores)
    roc_curves_test["IsolationForest (Unsup.)"] = (fpr_if, tpr_if, iforest_test_eval["roc_auc"])

    all_cv = {
        "xgboost_available": _XGBOOST_AVAILABLE,
        "xgboost_unavailable_reason": _XGBOOST_ERROR,
        "cv_records": cv_records,
        "iforest_cv_summary": iforest_cv_summary,
        "selected_cv_record": best_cv,
        "heldout_test_results": final_models_test_eval,
        "iforest_heldout_test": iforest_test_eval,
        "roc_curves_heldout_test": {
            name: {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "roc_auc": float(auc_val)}
            for name, (fpr, tpr, auc_val) in roc_curves_test.items()
        },
    }
    (MODELS_DIR / "all_models_cv_results.json").write_text(json.dumps(all_cv, indent=2), encoding="utf-8")

    # Generate Evaluation Figures
    # 1. Model Comparison Bar Chart (Dev CV vs Test for selected window & feature set)
    sub_cv = [r for r in cv_records if r["window_config"] == win_cfg and r["feature_set"] == win_feat_key]
    comp_rows = []
    for r in sub_cv:
        m_name = r["model"]
        comp_rows.append({"Model": m_name, "Split": "4-Fold Dev CV", "F1": r["window_metrics"]["f1"], "ROC-AUC": r["window_metrics"]["roc_auc"], "Accuracy": r["window_metrics"]["accuracy"]})
        tm = final_models_test_eval[m_name]["window_metrics"]
        comp_rows.append({"Model": m_name, "Split": "Held-Out Test", "F1": tm["f1"], "ROC-AUC": tm["roc_auc"], "Accuracy": tm["accuracy"]})
    comp_rows.append({"Model": "IsolationForest (Unsup.)", "Split": "4-Fold Dev CV", "F1": iforest_cv_summary[f"{win_cfg}_{win_feat_key}"]["f1_at_p95"], "ROC-AUC": iforest_cv_summary[f"{win_cfg}_{win_feat_key}"]["roc_auc"], "Accuracy": iforest_cv_summary[f"{win_cfg}_{win_feat_key}"]["accuracy_at_p95"]})
    comp_rows.append({"Model": "IsolationForest (Unsup.)", "Split": "Held-Out Test", "F1": iforest_test_eval["f1_at_p95"], "ROC-AUC": iforest_test_eval["roc_auc"], "Accuracy": iforest_test_eval["accuracy_at_p95"]})
    comp_df = pd.DataFrame(comp_rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(data=comp_df, x="Model", y="F1", hue="Split", ax=axes[0])
    axes[0].set_title(f"Model F1-Score Comparison ({win_cfg}, {win_feat_key})")
    axes[0].set_ylim(0, 1.08)
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(data=comp_df, x="Model", y="ROC-AUC", hue="Split", ax=axes[1])
    axes[1].set_title(f"Model ROC-AUC Comparison ({win_cfg}, {win_feat_key})")
    axes[1].set_ylim(0, 1.08)
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "09_model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix & Top-15 Feature Importance for Selected Model
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    cm_best = final_models_test_eval[win_model_name]["window_metrics"]["confusion_matrix"]
    cm_mat = np.array([[cm_best["tn"], cm_best["fp"]], [cm_best["fn"], cm_best["tp"]]])
    sns.heatmap(cm_mat, annot=True, fmt="d", cmap="Blues", xticklabels=["Healthy", "Damaged"], yticklabels=["Healthy", "Damaged"], ax=axes[0])
    axes[0].set_title(f"{win_model_name} Held-Out Test Confusion Matrix (240 Windows)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True Label")

    top15 = pd.DataFrame(final_models_test_eval[win_model_name]["top_20_features"][:15]).iloc[::-1]
    axes[1].barh(top15["feature"], top15["importance"], color="#0EA5E9")
    axes[1].set_title(f"{win_model_name} Top 15 Feature Importances")
    axes[1].set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "10_confusion_and_importance.png", dpi=150)
    plt.close(fig)

    print("\nPhase 5 training & evaluation complete. Artifacts saved to models/ and reports/figures/.")
    return metadata


if __name__ == "__main__":
    run_training_and_evaluation()
