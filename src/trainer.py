import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

# Umożliwia uruchomienie zarówno przez `python -m src.trainer`, jak i `python src/trainer.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    BATCH_SIZE,
    BLS_CACHE_PATH,
    BLS_MAX_EVAL_SAMPLES,
    CV_RESULTS_PATH,
    EPOCHS,
    MODEL_SAVE_PATH,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_SEED,
)
from src.data_processor import load_full_kaggle_dataset, prepare_fold_data
from src.model_builder import BLSBaselineClassifier, build_cnn_model
from src.visualizer import (
    plot_cnn_vs_bls_case_studies,
    plot_confusion_matrices,
    plot_pr_curve_comparison,
    plot_training_history,
)


def find_optimal_threshold_by_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Wyznacza próg decyzyjny maksymalizujący F1-score na podstawie krzywej Precision-Recall."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_predictions(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Wylicza zestawienie kluczowych metryk (PR-AUC, Recall, Precision, F1, ROC-AUC)."""
    preds = (scores >= threshold).astype(np.int32)
    return {
        "preds": preds,
        "threshold": float(threshold),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else 0.0,
    }


def aggregate_cv_metrics(fold_metrics: list[dict]) -> dict[str, dict[str, float]]:
    """Oblicza średnią i odchylenie standardowe (ddof=1) metryk ze wszystkich foldów CV."""
    keys = ("pr_auc", "recall", "precision", "f1", "roc_auc", "threshold")
    ddof = 1 if len(fold_metrics) > 1 else 0
    summary = {}
    for key in keys:
        vals = np.array([m[key] for m in fold_metrics], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=ddof)),
        }
    return summary


def compute_or_load_bls_scores(
    X_all_raw: np.ndarray, bls_classifier: BLSBaselineClassifier
) -> np.ndarray:
    """
    Oblicza ciągłe wyniki SDE dla metody BLS raz dla całego zbioru (z cache na dysku).
    BLS działa niezależnie na każdej krzywej blasku, więc nie powoduje wycieku między foldami.
    """
    if BLS_CACHE_PATH.exists():
        cached = np.load(BLS_CACHE_PATH)
        if cached.shape == (len(X_all_raw),):
            return cached.astype(np.float32)

    scores = bls_classifier.score_dataset(X_all_raw)
    np.save(BLS_CACHE_PATH, scores)
    return scores


def print_short_summary(
    cnn_summary: dict[str, dict[str, float]],
    bls_summary: dict[str, dict[str, float]],
    total_stars: int,
    total_planets: int,
    n_splits: int,
) -> None:
    """Wypisuje krótkie, zbiorcze podsumowanie wyników CV (średnia ± std)."""
    print(f"\nPodsumowanie {n_splits}-fold CV ({total_stars} gwiazd, {total_planets} planet):")
    print(f"{'Metryka':<12} | {'1D-CNN (mean ± std)':<21} | {'BLS (mean ± std)':<21}")
    print("-" * 60)
    for key, label in (
        ("pr_auc", "PR-AUC"),
        ("recall", "Recall"),
        ("precision", "Precision"),
        ("f1", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ):
        c_m, c_s = cnn_summary[key]["mean"], cnn_summary[key]["std"]
        b_m, b_s = bls_summary[key]["mean"], bls_summary[key]["std"]
        print(f"{label:<12} | {c_m:.4f} ± {c_s:.4f}       | {b_m:.4f} ± {b_s:.4f}")


def run_training_and_comparison() -> None:
    X_all_raw, y_all = load_full_kaggle_dataset()

    if BLS_MAX_EVAL_SAMPLES is not None and BLS_MAX_EVAL_SAMPLES < len(y_all):
        pos_idx = np.where(y_all == 1)[0]
        neg_idx = np.where(y_all == 0)[0]
        rng = np.random.default_rng(RANDOM_SEED)
        n_neg = max(BLS_MAX_EVAL_SAMPLES - len(pos_idx), 1)
        chosen_neg = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
        subset_idx = np.sort(np.concatenate([pos_idx, chosen_neg]))
        X_all_raw = X_all_raw[subset_idx]
        y_all = y_all[subset_idx]

    total_stars = len(y_all)
    total_planets = int(np.sum(y_all))

    bls_classifier = BLSBaselineClassifier()
    bls_all_scores = compute_or_load_bls_scores(X_all_raw, bls_classifier)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)

    oof_cnn_probs = np.zeros(total_stars, dtype=np.float32)
    oof_cnn_preds = np.zeros(total_stars, dtype=np.int32)
    oof_bls_preds = np.zeros(total_stars, dtype=np.int32)

    cnn_fold_metrics: list[dict] = []
    bls_fold_metrics: list[dict] = []
    fold_histories: list[dict] = []
    fold_pr_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    best_overall_val_pr_auc = -1.0

    for fold_idx, (train_val_idx, test_idx) in enumerate(skf.split(X_all_raw, y_all), start=1):
        print(f"Fold {fold_idx}/{N_SPLITS}...", end=" ", flush=True)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(RANDOM_SEED + fold_idx)

        fold_data = prepare_fold_data(
            X_all_raw, y_all, train_val_idx, test_idx, fold_idx=fold_idx
        )
        X_train, y_train = fold_data["X_train_cnn"], fold_data["y_train"]
        X_val, y_val = fold_data["X_val_cnn"], fold_data["y_val"]
        X_test_cnn, y_test = fold_data["X_test_cnn"], fold_data["y_test"]
        val_global_idx = fold_data["val_global_idx"]

        classes = np.unique(y_train)
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
        class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}

        model = build_cnn_model(input_length=X_train.shape[1])
        fold_model_path = MODELS_DIR / f"cnn_exoplanet_fold_{fold_idx}.keras"

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_pr_auc",
                mode="max",
                patience=8,
                restore_best_weights=True,
                verbose=0,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_pr_auc",
                mode="max",
                factor=0.5,
                patience=4,
                min_lr=1e-5,
                verbose=0,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(fold_model_path),
                monitor="val_pr_auc",
                mode="max",
                save_best_only=True,
                verbose=0,
            ),
        ]

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=class_weight_dict,
            callbacks=callbacks,
            verbose=0,
        )
        fold_histories.append(history.history)

        best_fold_val_pr = float(np.max(history.history.get("val_pr_auc", [0.0])))
        if best_fold_val_pr > best_overall_val_pr_auc:
            best_overall_val_pr_auc = best_fold_val_pr
            model.save(MODEL_SAVE_PATH)

        # Próg decyzyjny dobierany WYŁĄCZNIE na zbiorze walidacyjnym foldu (dla CNN i BLS)
        val_probs = model.predict(X_val, verbose=0).ravel()
        cnn_threshold = find_optimal_threshold_by_f1(y_val, val_probs)
        cnn_test_probs = model.predict(X_test_cnn, verbose=0).ravel()
        cnn_res = evaluate_predictions(y_test, cnn_test_probs, cnn_threshold)

        bls_val_scores = bls_all_scores[val_global_idx]
        bls_threshold = find_optimal_threshold_by_f1(y_val, bls_val_scores)
        bls_test_scores = bls_all_scores[test_idx]
        bls_res = evaluate_predictions(y_test, bls_test_scores, bls_threshold)

        oof_cnn_probs[test_idx] = cnn_test_probs
        oof_cnn_preds[test_idx] = cnn_res["preds"]
        oof_bls_preds[test_idx] = bls_res["preds"]

        cnn_fold_metrics.append({k: v for k, v in cnn_res.items() if k != "preds"})
        bls_fold_metrics.append({k: v for k, v in bls_res.items() if k != "preds"})
        fold_pr_data.append((y_test, cnn_test_probs, bls_test_scores))
        print("OK")

    cnn_cv_summary = aggregate_cv_metrics(cnn_fold_metrics)
    bls_cv_summary = aggregate_cv_metrics(bls_fold_metrics)

    plot_training_history(fold_histories)
    plot_confusion_matrices(
        y_all,
        oof_cnn_preds,
        oof_bls_preds,
        title_suffix=f" ({N_SPLITS}-fold CV, OOF: {total_stars} gwiazd)",
    )
    plot_pr_curve_comparison(
        y_all,
        oof_cnn_probs,
        bls_all_scores,
        cnn_pr_auc_stats=(cnn_cv_summary["pr_auc"]["mean"], cnn_cv_summary["pr_auc"]["std"]),
        bls_pr_auc_stats=(bls_cv_summary["pr_auc"]["mean"], bls_cv_summary["pr_auc"]["std"]),
        fold_pr_data=fold_pr_data,
    )
    cases_info = plot_cnn_vs_bls_case_studies(
        X_all_raw, y_all, oof_cnn_probs, bls_all_scores, bls_classifier
    )

    cnn_tn, cnn_fp, cnn_fn, cnn_tp = confusion_matrix(y_all, oof_cnn_preds).ravel()
    bls_tn, bls_fp, bls_fn, bls_tp = confusion_matrix(y_all, oof_bls_preds).ravel()

    results_payload = {
        "dataset": {
            "total_stars": total_stars,
            "total_planets": total_planets,
            "n_splits": N_SPLITS,
        },
        "cv_summary": {
            "cnn": cnn_cv_summary,
            "bls": bls_cv_summary,
        },
        "oof_summary": {
            "cnn": {
                "pr_auc": float(average_precision_score(y_all, oof_cnn_probs)),
                "roc_auc": float(roc_auc_score(y_all, oof_cnn_probs)),
                "recall": float(recall_score(y_all, oof_cnn_preds, zero_division=0)),
                "precision": float(precision_score(y_all, oof_cnn_preds, zero_division=0)),
                "f1": float(f1_score(y_all, oof_cnn_preds, zero_division=0)),
                "confusion_matrix": {
                    "tn": int(cnn_tn),
                    "fp": int(cnn_fp),
                    "fn": int(cnn_fn),
                    "tp": int(cnn_tp),
                },
            },
            "bls": {
                "pr_auc": float(average_precision_score(y_all, bls_all_scores)),
                "roc_auc": float(roc_auc_score(y_all, bls_all_scores)),
                "recall": float(recall_score(y_all, oof_bls_preds, zero_division=0)),
                "precision": float(precision_score(y_all, oof_bls_preds, zero_division=0)),
                "f1": float(f1_score(y_all, oof_bls_preds, zero_division=0)),
                "confusion_matrix": {
                    "tn": int(bls_tn),
                    "fp": int(bls_fp),
                    "fn": int(bls_fn),
                    "tp": int(bls_tp),
                },
            },
        },
        "per_fold": {
            "cnn": cnn_fold_metrics,
            "bls": bls_fold_metrics,
        },
        "case_studies": cases_info,
    }
    CV_RESULTS_PATH.write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print_short_summary(cnn_cv_summary, bls_cv_summary, total_stars, total_planets, N_SPLITS)
    print(f"\nGotowe. Wykresy i pełne wyniki zapisano w folderze assets/ ({CV_RESULTS_PATH.name}).")


if __name__ == "__main__":
    run_training_and_comparison()
