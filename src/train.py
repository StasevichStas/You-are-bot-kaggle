from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold

EXCLUDE_COLS = {"dialog_id", "participant_index", "is_bot", "ID"}


@dataclass
class TrainResult:
    oof_log_loss: float
    mean_fold_log_loss: float
    mean_best_iteration: float
    feature_cols: list[str]
    oof_preds: np.ndarray
    test_preds: np.ndarray
    submission: pd.DataFrame
    submission_path: Path


def resolve_feature_cols(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    selected: Iterable[str] | None = None,
    drop_cols: Iterable[str] | None = None,
) -> list[str]:
    selected_set = set(selected) if selected is not None else None
    drop_set = set(drop_cols) if drop_cols else set()
    test_cols = set(test_df.columns)

    feature_cols = [
        c for c in train_df.columns
        if c not in EXCLUDE_COLS
        and c in test_cols
        and c not in drop_set
        and (selected_set is None or c in selected_set)
    ]
    if not feature_cols:
        raise ValueError("Список признаков пуст после фильтрации.")
    return feature_cols


def train_catboost_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_test: pd.DataFrame,
    run_name: str = "baseline+PPL+TF-IDF+shap95+delcorr_v3",
    description: str = "начало",
    selected_features: Iterable[str] | None = None,
    drop_features: Iterable[str] | None = None,
    n_splits: int = 5,
    iterations: int = 1500,
    learning_rate: float = 0.04,
    depth: int = 5,
    early_stopping_rounds: int = 100,
    random_seed: int = 42,
    clip_eps: float = 1e-6,
    artifacts_dir: str | Path = "artifacts/runs",
    submission_path: str | Path = "submission.csv",
    log_submission_artifact: bool = False,
) -> TrainResult:
    drop_features = set(drop_features) if drop_features else set()
    feature_cols = resolve_feature_cols(
        train_df=train_df,
        test_df=test_df,
        selected=selected_features,
        drop_cols=drop_features,
    )
    print(f"Число признаков: {len(feature_cols)}")

    X = train_df[feature_cols]
    y = train_df["is_bot"].astype(int).to_numpy()
    groups = train_df["dialog_id"].to_numpy()
    X_test = test_df[feature_cols]

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)

    cb_params = {
        "iterations": iterations,
        "learning_rate": learning_rate,
        "depth": depth,
        "early_stopping_rounds": early_stopping_rounds,
        "n_splits": n_splits,
        "random_seed": random_seed,
        "feature_count": len(feature_cols),
    }

    oof_preds = np.zeros(len(train_df), dtype=float)
    test_preds = np.zeros(len(test_df), dtype=float)

    run_artifacts_dir = Path(artifacts_dir) / run_name
    run_artifacts_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_artifacts_dir / "run_config.json"

    sub_out_path = Path(submission_path)
    sub_out_path.parent.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=run_name, description=description):
        mlflow.log_params(cb_params)

        run_config = {
            "run_name": run_name,
            "description": description,
            "cb_params": cb_params,
            "dropped_features": sorted(set(drop_features)),
            "feature_cols": feature_cols,
        }
        config_path.write_text(
            json.dumps(run_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        mlflow.log_artifact(str(config_path))

        fold_losses: list[float] = []
        best_iters: list[int] = []

        for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups), start=1):
            X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
            X_va, y_va = X.iloc[va_idx], y[va_idx]

            model = CatBoostClassifier(
                iterations=iterations,
                learning_rate=learning_rate,
                depth=depth,
                loss_function="Logloss",
                eval_metric="Logloss",
                random_seed=random_seed + fold,
                verbose=300,
            )
            model.fit(
                X_tr,
                y_tr,
                eval_set=(X_va, y_va),
                early_stopping_rounds=early_stopping_rounds,
                verbose=False,
            )

            val_pred = model.predict_proba(X_va)[:, 1]
            oof_preds[va_idx] = val_pred
            fold_loss = float(log_loss(y_va, val_pred))
            best_iter = int(model.get_best_iteration())

            fold_losses.append(fold_loss)
            best_iters.append(best_iter)

            mlflow.log_metric("fold_log_loss", fold_loss, step=fold)
            mlflow.log_metric("best_iteration", best_iter, step=fold)
            print(f"Fold {fold} LogLoss: {fold_loss:.5f} (best_iter={best_iter})")

            test_preds += model.predict_proba(X_test)[:, 1] / n_splits

        cv_loss = float(log_loss(y, oof_preds))
        mean_fold_loss = float(np.mean(fold_losses))
        mean_best_iter = float(np.mean(best_iters))

        mlflow.log_metric("oof_log_loss", round(cv_loss, 5))
        mlflow.log_metric("mean_fold_log_loss", mean_fold_loss)
        mlflow.log_metric("mean_best_iteration", mean_best_iter)
        print(f"\n>>> OOF LogLoss ({n_splits}-fold StratifiedGroupKFold): {cv_loss:.5f}")

        test_preds_clipped = np.clip(test_preds, clip_eps, 1.0 - clip_eps)
        pred_df = pd.DataFrame({"ID": test_df["ID"], "is_bot": test_preds_clipped})
        sub = y_test[["ID"]].merge(pred_df, on="ID", how="left")

        assert sub["is_bot"].isna().sum() == 0, "Есть NaN в предсказаниях!"
        assert len(sub) == len(y_test), "Не совпадает число строк с y_test.csv!"
        assert ((sub["is_bot"] > 0.0) & (sub["is_bot"] < 1.0)).all(), (
            "Вероятности должны быть строго внутри (0, 1)!"
        )

        sub.to_csv(sub_out_path, index=False)
        if log_submission_artifact:
            mlflow.log_artifact(str(sub_out_path))

    return TrainResult(
        oof_log_loss=cv_loss,
        mean_fold_log_loss=mean_fold_loss,
        mean_best_iteration=mean_best_iter,
        feature_cols=feature_cols,
        oof_preds=oof_preds,
        test_preds=test_preds,
        submission=sub,
        submission_path=sub_out_path,
    )