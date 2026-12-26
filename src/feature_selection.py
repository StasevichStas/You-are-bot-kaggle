from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold


def evaluate_with_shap(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
    rsm: float = 1.0,
) -> tuple[float, pd.DataFrame, np.ndarray]:
    """
    Обучает CatBoost на StratifiedGroupKFold, считает OOF LogLoss
    и собирает лидерборд признаков по среднему |SHAP| и важности CatBoost.
    """
    X_reset = X.reset_index(drop=True)
    y_reset = pd.Series(y).reset_index(drop=True)
    groups_reset = pd.Series(groups).reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_preds = np.zeros(len(X_reset), dtype=float)
    oof_shap = np.zeros((len(X_reset), X_reset.shape[1]), dtype=float)
    cb_imp_acc = np.zeros(X_reset.shape[1], dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_reset, y_reset, groups_reset)):
        X_tr, y_tr = X_reset.iloc[tr_idx], y_reset[tr_idx]
        X_va, y_va = X_reset.iloc[va_idx], y_reset[va_idx]

        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            iterations=1500,
            learning_rate=0.04,
            depth=5,
            rsm=rsm,
            random_seed=seed + fold,
            verbose=False,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=(X_va, y_va),
            early_stopping_rounds=100,
            verbose=False,
        )

        val_prob = model.predict_proba(X_va)[:, 1]
        oof_preds[va_idx] = val_prob
        print(f"Fold {fold + 1} LogLoss: {log_loss(y_va, val_prob):.5f}")

        va_pool = Pool(X_va, y_va)
        shap_vals = model.get_feature_importance(va_pool, type="ShapValues")
        oof_shap[va_idx] = shap_vals[:, :-1]

        cb_imp = model.get_feature_importance(va_pool, type="PredictionValuesChange")
        cb_imp_acc += cb_imp / n_splits

    oof_loss = float(log_loss(y_reset, oof_preds))
    mean_abs_shap = np.mean(np.abs(oof_shap), axis=0)
    shap_sum = float(mean_abs_shap.sum())

    leaderboard = (
        pd.DataFrame(
            {
                "feature": X_reset.columns,
                "mean_abs_shap": mean_abs_shap,
                "cb_importance": cb_imp_acc,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    if shap_sum > 0:
        leaderboard["shap_share_%"] = 100.0 * leaderboard["mean_abs_shap"] / shap_sum
    else:
        leaderboard["shap_share_%"] = 0.0
    leaderboard["cum_shap_%"] = leaderboard["shap_share_%"].cumsum()

    print(f"\n>>> OOF LogLoss: {oof_loss:.5f}")
    return oof_loss, leaderboard, oof_shap


def split_features_by_shap_cum(
    leaderboard_df: pd.DataFrame,
    cum_threshold: float = 95.0,
    min_features: int = 5,
) -> tuple[list[str], list[str]]:
    """
    Делит признаки по накопительному вкладу SHAP на два списка:
    `(selected_features, dropped_features)`.
    """
    df_sorted = leaderboard_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    above = df_sorted[df_sorted["cum_shap_%"] >= cum_threshold]

    if len(above) > 0:
        cutoff_idx = int(above.index[0]) + 1
    else:
        cutoff_idx = len(df_sorted)

    k = max(min_features, min(cutoff_idx, len(df_sorted)))
    selected = df_sorted.loc[: k - 1, "feature"].tolist()
    selected_set = set(selected)
    dropped = [f for f in df_sorted["feature"].tolist() if f not in selected_set]
    return selected, dropped


def select_features_by_shap_cum(
    leaderboard_df: pd.DataFrame,
    cum_threshold: float = 95.0,
    min_features: int = 5,
) -> list[str]:
    """Обратная совместимость: возвращает только список отобранных признаков."""
    selected, _ = split_features_by_shap_cum(
        leaderboard_df=leaderboard_df,
        cum_threshold=cum_threshold,
        min_features=min_features,
    )
    return selected


def analyze_correlations(
    X: pd.DataFrame,
    leaderboard_df: pd.DataFrame | None = None,
    method: str = "pearson",
    thresh: float = 0.90,
    plot_heatmap: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Строит корреляционную матрицу, возвращает:
    - corr: матрицу корреляций
    - pairs_df: таблицу пар с |corr| >= thresh
    - drop_candidates: список кандидатов на удаление (слабейший по SHAP в паре)
    """
    num_X = X.select_dtypes(include=[np.number]).copy()
    corr = num_X.corr(method=method)

    shap_map: dict[str, float] = {}
    if leaderboard_df is not None:
        shap_map = dict(zip(leaderboard_df["feature"], leaderboard_df["mean_abs_shap"]))

    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if pd.notna(val) and abs(val) >= thresh:
                f1, f2 = cols[i], cols[j]
                s1 = shap_map.get(f1, np.nan)
                s2 = shap_map.get(f2, np.nan)

                if pd.notna(s1) and pd.notna(s2):
                    weaker = f1 if s1 < s2 else f2
                else:
                    weaker = None

                pairs.append(
                    {
                        "feat_1": f1,
                        "feat_2": f2,
                        "corr": float(val),
                        "abs_corr": float(abs(val)),
                        "shap_1": s1,
                        "shap_2": s2,
                        "weaker_by_shap": weaker,
                    }
                )

    pair_cols = [
        "feat_1",
        "feat_2",
        "corr",
        "abs_corr",
        "shap_1",
        "shap_2",
        "weaker_by_shap",
    ]
    if pairs:
        pairs_df = (
            pd.DataFrame(pairs)
            .sort_values("abs_corr", ascending=False)
            .reset_index(drop=True)
        )
    else:
        pairs_df = pd.DataFrame(columns=pair_cols)

    drop_candidates: list[str] = []
    dropped_set: set[str] = set()
    for row in pairs_df.itertuples(index=False):
        f1, f2, weaker = row.feat_1, row.feat_2, row.weaker_by_shap
        if f1 in dropped_set or f2 in dropped_set:
            continue
        candidate = weaker if weaker is not None else f2
        drop_candidates.append(candidate)
        dropped_set.add(candidate)

    if plot_heatmap:
        n = len(cols)
        fig_size = max(6, min(18, n * 0.45))
        fig, ax = plt.subplots(figsize=(fig_size, fig_size))
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(cols, rotation=90, fontsize=8)
        ax.set_yticklabels(cols, fontsize=8)
        ax.set_title(f"Correlation matrix ({method}, n={n})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.show()

    return corr, pairs_df, drop_candidates