from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_participant_tfidf_stats(
    df_msgs: pd.DataFrame,
    vectorizer: TfidfVectorizer | None = None,
    fit: bool = True,
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (3, 5),
    min_df: int = 2,
    save_path: str | Path | None = None,
) -> tuple[pd.DataFrame, TfidfVectorizer, list[str]]:
    """
    Собирает тексты по (dialog_id, participant_index), считает char n-gram TF-IDF
    и сворачивает их в числовые агрегаты + разницу со вторым собеседником.
    """
    tmp = df_msgs.sort_values(["dialog_id", "num_message"]).copy()
    text_col = "text_str" if "text_str" in tmp.columns else "text"
    tmp["text_clean"] = tmp[text_col].fillna("").astype(str).str.strip()

    spk_text = (
        tmp.groupby(["dialog_id", "participant_index"], as_index=False)["text_clean"]
        .agg(
            doc_text=lambda s: " \n ".join([x for x in s if x]),
            tfidf_n_msgs="count",
        )
    )

    if fit or vectorizer is None:
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True,
        )
        X_tfidf = vectorizer.fit_transform(spk_text["doc_text"])
    else:
        X_tfidf = vectorizer.transform(spk_text["doc_text"])

    n_rows = X_tfidf.shape[0]
    tfidf_max = np.zeros(n_rows, dtype=float)
    tfidf_mean_nz = np.zeros(n_rows, dtype=float)
    tfidf_std_nz = np.zeros(n_rows, dtype=float)
    tfidf_nnz = np.zeros(n_rows, dtype=float)

    csr = X_tfidf.tocsr()
    for i in range(n_rows):
        data = csr.data[csr.indptr[i] : csr.indptr[i + 1]]
        if len(data) > 0:
            tfidf_max[i] = float(np.max(data))
            tfidf_mean_nz[i] = float(np.mean(data))
            tfidf_std_nz[i] = float(np.std(data))
            tfidf_nnz[i] = float(len(data))

    spk_text["tfidf_max"] = tfidf_max
    spk_text["tfidf_mean_nz"] = tfidf_mean_nz
    spk_text["tfidf_std_nz"] = tfidf_std_nz
    spk_text["tfidf_var_nz"] = spk_text["tfidf_std_nz"] ** 2
    spk_text["tfidf_nnz"] = tfidf_nnz

    partner_df = (
        spk_text[
            [
                "dialog_id",
                "participant_index",
                "tfidf_max",
                "tfidf_mean_nz",
                "tfidf_var_nz",
                "tfidf_nnz",
            ]
        ]
        .rename(
            columns={
                "participant_index": "partner_index",
                "tfidf_max": "partner_tfidf_max",
                "tfidf_mean_nz": "partner_tfidf_mean_nz",
                "tfidf_var_nz": "partner_tfidf_var_nz",
                "tfidf_nnz": "partner_tfidf_nnz",
            }
        )
    )

    spk_text["expected_partner_idx"] = np.where(
        spk_text["participant_index"] == 0,
        1,
        np.where(spk_text["participant_index"] == 1, 0, np.nan),
    )

    out = (
        spk_text.drop(columns=["doc_text"])
        .merge(
            partner_df,
            left_on=["dialog_id", "expected_partner_idx"],
            right_on=["dialog_id", "partner_index"],
            how="left",
        )
        .drop(columns=["expected_partner_idx", "partner_index"])
    )

    out["tfidf_diff_partner_max"] = out["tfidf_max"] - out["partner_tfidf_max"]
    out["tfidf_diff_partner_mean_nz"] = out["tfidf_mean_nz"] - out["partner_tfidf_mean_nz"]
    out["tfidf_diff_partner_var_nz"] = out["tfidf_var_nz"] - out["partner_tfidf_var_nz"]
    out["tfidf_diff_partner_nnz"] = out["tfidf_nnz"] - out["partner_tfidf_nnz"]

    key_cols = ["dialog_id", "participant_index"]
    feat_cols = [c for c in out.columns if c not in key_cols]
    out = (
        out[key_cols + feat_cols]
        .sort_values(["dialog_id", "participant_index"])
        .reset_index(drop=True)
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)

    return out, vectorizer, feat_cols