from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd


def build_participant_features(
    msgs_df: pd.DataFrame,
    base_participants_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    m = msgs_df.copy()
    text_series = m["text_str"] if "text_str" in m.columns else m["text"].fillna("")
    m["text_str"] = text_series

    m["char_len"] = text_series.str.len()
    m["strip_char_len"] = text_series.str.strip().str.len()
    m["is_empty_strip"] = (m["strip_char_len"] == 0).astype(int)

    tokens = text_series.str.split()
    m["word_count"] = tokens.str.len()
    m["avg_word_len"] = tokens.apply(
        lambda ws: float(np.mean([len(w) for w in ws])) if len(ws) > 0 else 0.0
    )
    m["median_word_len"] = tokens.apply(
        lambda ws: float(np.median([len(w) for w in ws])) if len(ws) > 0 else 0.0
    )
    m["max_word_len"] = tokens.apply(
        lambda ws: max((len(w) for w in ws), default=0)
    )

    m["q_marks"] = text_series.str.count(r"\?")
    m["ex_marks"] = text_series.str.count(r"!")
    m["commas"] = text_series.str.count(r",")
    m["dots"] = text_series.str.count(r"\.")
    m["parens"] = text_series.str.count(r"[()]")
    m["upper_chars"] = text_series.apply(lambda s: sum(1 for c in s if c.isupper()))
    m["upper_ratio"] = np.where(m["char_len"] > 0, m["upper_chars"] / m["char_len"], 0.0)

    m = m.sort_values(["dialog_id", "num_message", "participant_index"])
    first_msg_map = m.groupby("dialog_id")["participant_index"].first().to_dict()

    dialog_agg = (
        m.groupby("dialog_id", as_index=False)
        .agg(
            dialog_total_msgs=("text_str", "count"),
            dialog_total_words=("word_count", "sum"),
            dialog_total_chars=("char_len", "sum"),
        )
    )

    p_agg = (
        m.groupby(["dialog_id", "participant_index"], as_index=False)
        .agg(
            msg_count=("text_str", "count"),
            empty_msg_count=("is_empty_strip", "sum"),
            total_words=("word_count", "sum"),
            mean_words=("word_count", "mean"),
            max_words=("word_count", "max"),
            total_chars=("char_len", "sum"),
            mean_chars=("char_len", "mean"),
            max_chars=("char_len", "max"),
            mean_word_len=("avg_word_len", "mean"),
            median_word_len=("median_word_len", "median"),
            max_word_len=("max_word_len", "max"),
            total_q_marks=("q_marks", "sum"),
            total_ex_marks=("ex_marks", "sum"),
            total_commas=("commas", "sum"),
            total_dots=("dots", "sum"),
            total_parens=("parens", "sum"),
            mean_upper_ratio=("upper_ratio", "mean"),
            first_num_msg=("num_message", "min"),
        )
    )

    out = (
        base_participants_df.merge(
            p_agg, on=["dialog_id", "participant_index"], how="left"
        )
        .merge(dialog_agg, on="dialog_id", how="left")
    )

    fill_zero_cols = [
        c for c in p_agg.columns if c not in ["dialog_id", "participant_index"]
    ]
    for c in fill_zero_cols:
        if c in out.columns:
            out[c] = out[c].fillna(0)

    out["is_starter"] = (
        out["participant_index"] == out["dialog_id"].map(first_msg_map)
    ).astype(int)

    out["msg_share_in_dialog"] = np.where(
        out["dialog_total_msgs"] > 0, out["msg_count"] / out["dialog_total_msgs"], 0.0
    )
    out["word_share_in_dialog"] = np.where(
        out["dialog_total_words"] > 0, out["total_words"] / out["dialog_total_words"], 0.0
    )
    out["char_share_in_dialog"] = np.where(
        out["dialog_total_chars"] > 0, out["total_chars"] / out["dialog_total_chars"], 0.0
    )
    out["words_per_msg"] = np.where(
        out["msg_count"] > 0, out["total_words"] / out["msg_count"], 0.0
    )
    out["commas_per_word"] = np.where(
        out["total_words"] > 0, out["total_commas"] / out["total_words"], 0.0
    )
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)
    return out