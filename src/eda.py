from __future__ import annotations

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_target_distribution(y_df: pd.DataFrame, target_col: str = "is_bot") -> pd.DataFrame:
    counts = y_df[target_col].value_counts(dropna=False)
    shares = y_df[target_col].value_counts(normalize=True, dropna=False) * 100
    return pd.DataFrame({"count": counts, "share_pct": shares.round(2)})


def get_dialog_pair_distribution(
    y_df: pd.DataFrame,
    dialog_col: str = "dialog_id",
    participant_col: str = "participant_index",
    target_col: str = "is_bot",
) -> pd.DataFrame:
    pivoted = y_df.pivot(index=dialog_col, 
                        columns=participant_col,
                        values=target_col)
    pairs = (
        pivoted[0].astype(int).astype(str)
        + "_"
        + pivoted[1].astype(int).astype(str)
    )

    order = ["0_0", "0_1", "1_0", "1_1"]
    counts = pairs.value_counts().reindex(order, fill_value=0)
    shares = (counts / len(pivoted) * 100).round(2) if len(pivoted) else counts.astype(float)

    return pd.DataFrame({
        "pair": [f"({c[0]}, {c[2]})" for c in order],
        "dialogs": counts.values,
        "share_pct": shares.values,
    })


def print_eda_summary(y_df: pd.DataFrame, target_col: str = "is_bot") -> None:
    dist = get_target_distribution(y_df, target_col=target_col)
    pairs = get_dialog_pair_distribution(y_df, target_col=target_col)

    print(f"=== Общее распределение {target_col} (0 / 1) ===")
    for idx, row in dist.iterrows():
        print(f"{idx}: {int(row['count'])} ({row['share_pct']:.2f}%)")

    print("\n=== Комбинации (participant_0, participant_1) в диалогах ===")
    for _, row in pairs.iterrows():
        print(f"{row['pair']}: {int(row['dialogs'])} диалогов ({row['share_pct']:.2f}%)")

def get_empty_stats(df: pd.DataFrame, text_col: str = "text") -> dict[str, int]:
    text_series = df[text_col]
    return {
        "empty_exact": int((text_series == "").sum()),
        "empty_stripped": int((text_series.fillna("").str.strip() == "").sum()),
    }


def get_message_counts(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    msgs_per_dialog = df.groupby("dialog_id").size()
    msgs_per_participant = (
        df.groupby(["dialog_id", "participant_index", "is_bot"])
        .size()
        .reset_index(name="msg_count")
    )
    return msgs_per_dialog, msgs_per_participant


def prepare_word_stats_df(
    df: pd.DataFrame,
    long_word_threshold: int = 20,
    strip_punctuation: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    work_df = df.copy()
    text_str = work_df["text"].fillna("")
    tokens_series = text_str.str.split()

    if strip_punctuation:
        words_series = tokens_series.apply(
            lambda tokens: [
                w for t in tokens
                if (w := re.sub(r"^[^\w]+|[^\w]+$", "", t, flags=re.UNICODE))
            ]
        )
    else:
        words_series = tokens_series

    work_df["text_str"] = text_str
    work_df["word_count"] = tokens_series.str.len()
    work_df["clean_word_count"] = words_series.str.len()
    work_df["avg_word_len"] = words_series.apply(
        lambda ws: float(np.mean([len(w) for w in ws])) if len(ws) > 0 else np.nan
    )
    work_df["max_word_len"] = words_series.apply(
        lambda ws: max((len(w) for w in ws), default=0)
    )
    work_df["has_very_long_word"] = work_df["max_word_len"] >= long_word_threshold
    return work_df, words_series


def get_long_words_df(
    work_df: pd.DataFrame,
    words_series: pd.Series,
    threshold: int = 20,
    top_n: int = 15,
) -> pd.DataFrame:
    rows = []
    subset = work_df[work_df["max_word_len"] >= threshold]
    for idx, row in subset.iterrows():
        for w in words_series.loc[idx]:
            if len(w) >= threshold:
                rows.append({
                    "is_bot": row["is_bot"],
                    "dialog_id": row["dialog_id"],
                    "word": w[:40],
                    "word_len": len(w),
                    #"text_preview": row["text_str"][:10],
                })
    if not rows:
        return pd.DataFrame(columns=["is_bot", "dialog_id", "word", "word_len", "text_preview"])
    return (
        pd.DataFrame(rows)
        .sort_values("word_len", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def _classify_pair(row: pd.Series) -> str:
    p0, p1 = row.get(0), row.get(1)
    if pd.isna(p0) or pd.isna(p1):
        return "incomplete"
    if p0 == 0 and p1 == 0:
        return "human_human (0,0)"
    if p0 == 1 and p1 == 1:
        return "bot_bot (1,1)"
    return "human_bot (0,1 / 1,0)"


def build_dialog_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.copy()
    d["text_str"] = d["text"].fillna("")
    d["char_len"] = d["text_str"].str.len()
    d["word_count"] = d["text_str"].str.split().str.len()

    first_msgs = (
        d.sort_values(["dialog_id", "num_message"])
        .groupby("dialog_id", as_index=False)
        .first()[["dialog_id", "participant_index", "is_bot", "num_message", "word_count", "char_len"]]
        .rename(columns={
            "participant_index": "starter_p_idx",
            "is_bot": "starter_is_bot",
            "num_message": "first_num_message",
            "word_count": "first_word_count",
            "char_len": "first_char_len",
        })
    )

    dialog_stats = (
        d.groupby("dialog_id", as_index=False)
        .agg(
            total_msgs=("text_str", "count"),
            total_words=("word_count", "sum"),
            mean_words_per_msg=("word_count", "mean"),
            total_chars=("char_len", "sum"),
            bot_count=("is_bot", "sum"),
            human_count=("is_bot", lambda s: (s == 0).sum()),
        )
    )

    pairs = (
        d[["dialog_id", "participant_index", "is_bot"]]
        .drop_duplicates()
        .pivot(index="dialog_id", columns="participant_index", values="is_bot")
    )
    pair_type_series = pairs.apply(_classify_pair, axis=1).rename("pair_type")

    dialogs = (
        dialog_stats
        .merge(pair_type_series, on="dialog_id", how="left")
        .merge(first_msgs, on="dialog_id", how="left")
    )
    return dialogs, first_msgs


def plot_message_count_boxplots(
    msgs_per_dialog: pd.Series,
    msgs_per_participant: pd.DataFrame,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].boxplot(msgs_per_dialog, vert=True, patch_artist=True)
    axes[0].set_title("Сообщений на диалог")
    axes[0].set_ylabel("Количество сообщений")
    axes[0].set_xticks([1])
    axes[0].set_xticklabels(["Диалог"])
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    data_by_bot = [
        msgs_per_participant.loc[msgs_per_participant["is_bot"] == 0, "msg_count"],
        msgs_per_participant.loc[msgs_per_participant["is_bot"] == 1, "msg_count"],
    ]
    axes[1].boxplot(data_by_bot, vert=True, patch_artist=True)
    axes[1].set_title("Сообщений на участника (0 = человек, 1 = бот)")
    axes[1].set_ylabel("Количество сообщений")
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["Человек (0)", "Бот (1)"])
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    return fig


def plot_word_count_boxplot(work_df: pd.DataFrame) -> plt.Figure:
    h_words = work_df.loc[work_df["is_bot"] == 0, "word_count"]
    b_words = work_df.loc[work_df["is_bot"] == 1, "word_count"]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot([h_words, b_words], vert=True, patch_artist=True)
    ax.set_title("Число слов в реплике: человек (0) vs бот (1)")
    ax.set_ylabel("Количество слов (.split())")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Человек (0)", "Бот (1)"])
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def print_eda_report(df_train: pd.DataFrame, y_train: pd.DataFrame, long_word_threshold: int = 20) -> None:
    empty = get_empty_stats(df_train)
    print(f"Пустых строк ('') в text: {empty['empty_exact']}")
    print(f"Строк из одних пробелов/переносов (после .strip()): {empty['empty_stripped']}")

    msgs_per_dialog, msgs_per_participant = get_message_counts(df_train)
    print("\n=== Сообщений на 1 диалог ===")
    print(msgs_per_dialog.describe())
    print("\n=== Сообщений на 1 участника по классам (0 = human, 1 = bot) ===")
    print(msgs_per_participant.groupby("is_bot")["msg_count"].describe())

    q1, q3 = msgs_per_dialog.quantile([0.25, 0.75])
    upper_fence = q3 + 1.5 * (q3 - q1)
    outliers_count = int((msgs_per_dialog > upper_fence).sum())
    print(f"\nПорог верхних выбросов для диалогов (Q3 + 1.5*IQR): {upper_fence:.1f}")
    print(f"Диалогов выше порога: {outliers_count} (максимум: {msgs_per_dialog.max()})")

    work_df, words_series = prepare_word_stats_df(df_train, long_word_threshold=long_word_threshold)
    print("\n=== Количество слов (.split()) в реплике по классам ===")
    print(work_df.groupby("is_bot")["word_count"].describe())

    print("\n=== Средняя длина слова (в символах) в реплике по классам ===")
    print(work_df.groupby("is_bot")["avg_word_len"]
    .agg(
        count="count",
        median="median",
        q25=lambda s: s.quantile(0.25),
        q75=lambda s: s.quantile(0.75),
        mean="mean",
        max="max",
    )
    .round(2))

    long_by_class = work_df.groupby("is_bot")["has_very_long_word"].agg(["sum", "mean"])
    long_by_class["share_%"] = long_by_class["mean"] * 100
    print(f"\n=== Реплики со словами >= {long_word_threshold} символов ===")
    print(long_by_class[["sum", "share_%"]])

    long_df = get_long_words_df(work_df, words_series, threshold=long_word_threshold, top_n=3)
    if not long_df.empty:
        print("\nТоп-3 самых длинных слов/строк:")
        print(long_df.to_string(index=False))

    dialogs, first_msgs = build_dialog_stats(df_train)
    print("\n=== Сравнение типов пар по длине диалога (среднее и медиана) ===")
    print(
        dialogs.groupby("pair_type")[["total_msgs", "total_words", "mean_words_per_msg", "total_chars"]]
        .agg(["count", "mean", "median"])
        .round(2)
    )
    print("\n=== В диалогах human_bot: кто пишет первым (0 = человек, 1 = бот)? ===")
    hb = dialogs[dialogs["pair_type"] == "human_bot (0,1 / 1,0)"]
    print(hb["starter_is_bot"].value_counts(normalize=True).mul(100).round(2))