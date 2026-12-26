from __future__ import annotations

from pathlib import Path
import time
import math
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DynamicCache,
)
import matplotlib.pyplot as plt



DEFAULT_MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"


@dataclass
class LoadedLLM:
    model: AutoModelForCausalLM
    tokenizer: AutoTokenizer
    model_id: str


def _patch_dynamic_cache_compat() -> None:
    if hasattr(DynamicCache, "from_legacy_cache"):
        return

    @classmethod
    def _from_legacy_cache(cls, past_key_values=None):
        cache = cls()
        if past_key_values is not None:
            for layer_idx, kv in enumerate(past_key_values):
                if kv is not None and len(kv) == 2:
                    key, value = kv
                    cache.update(key, value, layer_idx)
        return cache

    DynamicCache.from_legacy_cache = _from_legacy_cache


def load_model(
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: str | None = None,
    compute_dtype: torch.dtype = torch.float16,
) -> LoadedLLM:
    """Загружает квантованную в 4-bit LLM и совместимый токенизатор."""
    _patch_dynamic_cache_compat()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(
        model_id,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    config.rope_scaling = None

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=config,
        dtype="auto",
        device_map="auto",
        quantization_config=bnb_config,
        cache_dir=cache_dir,
        trust_remote_code=True,
    )
    model.eval()

    return LoadedLLM(model=model, tokenizer=tokenizer, model_id=model_id)


def summarize_perplexity_by_class(
    df_with_ppl: pd.DataFrame,
    target_col: str = "is_bot",
    ppl_col: str = "phi_ppl",
) -> pd.DataFrame:
    """Считает сводку по перплексии (включая медиану и IQR) для людей и ботов."""
    valid_df = df_with_ppl.dropna(subset=[ppl_col])
    return (
        valid_df.groupby(target_col)[ppl_col]
        .agg(
            count="count",
            median="median",
            q25=lambda s: float(np.percentile(s, 25)),
            q75=lambda s: float(np.percentile(s, 75)),
            mean="mean",
            std="std",
        )
        .rename(index={0: "human (0)", 1: "bot (1)"})
        .round(2)
    )


def plot_perplexity_boxplots(
    df_with_ppl: pd.DataFrame,
    target_col: str = "is_bot",
    ppl_col: str = "phi_ppl",
    cap_percentile: float = 90.0,
) -> plt.Figure:
    """Строит два boxplot-а по перплексии: в log-шкале и с отсечением верхнего перцентиля."""
    plot_df = df_with_ppl.dropna(subset=[ppl_col]).copy()
    plot_df["role"] = plot_df[target_col].map({0: "human (0)", 1: "bot (1)"})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    pos_df = plot_df[plot_df[ppl_col] > 0]
    groups_log = [
        pos_df.loc[pos_df["role"] == "human (0)", ppl_col].values,
        pos_df.loc[pos_df["role"] == "bot (1)", ppl_col].values,
    ]
    axes[0].boxplot(groups_log, tick_labels=["human (0)", "bot (1)"], showfliers=True)
    axes[0].set_yscale("log")
    axes[0].set_title("Perplexity (log scale)")
    axes[0].set_ylabel(f"{ppl_col} (log)")
    axes[0].grid(True, axis="y", alpha=0.3)

    cap = float(np.percentile(plot_df[ppl_col], cap_percentile))
    clip_df = plot_df[plot_df[ppl_col] <= cap]
    groups_clip = [
        clip_df.loc[clip_df["role"] == "human (0)", ppl_col].values,
        clip_df.loc[clip_df["role"] == "bot (1)", ppl_col].values,
    ]
    axes[1].boxplot(groups_clip, tick_labels=["human (0)", "bot (1)"], showfliers=False)
    axes[1].set_title(f"Perplexity (<= p{int(cap_percentile)}: {cap:.1f}, no outliers)")
    axes[1].set_ylabel(ppl_col)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    return fig

def next_turn_perplexity(
    llm: LoadedLLM,
    context_text: str,
    target_text: str,
    max_len: int = 2048,
) -> float:
    """Считает перплексию target_text при условии context_text (маскируя контекст)."""
    if not isinstance(target_text, str) or not target_text.strip():
        return np.nan

    tokenizer = llm.tokenizer
    model = llm.model

    tgt_ids = tokenizer.encode(
        target_text.strip(),
        add_special_tokens=False,
        truncation=True,
        max_length=max_len // 2,
    )
    if len(tgt_ids) == 0:
        return np.nan

    max_ctx_len = max_len - len(tgt_ids)
    if context_text and max_ctx_len > 0:
        safe_context = (context_text + "\n")[-(max_ctx_len * 6) :]
        ctx_ids = tokenizer.encode(safe_context, add_special_tokens=False)
        ctx_ids = ctx_ids[-max_ctx_len:]
    else:
        ctx_ids = (
            [tokenizer.bos_token_id]
            if (tokenizer.bos_token_id is not None and max_ctx_len > 0)
            else []
        )

    if len(ctx_ids) + len(tgt_ids) < 2:
        return np.nan

    input_ids = ctx_ids + tgt_ids
    labels = [-100] * len(ctx_ids) + tgt_ids

    input_tensor = torch.tensor([input_ids], device=model.device)
    labels_tensor = torch.tensor([labels], device=model.device)

    with torch.inference_mode():
        loss = model(
            input_ids=input_tensor,
            labels=labels_tensor,
            use_cache=False,
        ).loss

    if loss is None or torch.isnan(loss):
        return np.nan
    return float(math.exp(min(loss.item(), 20.0)))


def compute_df_perplexity(
    df: pd.DataFrame,
    llm: LoadedLLM,
    max_dialogs: int | None = None,
    max_len: int = 2048,
) -> pd.DataFrame:
    """Считает условную перплексию для каждого сообщения в диалоге -> колонка `phi_ppl`."""
    work_df = df.sort_values(["dialog_id", "num_message"]).copy()

    if max_dialogs is not None:
        selected_ids = work_df["dialog_id"].drop_duplicates().iloc[:max_dialogs]
        work_df = work_df[work_df["dialog_id"].isin(selected_ids)].copy()

    ppls: list[float] = []
    for _, group in tqdm(work_df.groupby("dialog_id", sort=False)):
        history_lines: list[str] = []
        for row in group.itertuples():
            msg_text = str(row.text_str) if pd.notna(row.text_str) else ""
            speaker = f"User_{row.participant_index}"
            ctx_text = "\n".join(history_lines)
            target_line = f"{speaker}: {msg_text.strip()}"

            ppl = next_turn_perplexity(llm, ctx_text, target_line, max_len=max_len)
            ppls.append(ppl)
            history_lines.append(target_line)

    work_df["phi_ppl"] = ppls
    return work_df

def build_two_part_perplexity_features(
    df_with_ppl: pd.DataFrame,
    save_path: str | Path | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Формирует признаки на уровне участника в диалоге (0 / 1)
    и контраст со вторым участником. При необходимости сохраняет результат в parquet.
    """
    df = df_with_ppl.copy()
    ppl = df["phi_ppl"].astype(float)
    df["phi_log_ppl"] = np.log1p(np.clip(ppl, a_min=0.0, a_max=None))

    spk_df = (
        df.groupby(["dialog_id", "participant_index", "is_bot"], as_index=False)
        .agg(
            phi_n_msgs=("phi_ppl", "count"),
            phi_ppl_mean=("phi_ppl", "mean"),
            phi_ppl_median=("phi_ppl", "median"),
            phi_ppl_std=("phi_ppl", "std"),
            phi_ppl_var=("phi_ppl", "var"),
            phi_log_mean=("phi_log_ppl", "mean"),
            phi_log_median=("phi_log_ppl", "median"),
            phi_log_std=("phi_log_ppl", "std"),
            phi_log_var=("phi_log_ppl", "var"),
            phi_log_min=("phi_log_ppl", "min"),
            phi_log_max=("phi_log_ppl", "max"),
            phi_log_q25=("phi_log_ppl", lambda s: np.nanpercentile(s, 25)),
            phi_log_q75=("phi_log_ppl", lambda s: np.nanpercentile(s, 75)),
        )
    )
    spk_df["phi_log_iqr"] = spk_df["phi_log_q75"] - spk_df["phi_log_q25"]

    partner_cols_src = [
        "dialog_id",
        "participant_index",
        "phi_ppl_median",
        "phi_log_mean",
        "phi_log_median",
        "phi_log_var",
    ]
    partner_df = (
        spk_df[partner_cols_src]
        .rename(
            columns={
                "participant_index": "partner_index",
                "phi_ppl_median": "phi_partner_ppl_median",
                "phi_log_mean": "phi_partner_log_mean",
                "phi_log_median": "phi_partner_log_median",
                "phi_log_var": "phi_partner_log_var",
            }
        )
    )

    spk_df["expected_partner_idx"] = np.where(
        spk_df["participant_index"] == 0,
        1,
        np.where(spk_df["participant_index"] == 1, 0, np.nan),
    )

    merged = (
        spk_df.merge(
            partner_df,
            left_on=["dialog_id", "expected_partner_idx"],
            right_on=["dialog_id", "partner_index"],
            how="left",
        )
        .drop(columns=["expected_partner_idx", "partner_index"])
    )

    merged["phi_diff_partner_log_median"] = (
        merged["phi_log_median"] - merged["phi_partner_log_median"]
    )
    merged["phi_diff_partner_log_mean"] = (
        merged["phi_log_mean"] - merged["phi_partner_log_mean"]
    )
    merged["phi_diff_partner_log_var"] = (
        merged["phi_log_var"] - merged["phi_partner_log_var"]
    )
    merged["phi_diff_partner_ppl_median"] = (
        merged["phi_ppl_median"] - merged["phi_partner_ppl_median"]
    )

    key_cols = ["dialog_id", "participant_index", "is_bot"]
    feature_cols = [c for c in merged.columns if c not in key_cols]
    out = (
        merged[key_cols + feature_cols]
        .sort_values(["dialog_id", "participant_index"])
        .reset_index(drop=True)
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_path, index=False)

    return out, feature_cols


def run_perplexity_features(
    df: pd.DataFrame,
    llm: LoadedLLM,
    max_dialogs: int | None = None,
    save_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Считает phi_ppl одним проходом и собирает фичи на уровне участника."""
    t0 = time.time()
    scored_df = compute_df_perplexity(df, llm=llm, max_dialogs=max_dialogs)
    feat_df, feature_cols = build_two_part_perplexity_features(scored_df, save_path=save_path)
    print(f"Готово за {time.time() - t0:.1f}s | строк: {len(feat_df)} | фич: {len(feature_cols)}")
    return scored_df, feat_df, feature_cols