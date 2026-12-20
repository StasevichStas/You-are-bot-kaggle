import json
from pathlib import Path
import pandas as pd


def json_to_messages_df(data_dict: dict) -> pd.DataFrame:
    rows = []
    for dialog_id, messages in data_dict.items():
        for msg in messages:
            rows.append({
                "dialog_id": dialog_id,
                "text": msg.get("text"),
                "num_message": msg.get("message"),
                "participant_index": msg.get("participant_index"),
            })
    df = pd.DataFrame(rows)
    df["text_str"] = df["text"].fillna("")
    return df


def load_train_data(
    json_path: str | Path = "train.json",
    targets_path: str | Path = "ytrain.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    with Path(json_path).open("r", encoding="utf-8") as f:
        raw_dialogs = json.load(f)

    y_train = pd.read_csv(targets_path)
    df_messages = json_to_messages_df(raw_dialogs)

    df_train = df_messages.merge(
        y_train[["dialog_id", "participant_index", "is_bot"]],
        on=["dialog_id", "participant_index"],
        how="left",
    )
    return df_train, y_train

def load_test_data(
    json_path: str | Path = "test.json",
    targets_path: str | Path | None = "ytest.csv",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    with Path(json_path).open("r", encoding="utf-8") as f:
        raw_dialogs = json.load(f)

    df_test = json_to_messages_df(raw_dialogs)
    y_test = pd.read_csv(targets_path) if targets_path is not None else None
    return df_test, y_test