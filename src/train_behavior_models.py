"""
Huấn luyện và so sánh RNN, LSTM, BiLSTM cho bài toán dự đoán hành vi tiếp theo (e-commerce).
Dữ liệu: data/raw/data_user500.csv
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    LSTM,
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    SimpleRNN,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

# --- Đường dẫn ---
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "data_user500.csv"
OUT_DIR = ROOT / "outputs"
PLOTS_DIR = OUT_DIR / "plots"
MODELS_DIR = OUT_DIR / "models"

SEQUENCE_LENGTH = 5
EMBED_DIM = 6
RNN_UNITS = 24
DENSE_UNITS = 12
EPOCHS = 80
BATCH_SIZE = 32
VAL_SPLIT = 0.2
RANDOM_STATE = 42
NUM_CLASSES = 3
ACTION_MAP = {"view": 0, "click": 1, "add_to_cart": 2}
IDX_TO_ACTION = {v: k for k, v in ACTION_MAP.items()}


def set_seeds(seed: int = RANDOM_STATE) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


def load_and_sort(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values(by=["user_id", "timestamp"]).reset_index(drop=True)
    unknown = set(df["action"].unique()) - set(ACTION_MAP.keys())
    if unknown:
        raise ValueError(f"action không hợp lệ: {unknown}")
    df["action"] = df["action"].map(ACTION_MAP)
    return df


def build_sequences_for_users(df: pd.DataFrame, user_ids: set) -> tuple[np.ndarray, np.ndarray]:
    sub = df[df["user_id"].isin(user_ids)]
    X_list: list[list[int]] = []
    y_list: list[int] = []
    for _, group in sub.groupby("user_id", sort=False):
        actions = group["action"].to_numpy(dtype=np.int32)
        if len(actions) <= SEQUENCE_LENGTH:
            continue
        for i in range(len(actions) - SEQUENCE_LENGTH):
            X_list.append(actions[i : i + SEQUENCE_LENGTH].tolist())
            y_list.append(int(actions[i + SEQUENCE_LENGTH]))
    if not X_list:
        return np.empty((0, SEQUENCE_LENGTH), dtype=np.int32), np.empty((0,), dtype=np.int32)
    return np.array(X_list, dtype=np.int32), np.array(y_list, dtype=np.int32)


def make_model_rnn() -> Sequential:
    return Sequential(
        [
            Embedding(NUM_CLASSES, EMBED_DIM),
            SimpleRNN(RNN_UNITS, dropout=0.2),
            Dense(DENSE_UNITS, activation="relu"),
            Dropout(0.2),
            Dense(NUM_CLASSES, activation="softmax"),
        ]
    )


def make_model_lstm() -> Sequential:
    return Sequential(
        [
            Embedding(NUM_CLASSES, EMBED_DIM),
            LSTM(RNN_UNITS, dropout=0.2, recurrent_dropout=0.1),
            Dense(DENSE_UNITS, activation="relu"),
            Dropout(0.2),
            Dense(NUM_CLASSES, activation="softmax"),
        ]
    )


def make_model_bilstm() -> Sequential:
    return Sequential(
        [
            Embedding(NUM_CLASSES, EMBED_DIM),
            Bidirectional(LSTM(RNN_UNITS, dropout=0.2, recurrent_dropout=0.1)),
            Dense(DENSE_UNITS, activation="relu"),
            Dropout(0.25),
            Dense(NUM_CLASSES, activation="softmax"),
        ]
    )


def plot_history(history, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history.history["accuracy"], label="Train")
    ax[0].plot(history.history["val_accuracy"], label="Val")
    ax[0].set_title(f"{title} — Accuracy")
    ax[0].set_xlabel("Epoch")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(history.history["loss"], label="Train")
    ax[1].plot(history.history["val_loss"], label="Val")
    ax[1].set_title(f"{title} — Loss")
    ax[1].set_xlabel("Epoch")
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    labels = [IDX_TO_ACTION[i] for i in range(NUM_CLASSES)]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(results: dict[str, dict], out_path: Path) -> None:
    names = list(results.keys())
    acc = [results[n]["accuracy"] for n in names]
    f1m = [results[n]["f1_macro"] for n in names]
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2, acc, w, label="Accuracy")
    ax.bar(x + w / 2, f1m, w, label="Macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on test set (user-level split)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_one(name: str, model: Sequential, X_train, y_train_oh, class_weight: dict[int, float], plot_prefix: Path):
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    es = EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=0,
    )
    lr_scheduler = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-5,
        verbose=0,
    )
    history = model.fit(
        X_train,
        y_train_oh,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VAL_SPLIT,
        callbacks=[es, lr_scheduler],
        class_weight=class_weight,
        verbose=1,
    )
    plot_history(history, name, plot_prefix / f"history_{name.lower()}.png")
    return model, history


def main() -> int:
    set_seeds(RANDOM_STATE)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.is_file():
        print(f"Data not found: {DATA_PATH}", file=sys.stderr)
        return 1

    df = load_and_sort(DATA_PATH)
    all_users = df["user_id"].unique()
    train_users, test_users = train_test_split(
        all_users,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_set = set(train_users)
    test_set = set(test_users)

    X_train, y_train = build_sequences_for_users(df, train_set)
    X_test, y_test = build_sequences_for_users(df, test_set)

    print(f"Train users: {len(train_set)}, test users: {len(test_set)}")
    print(f"Train samples: {len(X_train)}, test samples: {len(X_test)}")

    if len(X_train) == 0 or len(X_test) == 0:
        print("Not enough samples after split.", file=sys.stderr)
        return 1

    y_train_oh = to_categorical(y_train, NUM_CLASSES)
    classes = np.arange(NUM_CLASSES)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"Class weights: {class_weight}")

    builders = [
        ("RNN", make_model_rnn),
        ("LSTM", make_model_lstm),
        ("BiLSTM", make_model_bilstm),
    ]

    results: dict[str, dict] = {}
    trained: dict[str, Sequential] = {}

    for name, builder in builders:
        print(f"\n========== Training {name} ==========")
        model = builder()
        model, _ = train_one(name, model, X_train, y_train_oh, class_weight, PLOTS_DIR)
        trained[name] = model

        y_prob = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
        y_pred = y_prob.argmax(axis=1)

        acc = float(accuracy_score(y_test, y_pred))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        results[name] = {
            "accuracy": acc,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
        }

        print(f"\n--- {name} — classification report (test) ---")
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=[IDX_TO_ACTION[i] for i in range(NUM_CLASSES)],
                digits=4,
                zero_division=0,
            )
        )
        plot_confusion(
            y_test,
            y_pred,
            f"{name} — confusion matrix (test)",
            PLOTS_DIR / f"confusion_{name.lower()}.png",
        )

    plot_metrics_comparison(results, PLOTS_DIR / "metrics_comparison.png")

    best_name = max(results.keys(), key=lambda k: results[k]["f1_macro"])
    best = trained[best_name]
    best_path = MODELS_DIR / "model_best.keras"
    best.save(best_path)

    meta = {
        "model_best": best_name,
        "selection_metric": "f1_macro",
        "test_metrics": results,
        "sequence_length": SEQUENCE_LENGTH,
        "action_map": ACTION_MAP,
        "random_state": RANDOM_STATE,
        "split": "by_user_id",
    }
    with open(MODELS_DIR / "model_best_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    rationale_vi = f"""
Đánh giá bằng lời — lựa chọn model_best
=====================================

Dữ liệu được sắp xếp theo thời gian trong từng user, mã hóa action (view/click/add_to_cart),
và tạo cửa sổ trượt độ dài {SEQUENCE_LENGTH} để dự đoán bước tiếp theo.

Để tránh rò rỉ giữa train và test (nhiều mẫu từ cùng một user), tập test được tách theo
user_id (20% user), không trộn ngẫu nhiên từng dòng sequence.

Độ đo:
- Accuracy: dễ hiểu nhưng có thể lệch nếu lớp không cân bằng.
- Macro F1: trung bình F1 theo lớp, phù hợp khi cần công bằng giữa các hành vi.
- Weighted F1 và báo cáo per-class (precision/recall) bổ sung chi tiết.

Kết quả trên tập test:
{json.dumps(results, indent=2, ensure_ascii=False)}

Mô hình được chọn làm model_best: **{best_name}**, vì có Macro F1 cao nhất trên tập test
(trong ba kiến trúc RNN / LSTM / BiLSTM). Macro F1 được ưu tiên hơn accuracy thuần túy khi các lớp
gần cân bằng nhưng mô hình có thể “ăn gian” bằng cách luôn dự đoán lớp đa số (accuracy cao nhưng
không phân biệt được view/click).

Gợi ý lý thuyết (không thay cho số liệu): BiLSTM tận dụng ngữ cảnh hai chiều; LSTM ổn định hơn SimpleRNN
trên chuỗi dài; SimpleRNN nhẹ nhưng dễ suy giảm gradient. Trên tập dữ liệu và cấu hình hiện tại, kết quả
thực nghiệm mới là căn cứ chọn model — xem biểu đồ loss/accuracy và confusion matrix trong outputs/plots.

File mô hình: {best_path}
"""

    report_path = OUT_DIR / "evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(rationale_vi.strip() + "\n")

    print(f"\nmodel_best: {best_name} (by test macro F1)")
    print(f"Vietnamese evaluation report: {report_path}")
    print(f"Saved model: {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
