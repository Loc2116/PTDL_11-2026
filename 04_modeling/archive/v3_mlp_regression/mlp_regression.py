"""So sánh Huber và MSE trên bộ đặc trưng FS3 của benchmark v2."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from feature_selector import prepare_train_test_features

BASE_DIR = Path(__file__).resolve().parent
SPLITS = BASE_DIR / "v2_24q_iterative" / "splits"
OUTPUT = BASE_DIR / "v3_mlp_regression"
SEED = 42
SPATIAL_COLS = [
    "Latitude",
    "Longitude",
    "dist_metro_km",
    "metro_proximity_2km",
    "dist_cbd_road_km",
    "duration_cbd_min",
    "dist_bus_m",
    "bus_stops_500m",
    "dist_heritage_km",
    "heritage_count_1km",
]


def load_fs3():
    """Tái tạo đúng thứ tự 67 biến và mục tiêu log1p của v2."""
    train = pd.read_csv(SPLITS / "train_processed.csv")
    test = pd.read_csv(SPLITS / "test_processed.csv")
    x_train, y_train, _, x_test, y_test, _ = prepare_train_test_features(
        train,
        test,
        version="v1_with_wc",
        include_quan_huyen=True,
        log_cols="struct4",
    )
    for frame, source in ((x_train, train), (x_test, test)):
        frame[SPATIAL_COLS] = source[SPATIAL_COLS].astype(float)
        if frame.shape[1] != 67 or not np.isfinite(frame.values).all():
            raise ValueError("FS3 cần đủ 67 biến với giá trị hữu hạn.")
    return x_train, np.asarray(y_train), x_test, np.asarray(y_test)


def build_mlp():
    """Tạo MLP có 7.169 tham số và đầu ra tuyến tính trên thang log."""
    return nn.Sequential(
        nn.Linear(67, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(64, 32),
        nn.LayerNorm(32),
        nn.SiLU(),
        nn.Dropout(0.10),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )


def train_mlp(x_train, y_train, x_val, y_val, criterion):
    """Huấn luyện và khôi phục trọng số có loss validation nhỏ nhất."""
    # Đặt lại seed để hai lần chạy có cùng khởi tạo và thứ tự batch.
    torch.manual_seed(SEED)
    model = build_mlp()
    optimizer = AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )
    batches = DataLoader(
        TensorDataset(x_train, y_train), batch_size=32, shuffle=True
    )
    best_loss = float("inf")
    best_epoch = 0
    history = []

    for epoch in range(1, 301):
        model.train()
        total = 0.0
        for features, target in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features).squeeze(-1), target)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val).squeeze(-1), y_val).item()
        if not np.isfinite(val_loss):
            raise FloatingPointError("Loss validation không hữu hạn.")
        history.append({
            "epoch": epoch,
            "train_loss": total / len(y_train),
            "val_loss": val_loss,
            "lr": optimizer.param_groups[0]["lr"],
        })
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= 30:
            break

    model.load_state_dict(best_state)
    return model, best_epoch, pd.DataFrame(history)


def main():
    """Dùng chung tập validation và so sánh trên cùng thang đo."""
    x_dev, y_dev, x_test, y_test = load_fs3()
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.15, random_state=SEED
    )
    scaler = StandardScaler().fit(x_train)
    inputs = (
        torch.tensor(scaler.transform(x_train), dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).reshape(-1),
        torch.tensor(scaler.transform(x_val), dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32).reshape(-1),
    )
    test_tensor = torch.tensor(scaler.transform(x_test), dtype=torch.float32)
    y_test = y_test.reshape(-1)
    actual = np.expm1(y_test)
    models = OUTPUT / "models"
    results = OUTPUT / "results"
    for folder in (models, results):
        folder.mkdir(parents=True, exist_ok=True)

    predictions = pd.DataFrame({"gia_ty": actual})
    metrics = []
    losses = {"huber": nn.HuberLoss(delta=0.3), "mse": nn.MSELoss()}
    for name, criterion in losses.items():
        model, epoch, history = train_mlp(*inputs, criterion=criterion)
        history.to_csv(results / f"history_{name}.csv", index=False)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "columns": x_train.columns.tolist(),
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "best_epoch": epoch,
                "loss": name,
            },
            models / f"mlp_{name}.pt",
        )

        model.eval()
        with torch.no_grad():
            pred_log = model(test_tensor).squeeze(-1).double().numpy()
        pred = np.expm1(pred_log)
        predictions[f"pred_{name}_ty"] = pred
        metrics.append({
            "loss": name,
            "best_epoch": epoch,
            "mse_log": mean_squared_error(y_test, pred_log),
            "r2_log": r2_score(y_test, pred_log),
            "mse_ty2": mean_squared_error(actual, pred),
            "r2_ty": r2_score(actual, pred),
            "mae_ty": mean_absolute_error(actual, pred),
        })

    predictions.to_csv(results / "test_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(results / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
