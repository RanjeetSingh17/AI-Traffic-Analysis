from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
import xgboost as xgb


class RecurrentForecast(nn.Module):
    def __init__(self, kind, n_features, hidden=128):
        super().__init__()
        self.rnn = (nn.LSTM if kind == "LSTM" else nn.GRU)(
            n_features, hidden, num_layers=2, batch_first=True, dropout=0.15
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


def flatten(X):
    return X.reshape(len(X), -1)


def forecast_one(raw_window, artifact_dir, kind=None):
    root = Path(artifact_dir)
    meta = json.loads((root / "metadata.json").read_text())
    saved = joblib.load(root / "scalers.joblib")
    if (
        list(raw_window.columns) != meta["features"]
        or len(raw_window) != meta["lookback"]
    ):
        raise ValueError("Incorrect window length or feature order")
    if (
        not isinstance(raw_window.index, pd.DatetimeIndex)
        or not (np.diff(raw_window.index.asi8) == meta["bin_seconds"] * 10**9).all()
    ):
        raise ValueError("Require consecutive timestamped observations")
    a = raw_window.to_numpy(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Missing features")
    xx = saved["x_scaler"].transform(a).astype(np.float32)[None, ...]
    kind = kind or meta["selected"]
    if kind == "Persistence":
        p = float(a[-1, 0])
    elif kind == "XGBoost":
        model = xgb.XGBRegressor()
        model.load_model(str(root / "xgboost.json"))
        model.set_params(device="cpu")
        p = float(model.predict(flatten(xx))[0])
    else:
        model = RecurrentForecast(kind, xx.shape[-1], meta["hidden_size"])
        model.load_state_dict(
            torch.load(
                root / f"{kind.lower()}.pt", map_location="cpu", weights_only=True
            )
        )
        model.eval()
        with torch.inference_mode():
            p = float(
                saved["y_scaler"].inverse_transform(
                    model(torch.from_numpy(xx)).numpy().reshape(-1, 1)
                )[0, 0]
            )
    p = max(0, p)
    return {
        "forecast_time": str(
            raw_window.index[-1]
            + pd.Timedelta(seconds=meta["horizon"] * meta["bin_seconds"])
        ),
        "speed_kmh": p,
        "congested": p < meta["threshold_kmh"],
        "model": kind,
    }


from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_recall_fscore_support,
    balanced_accuracy_score,
    confusion_matrix,
)
from torch.utils.data import TensorDataset, DataLoader

BIN_SECONDS = 300
SEED = 42


def make_windows(data, lookback, horizon):
    if not isinstance(data.index, pd.DatetimeIndex) or data.index.has_duplicates:
        raise ValueError("Unique chronological timestamps required")
    data = data.sort_index().replace([np.inf, -np.inf], np.nan)
    if len(data) < 500:
        raise ValueError(
            "At least 500 five-minute records required; use multiple days/weeks for reliable forecasting."
        )
    # Preserve original phase of timestamps, disallow irregular off-grid readings.
    if ((data.index.asi8 - data.index.asi8[0]) % (BIN_SECONDS * 10**9) != 0).any():
        raise ValueError("Off-grid timestamps. Align camera bins to one common grid.")
    if (data.index[-1] - data.index[0]).total_seconds() / BIN_SECONDS > 2_000_000:
        raise ValueError("Unexpectedly huge time span; check timestamps")
    data = data.asfreq(f"{BIN_SECONDS}s")
    speed = data["mean_speed_kmh"].where(data["mean_speed_kmh"] >= 0)
    data["mean_speed_kmh"] = speed
    n = len(data)
    cut1 = int(0.7 * n)
    cut2 = int(0.85 * n)
    # Feature availability assessed on training portion only.
    cols = ["mean_speed_kmh"] + [
        c
        for c in data
        if c != "mean_speed_kmh" and data[c].iloc[:cut1].notna().mean() >= 0.8
    ]
    f = data[cols].ffill(limit=2)
    minute = f.index.hour * 60 + f.index.minute
    day = f.index.dayofweek
    f["time_sin"] = np.sin(2 * np.pi * minute / 1440)
    f["time_cos"] = np.cos(2 * np.pi * minute / 1440)
    f["day_sin"] = np.sin(2 * np.pi * day / 7)
    f["day_cos"] = np.cos(2 * np.pi * day / 7)
    a = f.to_numpy(np.float32)
    y = speed.to_numpy(np.float32)
    buckets = {k: [] for k in ["train", "val", "test"]}
    for end in range(lookback - 1, n - horizon):
        target = end + horizon
        hist = a[end - lookback + 1 : end + 1]
        if not np.isfinite(hist).all() or not np.isfinite(y[target]):
            continue
        # Purge target windows whose forecast origin precedes split boundary, so training labels are not later than validation/test origins.
        split = "train" if target < cut1 else ("val" if target < cut2 else "test")
        if (split == "val" and end < cut1) or (split == "test" and end < cut2):
            continue
        buckets[split].append((hist.copy(), y[target], f.index[target], a[end, 0]))
    result = {}
    for k, rows in buckets.items():
        if len(rows) < 30:
            raise ValueError(
                f"Only {len(rows)} valid {k} windows. Collect more complete data."
            )
        X, Y, T, P = zip(*rows)
        result[k] = (np.stack(X), np.asarray(Y), pd.DatetimeIndex(T), np.asarray(P))
    return result, list(f.columns)


def fit_rnn(kind, Xtrain, ytrain, Xval, yval, directory, epochs=60, batch_size=256):
    device = torch.device("cpu")
    torch.manual_seed(SEED)
    model = RecurrentForecast(kind, Xtrain.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    best = float("inf")
    stale = 0
    history = []
    gen = torch.Generator().manual_seed(SEED)
    tr = DataLoader(
        TensorDataset(torch.from_numpy(Xtrain), torch.from_numpy(ytrain)),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    va = DataLoader(
        TensorDataset(torch.from_numpy(Xval), torch.from_numpy(yval)),
        batch_size=batch_size,
        num_workers=0,
    )
    best_path = directory / f"{kind.lower()}.pt"
    for epoch in range(epochs):
        model.train()
        total = 0
        num = 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(y)
            num += len(y)
        model.eval()
        err = 0
        count = 0
        with torch.inference_mode():
            for x, y in va:
                x, y = x.to(device), y.to(device)
                err += (model(x) - y).abs().sum().item()
                count += len(y)
        val = err / count
        history.append(
            {"epoch": epoch + 1, "train_huber": total / num, "val_scaled_mae": val}
        )
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(kind, epoch + 1, "validation scaled MAE", round(val, 4))
        if val < best - 1e-5:
            best = val
            stale = 0
            torch.save(model.state_dict(), best_path)
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    pd.DataFrame(history).to_csv(directory / f"{kind.lower()}_history.csv", index=False)
    return model


def predict_rnn(model, X, ys):
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), 512):
            out.append(model(torch.from_numpy(X[i : i + 512])).cpu().numpy())
    return np.maximum(0, ys.inverse_transform(np.concatenate(out)[:, None]).ravel())


def forecast_scores(y, p, threshold):
    true = (y < threshold).astype(int)
    pred = (p < threshold).astype(int)
    pr, re, f1, _ = precision_recall_fscore_support(
        true, pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(true, pred, labels=[0, 1]).ravel()
    return dict(
        MAE_kmh=mean_absolute_error(y, p),
        RMSE_kmh=np.sqrt(mean_squared_error(y, p)),
        R2=r2_score(y, p),
        congestion_accuracy=accuracy_score(true, pred),
        congestion_precision=pr,
        congestion_recall=re,
        congestion_F1=f1,
        congestion_balanced_accuracy=(
            balanced_accuracy_score(true, pred) if len(np.unique(true)) == 2 else np.nan
        ),
        congestion_support=int(true.sum()),
        noncongestion_support=int((true == 0).sum()),
        TN=int(tn),
        FP=int(fp),
        FN=int(fn),
        TP=int(tp),
    )


def fit_suite(data, directory, sensor, threshold, epochs, report):
    directory.mkdir(parents=True)
    windows, features = make_windows(data, 12, 3)
    xtrain, ytrain, _, _ = windows["train"]
    xs = StandardScaler().fit(xtrain.reshape(-1, xtrain.shape[-1]))
    ys = StandardScaler().fit(ytrain[:, None])
    joblib.dump(
        {"x_scaler": xs, "y_scaler": ys, "features": features},
        directory / "scalers.joblib",
    )
    xx = {
        k: xs.transform(v[0].reshape(-1, len(features)))
        .reshape(v[0].shape)
        .astype(np.float32)
        for k, v in windows.items()
    }
    yval = windows["val"][1]
    preds = {k: {"Persistence": windows[k][3]} for k in ("val", "test")}
    report("Fitting XGBoost")
    xmodel = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.035,
        objective="reg:squarederror",
        eval_metric="mae",
        tree_method="hist",
        early_stopping_rounds=30,
        random_state=SEED,
        n_jobs=4,
    )
    xmodel.fit(
        flatten(xx["train"]),
        ytrain,
        eval_set=[(flatten(xx["val"]), yval)],
        verbose=False,
    )
    xmodel.save_model(str(directory / "xgboost.json"))
    for k in preds:
        preds[k]["XGBoost"] = np.maximum(0, xmodel.predict(flatten(xx[k])))
    for kind in ["LSTM", "GRU"]:
        report("Fitting " + kind)
        net = fit_rnn(
            kind,
            xx["train"],
            ys.transform(ytrain[:, None]).ravel(),
            xx["val"],
            ys.transform(yval[:, None]).ravel(),
            directory,
            epochs,
        )
        for k in preds:
            preds[k][kind] = predict_rnn(net, xx[k], ys)
    chosen = min(preds["val"], key=lambda k: mean_absolute_error(yval, preds["val"][k]))
    rows = [
        {
            "split": "validation" if k == "val" else "test",
            "model": m,
            **forecast_scores(windows[k][1], p, threshold),
        }
        for k in preds
        for m, p in preds[k].items()
    ]
    pd.DataFrame(rows).to_csv(directory / "model_comparison.csv", index=False)
    pd.DataFrame(
        {
            "timestamp": windows["test"][2],
            "actual_speed_kmh": windows["test"][1],
            **preds["test"],
        }
    ).to_csv(directory / "test_predictions.csv", index=False)
    meta = dict(
        sensor=sensor,
        source="uploaded series",
        features=features,
        lookback=12,
        horizon=3,
        bin_seconds=300,
        threshold_kmh=threshold,
        selected=chosen,
        hidden_size=128,
        seed=SEED,
    )
    (directory / "metadata.json").write_text(json.dumps(meta, indent=2))
