import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from core import ROOT
from forecast import fit_suite, forecast_one


def load_series(upload, kind):
    if hasattr(upload, "seek"):
        upload.seek(0)
    data = pd.read_csv(upload)
    if kind == "METR-LA sensor speeds":
        sensor = st.selectbox("Sensor (values in mph)", list(data.columns[1:]))
        series = pd.DataFrame(
            {
                "mean_speed_kmh": pd.to_numeric(data[sensor], errors="coerce").replace(
                    0, np.nan
                )
                * 1.609344
            }
        )
        series.index = pd.DatetimeIndex(
            pd.to_datetime(data.iloc[:, 0], errors="raise")
        ).as_unit("ns")
        if series.index.min().year < 2000:
            raise ValueError("Expected a date/time in the first METR-LA column.")
    else:
        if not {"timestamp", "mean_speed_kmh"} <= set(data):
            raise ValueError("The CSV needs timestamp and mean_speed_kmh columns.")
        sensor = "camera_ALL"
        if "lane" in data:
            data = data[data.lane == "ALL"]
        if "complete" in data:
            data = data[data.complete.astype(str).str.lower().isin(["true", "1"])]
        if "duration_s" in data:
            data = data[(data.duration_s - 300).abs() <= 1]
        if data.empty:
            raise ValueError(
                "No complete five-minute records. Supply a longer history from the same road."
            )
        columns = [
            "mean_speed_kmh",
            "mean_vehicle_count",
            "occupancy_pct",
            "density_veh_per_km_per_lane",
            "flow_veh_per_hour",
        ]
        series = data[[c for c in columns if c in data]].apply(
            pd.to_numeric, errors="coerce"
        )
        series.index = pd.DatetimeIndex(
            pd.to_datetime(data.timestamp, utc=True, errors="raise")
        ).as_unit("ns")
    if series.index.hasnans or series.index.has_duplicates:
        raise ValueError("Supply unique, valid timestamps from one road or sensor.")
    return series.sort_index(), str(sensor)


def make_history(series, meta):
    data = series.tail(int(meta["lookback"])).copy()
    if (
        len(data) != meta["lookback"]
        or not (np.diff(data.index.asi8) == meta["bin_seconds"] * 10**9).all()
    ):
        raise ValueError(
            f"Supply {meta['lookback']} consecutive {meta['bin_seconds']//60}-minute readings."
        )
    minute = data.index.hour * 60 + data.index.minute
    day = data.index.dayofweek
    for name, values, period in [("time", minute, 1440), ("day", day, 7)]:
        data[name + "_sin"] = np.sin(2 * np.pi * values / period)
        data[name + "_cos"] = np.cos(2 * np.pi * values / period)
    missing = set(meta["features"]) - set(data)
    if missing:
        raise ValueError("Missing training features: " + ", ".join(sorted(missing)))
    hist = data[meta["features"]]
    if not np.isfinite(hist.to_numpy()).all() or (data.mean_speed_kmh < 0).any():
        raise ValueError(
            "The latest window needs valid measurements for every required feature."
        )
    return hist


def compare_forecasts(root):
    scored = root / "model_comparison.csv"
    if scored.is_file():
        scores = pd.read_csv(scored)
        split = st.selectbox(
            "Evaluation split",
            scores["split"].unique(),
            index=(
                list(scores["split"].unique()).index("test")
                if "test" in set(scores["split"])
                else 0
            ),
        )
        table = scores[scores.split == split].set_index("model")
        st.bar_chart(
            table[["MAE_kmh", "RMSE_kmh"]], stack=False, y_label="Speed error (km/h)"
        )
        st.dataframe(table, width="stretch")
        st.download_button(
            "Download model comparison",
            scored.read_bytes(),
            "model_comparison.csv",
            "text/csv",
        )
    preds = root / "test_predictions.csv"
    if preds.is_file():
        df = pd.read_csv(preds, parse_dates=["timestamp"]).set_index("timestamp")
        cols = [
            c
            for c in ["actual_speed_kmh", "Persistence", "XGBoost", "LSTM", "GRU"]
            if c in df
        ]
        st.line_chart(df[cols].head(288), y_label="Held-out speed (km/h)")


def forecast_page(heading):
    heading(
        "Congestion prediction",
        "Forecast",
        "Estimate road speed 15 minutes ahead from one hour of five-minute readings.",
    )
    directory = ROOT / "forecast_models"
    directory.mkdir(exist_ok=True)
    choices = [
        p
        for p in sorted(directory.iterdir())
        if p.is_dir() and (p / "metadata.json").is_file()
    ]
    if (directory / "metadata.json").is_file():
        choices.insert(0, directory)
    method = st.selectbox(
        "Forecast workspace",
        [
            "Persistence baseline",
            "Fit models on a CSV",
            *["Saved · " + p.name for p in choices],
        ],
    )
    root = None
    meta = dict(lookback=12, horizon=3, bin_seconds=300, features=["mean_speed_kmh"])
    if method.startswith("Saved · "):
        root = next(p for p in choices if "Saved · " + p.name == method)
    if root:
        meta = json.loads((root / "metadata.json").read_text())
        if meta["bin_seconds"] != 300 or meta["horizon"] != 3:
            raise ValueError(
                "This workspace expects Fast50 five-minute bins and a 15-minute horizon."
            )
        st.caption(
            f"Training source: {meta.get('source','Unknown')} · Sensor: {meta.get('sensor','Unknown')} · Validation choice: {meta['selected']}"
        )
        with st.expander("Forecast model comparison"):
            compare_forecasts(root)
    if method == "Persistence baseline":
        st.caption(
            "Persistence carries the last measured speed forward. Add a trained forecast folder or fit XGBoost, LSTM and GRU on a longer history to compare them."
        )
    kind = st.radio(
        "History format",
        ["Camera metrics (km/h)", "METR-LA sensor speeds"],
        horizontal=True,
    )
    recent = st.session_state.get("last_video")
    camera = kind == "Camera metrics (km/h)"
    if camera:
        st.caption("Use metrics.csv from Traffic monitor → Video analysis → Download CSV reports + scene. Set the recording start time and calibrate the camera so the report contains timestamps and speeds.")
    else:
        st.caption("Use a METR-LA sensor-speed export with timestamps in the first column and one column per sensor in mph.")
    source = "Upload history"
    if recent and camera:
        source = st.radio("History source", ["Latest video analysis", "Upload history"], horizontal=True)
    if source == "Latest video analysis":
        file = Path(recent[1]) / "metrics.csv"
    else:
        file = st.file_uploader("Speed history CSV", type="csv", key="forecast_csv")
    required = 500 if method == "Fit models on a CSV" else meta["lookback"]
    if file is None:
        st.info(f"This workflow needs at least {required} five-minute readings. A short clip works for vehicle tracking and counting.")
        return
    try:
        data, sensor = load_series(file, kind)
        if method != "Fit models on a CSV":
            make_history(data, meta)
    except ValueError as exc:
        st.info(f"Speed history needs attention. {exc}")
        return
    st.line_chart(data.mean_speed_kmh.tail(288), y_label="Measured speed (km/h)")
    if method == "Fit models on a CSV":
        st.caption(
            "Compares persistence, XGBoost, LSTM and GRU on chronological 70/15/15 splits. Validation MAE selects the model. The held-out test split measures error."
        )
        threshold = st.number_input("Congestion threshold (km/h)", 1.0, 150.0, 35.0)
        epochs = st.number_input("Maximum recurrent training epochs", 1, 100, 30)
        if st.button("Train and compare", type="primary"):
            dest = directory / ("run-" + uuid.uuid4().hex[:10])
            try:
                with st.status("Training forecast models…", expanded=True) as status:
                    fit_suite(data, dest, sensor, threshold, epochs, status.write)
                    status.update(label="Forecast models saved", state="complete")
            except Exception:
                import shutil

                shutil.rmtree(dest, ignore_errors=True)
                raise
            st.success(
                f"Choose Saved · {dest.name} in Forecast workspace to predict or review scores."
            )
        return
    models = ["Persistence"]
    if root:
        models += [
            n
            for n, f in [
                ("XGBoost", "xgboost.json"),
                ("LSTM", "lstm.pt"),
                ("GRU", "gru.pt"),
            ]
            if (root / f).exists()
        ]
    picked = st.selectbox(
        "Forecast model",
        models,
        index=(
            models.index(meta.get("selected", "Persistence"))
            if meta.get("selected") in models
            else 0
        ),
    )
    threshold = (
        meta["threshold_kmh"]
        if root
        else st.number_input("Congestion threshold (km/h)", 1.0, 150.0, 35.0)
    )
    if st.button("Predict next 15 minutes", type="primary"):
        hist = make_history(data, meta)
        if picked == "Persistence":
            speed = float(hist.mean_speed_kmh.iloc[-1])
        else:
            speed = forecast_one(hist, root, picked)["speed_kmh"]
        when = hist.index[-1] + pd.Timedelta(minutes=15)
        a, b = st.columns(2)
        a.metric("Predicted speed", f"{speed:.1f} km/h")
        b.metric(
            "Predicted state", "Congested" if speed < threshold else "Free-flowing"
        )
        st.caption(
            f"{when.isoformat()} · {picked} · Congestion threshold {threshold:g} km/h"
        )


def tracking_scores(truth, pred):
    import motmetrics as mm

    cols = ["x1", "y1", "x2", "y2"]
    frames = []
    for df in [truth, pred]:
        if not {"frame", "track_id", *cols} <= set(df):
            raise ValueError("Tracks need frame, track_id, x1, y1, x2 and y2.")
        if df.duplicated(["frame", "track_id"]).any():
            raise ValueError("Duplicate frame / track ID pair.")
        frames.append(dict(tuple(df.groupby("frame"))))
    empty = pd.DataFrame(columns=["track_id", *cols])
    acc = mm.MOTAccumulator(auto_id=True)
    for frame in sorted(frames[0].keys() | frames[1].keys()):
        g, p = (part.get(frame, empty) for part in frames)
        a = g[cols].to_numpy(float)[:, None, :]
        b = p[cols].to_numpy(float)[None, :, :]
        intersect = np.maximum(
            0,
            np.minimum(a[:, :, 2:], b[:, :, 2:]) - np.maximum(a[:, :, :2], b[:, :, :2]),
        ).prod(axis=2)
        union = (
            (a[:, :, 2:] - a[:, :, :2]).prod(axis=2)
            + (b[:, :, 2:] - b[:, :, :2]).prod(axis=2)
            - intersect
        )
        iou = intersect / np.maximum(union, 1e-9)
        acc.update(
            g.track_id.tolist(),
            p.track_id.tolist(),
            np.where(iou >= 0.5, 1 - iou, np.nan),
        )
    return mm.metrics.create().compute(
        acc,
        metrics=["mota", "idf1", "num_switches", "precision", "recall"],
        name="Tracking",
    )


def evaluation_page(heading, path, stamp, record, tmp):
    heading(
        "Model performance",
        "Evaluation",
        "Inspect recorded validation metrics and compare predictions with independent ground truth.",
    )
    view = st.segmented_control(
        "Evaluation type",
        ["Detector", "Tracking", "Counts", "Speed"],
        default="Detector",
        label_visibility="collapsed",
    )
    if view == "Detector":
        if not path:
            st.info("Add a checkpoint in Additional features → Model library.")
            return
        rec = record(str(path), stamp)
        labels = {
            "metrics/precision(B)": "Precision",
            "metrics/recall(B)": "Recall",
            "metrics/mAP50(B)": "mAP50",
            "metrics/mAP50-95(B)": "mAP50–95",
        }
        for slot, (key, label) in zip(st.columns(4), labels.items()):
            val = rec["metrics"].get(key)
            slot.metric(label, "—" if val is None else f"{val:.3f}")
        st.caption(f"Validation metrics saved in {path.name}.")
        runs = {path.name: pd.DataFrame(rec["history"])}
        with st.expander("Compare another training run (optional)"):
            st.caption("On your training machine, open the YOLO run folder containing weights/. Its results.csv records validation metrics for each epoch.")
            uploads = st.file_uploader("Training results.csv", type="csv", accept_multiple_files=True)
        for i, f in enumerate(uploads, 1):
            df = pd.read_csv(f)
            df.columns = df.columns.str.strip()
            runs[f"{i} · {f.name}"] = df
        field = st.selectbox(
            "Metric",
            list(labels) + ["train/box_loss", "val/box_loss"],
            format_func=lambda v: labels.get(v, v),
        )
        series = {
            n: d.set_index("epoch")[field]
            for n, d in runs.items()
            if {"epoch", field} <= set(d)
        }
        if series:
            st.line_chart(
                pd.DataFrame(series), x_label="Epoch", y_label=labels.get(field, field)
            )
        else:
            st.info("Upload a YOLO results.csv with epoch and metric columns.")
        if not runs[path.name].empty:
            st.download_button(
                "Download checkpoint history",
                runs[path.name].to_csv(index=False),
                "training-history.csv",
                "text/csv",
            )
        return
    source_file = "crossings.csv" if view == "Counts" else "tracks.csv"
    schema, instructions = {
        "Counts": ("gate,direction,count", "Watch the same clip and tally vehicles moving across each gate in each direction. Use the gate names from Scene setup and include both positive and negative counts, including zeros."),
        "Tracking": ("frame,track_id,x1,y1,x2,y2", "Label the vehicles in the same clip with pixel bounding boxes and consistent vehicle IDs. Frame numbers start at 1. Matching uses IoU ≥ 0.50."),
        "Speed": ("frame,track_id,speed_kmh", "Use independent speed measurements such as radar or timing over a surveyed distance. Match each reading to the frame and track ID in tracks.csv."),
    }[view]
    st.write(instructions)
    st.download_button("Download blank ground-truth template", schema + "\n", f"{view.lower()}-ground-truth.csv", "text/csv")
    truth = st.file_uploader("Your completed ground-truth CSV", type="csv", key="truth_" + view)
    recent = st.session_state.get("last_video")
    predicted = None
    use_recent = recent and not st.checkbox("Use predictions from another video run", key="other_" + view)
    if use_recent:
        predicted = Path(recent[1]) / source_file
        st.caption(f"Using {source_file} from the latest video analysis in this session.")
    else:
        st.caption(f"To get {source_file}, analyze a video in Traffic monitor, choose Download CSV reports + scene, and extract the ZIP.")
        predicted = st.file_uploader("Predicted " + source_file, type="csv", key="pred_" + view)
    if not truth or predicted is None:
        return
    g = pd.read_csv(truth)
    if not set(schema.split(",")) <= set(g.columns) or g.empty:
        st.info("Fill the template with observations from the same clip before scoring.")
        return
    p = pd.read_csv(predicted)
    if view == "Tracking":
        result = tracking_scores(g, p)
    elif view == "Counts":
        cols = ["gate", "direction"]
        pred = p.groupby(cols).size().rename("predicted").reset_index()
        result = (
            g[cols + ["count"]]
            .merge(pred, on=cols, how="outer", validate="one_to_one")
            .fillna(0)
        )
        result["absolute_error"] = (result["count"] - result.predicted).abs()
        if len(result):
            st.metric("Count MAE", f"{result.absolute_error.mean():.2f}")
    else:
        cols = ["frame", "track_id", "speed_kmh"]
        result = (
            g[cols]
            .merge(
                p[cols],
                on=cols[:2],
                how="left",
                suffixes=("_measured", "_predicted"),
                validate="one_to_one",
            )
            .dropna()
        )
        if result.empty:
            st.info("No matched speed measurements.")
            return
        error = result.speed_kmh_measured - result.speed_kmh_predicted
        a, b, c = st.columns(3)
        a.metric("Speed MAE", f"{error.abs().mean():.2f} km/h")
        b.metric("Speed RMSE", f"{np.sqrt((error**2).mean()):.2f} km/h")
        c.metric("Matched samples", f"{len(error)} / {len(g)}")
    st.dataframe(result, width="stretch")
    st.download_button(
        "Download evaluation CSV",
        result.to_csv(index=view == "Tracking"),
        "evaluation.csv",
        "text/csv",
    )
