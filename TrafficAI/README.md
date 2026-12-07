# Traffic AI

A local Streamlit workspace for the Fast50 traffic project. Start with the included junction frame, then analyze your own stationary-camera footage.

## Launch

On Windows, double-click **Start Traffic AI.cmd**. On this computer it uses the prepared Python environment. If you move the project to another computer, install Python 3.10 or 3.11 and run the launcher from the extracted folder. The first launch there installs dependencies and needs internet access. CPU inference works. For GPU inference, use a Python environment with a compatible CUDA-enabled PyTorch and torchvision pair.

To launch manually from this directory in a prepared environment:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

## Switch to the final detector

Open **Additional features → Model library**, choose your trusted `best.pt`, and click **Add and activate**. The file is checked as an Ultralytics detection model and saved in `models/`. The **Additional settings → Active detector** menu switches every inference workflow. You can also copy a checkpoint into `models/` and refresh the page. When different files share a name, the uploader adds a content fingerprint to the new filename. Only load model and scaler files from training runs you trust. This application binds to the loopback address.

Both supplied files contain the same checkpoint at epoch 32 of a planned 50. Validation at that checkpoint was 0.71668 precision, 0.58031 recall, 0.64676 mAP50 and 0.42118 mAP50–95. Stripped final detectors can be used for inference even when epoch or optimizer metadata is absent. The library also offers detector-only ONNX export and a recovery command for the training server. The UI leaves the running training job under your control.

## Analyze a camera

1. Open **Traffic monitor → Video analysis**. Upload a constant-frame-rate video or use the included five-second clip. The example is a resized, temporally sampled excerpt of your traffic test video `14552312-hd_1920_1080_50fps.mp4`.
2. Open **Scene setup**. A full-frame region and horizontal midline work for an initial tracking test. Edit the JSON or import an existing Fast50 scene. Click **Apply scene** and inspect the overlay. Download the scene to reuse it in another session.
3. Define disjoint lane polygons in original-frame pixels. For physical density, enter the real length in metres of the road segment inside each lane polygon. For speed, add at least four non-collinear road-surface pixel points and corresponding surveyed coordinates in metres. For calendar timestamps, supply the actual recording start in `start_utc`.
4. Return to **Video analysis** and click **Analyze video**. ByteTrack tracks vehicles automatically. The reports archive includes tracks, crossings, lane metrics, class/direction count summaries, the scene and run metadata. Download the annotated MP4 separately. Session results are temporary. Download them before closing the app.

Tracks use the bottom center of each vehicle box as the road contact point. Every track can cross each directed gate once per clip. Reversing gate point order reverses direction labels. A polyline supports a nonlinear gate. Counts in lane regions are simultaneous vehicle observations. Per-gate crossings measure flow. Summing multiple gates on the same movement can count one vehicle more than once. Occlusions and ID switches can affect both measures.

Occupancy is the fraction of lane image pixels covered by the union of vehicle boxes. Speed uses homography and smoothed displacement. A stopped flag requires an estimated speed below 5 km/h for at least ten seconds. Calibrate and validate against independent measurements from the same fixed camera. A partial bin still reports its duration and hourly-equivalent flow. Forecasting uses complete five-minute bins.

## Forecast and evaluate

- **Forecast** accepts camera history with `timestamp,mean_speed_kmh`, Fast50 `metrics.csv`, or a METR-LA sensor matrix with timestamps in its first column and speeds in mph. Use one road or sensor per series. An hour of consecutive five-minute readings supports a persistence forecast 15 minutes ahead.
- For learned predictions, select **Existing Fast50 model folder** and enter the local folder containing `metadata.json`, `scalers.joblib`, and the relevant `xgboost.json`, `lstm.pt`, or `gru.pt`. Optional `model_comparison.csv` and `test_predictions.csv` populate the comparison graphs. Match the history to the training road, timezone and feature units.
- **Fit models on a CSV** trains XGBoost, LSTM and GRU and evaluates them alongside persistence. It requires at least 500 five-minute observations and enough complete windows in each chronological split. Models and scores persist in `forecast_models/`. The app selects by validation MAE and reports held-out MAE, RMSE, R² and congestion F1. The default congestion threshold is an editable 35 km/h.
- **Evaluation** plots recorded detector history and accepts additional YOLO11 or YOLOv8 `results.csv` files for comparison. Tracking evaluation computes MOTA and IDF1 from matched frames at IoU ≥ 0.50. Speed and gate-count evaluation use the CSV schemas displayed on those tabs.

The two detector checkpoints contain vehicle detection and validation data. Measured speeds require a calibrated camera. Learned congestion forecasts require a separately trained forecasting model and matching history. The bundled example has no surveyed calibration or ground truth.

## Where the CSVs come from

Image detection and video analysis start with a picture or video. After video analysis, use **Download CSV reports + scene** and extract the ZIP. Counts uses `crossings.csv`. Tracking and speed use `tracks.csv`. Evaluation can use these predictions directly from the latest run. For accuracy scores, supply independent labels from the same clip. Each evaluation tab has a blank CSV template with the required column names.

Detector evaluation reads the selected checkpoint. To compare extra training runs, use the `results.csv` alongside each run’s `weights/` directory on the training machine.

Forecast needs measured speed history. It can read `metrics.csv` from the latest video analysis or accept an exported history. Set the recording start time and calibrate the camera first. A 15-minute prediction requires 12 consecutive complete five-minute readings with valid speeds.
