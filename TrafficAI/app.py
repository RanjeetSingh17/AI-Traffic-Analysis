from pathlib import Path
from tempfile import TemporaryDirectory
import html
import json
import shutil
import uuid

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from core import (
    ASSETS,
    MODELS,
    ROOT,
    default_scene,
    detect_image,
    export_detector,
    finalize_run,
    frame_from,
    install_detector,
    load_image,
    read_detector,
    save_input,
)
from traffic import get_scene, process_video
from research import evaluation_page, forecast_page

st.set_page_config(page_title="Traffic AI · Observatory", page_icon="🚦", layout="wide")
st.html("""
<style>
.block-container {max-width:1450px;padding-top:2.6rem;padding-bottom:3rem}
h1,h2,h3 {letter-spacing:-.035em}
h1 {font-size:clamp(2.25rem,4vw,3.6rem);line-height:1.04;font-weight:730}
[data-testid="stSidebar"] {border-right:1px solid #d1d8cf}
.wordmark {display:flex;align-items:center;gap:11px;font-weight:780;font-size:1.45rem;letter-spacing:-.055em;margin:0 0 1.25rem}
.sign {width:35px;height:35px;display:grid;place-items:center;background:#16473e;border-radius:9px;color:#d8f0a8;font-size:23px}
.eyebrow,.figure-label {font:650 .71rem/1.4 ui-monospace,Consolas,monospace;letter-spacing:.12em;text-transform:uppercase;color:#437264}
.figure-label {padding:0 0 .45rem}
.meter {height:6px;background:#e4e9e1;border-radius:3px;overflow:hidden;margin:.28rem 0 .65rem}
.meter i {display:block;height:100%;background:#21765c}
.mix-row {display:flex;justify-content:space-between;font-size:.92rem}
div[data-testid="stMetricValue"] {font-weight:670;letter-spacing:-.05em}
div[data-testid="stImage"] img {border-radius:8px}
[data-testid="stSidebar"] .stRadio label {padding:.22rem .1rem}
</style>
""")
S = st.session_state
if "scratch" not in S:
    S.scratch = TemporaryDirectory(prefix="traffic-ai-")
tmp = Path(S.scratch.name)


def heading(group, title, subtitle):
    st.html(f'<div class="eyebrow">{group}</div>')
    st.title(title)
    st.caption(subtitle)


@st.cache_data(show_spinner=False, max_entries=12)
def model_record(path, stamp):
    detector = read_detector(path)
    ckpt = detector.ckpt
    return {
        "names": detector.names,
        "epoch": ckpt.get("epoch", -1),
        "args": ckpt.get("train_args", {}),
        "metrics": ckpt.get("train_metrics", {}),
        "history": ckpt.get("train_results", {}),
        "resume": ckpt.get("optimizer") is not None,
    }


def list_models():
    return sorted(
        (p.name for p in MODELS.glob("*.pt")),
        key=lambda n: (n.lower() != "best.pt", n.lower()),
    )


with st.sidebar:
    st.html('<div class="wordmark"><span class="sign">≋</span>Traffic AI</div>')
    page = st.radio(
        "Workspace",
        ["Traffic monitor", "Forecast"], # "Scene setup", "Evaluation" , "Additional features" bhi tha ise 
        key="page",
    )
    st.divider()
    options = list_models()
    if "use_next" in S:
        S.active_model = S.pop("use_next")
    with st.expander("Additional settings"):
        selected = st.selectbox(
            "Active detector", options, key="active_model", placeholder="Add a detector"
        )
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        size = st.select_slider(
            "Image size (px)", [320, 480, 640, 832, 960, 1280], value=832
        )
        device = st.selectbox(
            "Compute device", (["GPU", "CPU"] if torch.cuda.is_available() else ["CPU"])
        )
    device = 0 if device == "GPU" else "cpu"
path = MODELS / selected if selected else None
stamp = (path.stat().st_mtime_ns, path.stat().st_size) if path else None


def get_photo(frame_path):
    key = (
        str(path),
        stamp,
        str(frame_path),
        frame_path.stat().st_mtime_ns,
        conf,
        size,
        device,
    )
    if S.get("photo_key") != key:
        model = read_detector(path)
        output, rows = detect_image(model, load_image(frame_path), conf, size, device)
        S.photo = (output, rows, list(model.names.values()))
        S.photo_key = key
    return S.photo


def still_view(file, label):
    with st.spinner("Detecting vehicles…"):
        output, rows, names = get_photo(file)
    a, b = st.columns([2.3, 1], gap="large")
    with a:
        st.html('<div class="figure-label">Detection view</div>')
        st.image(output, channels="BGR", width="stretch")
        st.caption(
            f"{label}  ·  {output.shape[1]} × {output.shape[0]} px  ·  {selected}"
        )
    with b:
        st.metric("Vehicles in frame", len(rows))
        st.markdown("**Vehicle mix**")
        counts = rows["class"].value_counts()
        for name in names:
            count = int(counts.get(name, 0))
            pct = 100 * count / max(1, len(rows))
            st.html(
                f'<div class="mix-row"><span>{html.escape(name.title())}</span><b>{count}</b></div><div class="meter"><i style="width:{pct:.2f}%"></i></div>'
            )
    with st.expander("Detection details and downloads"):
        st.dataframe(rows, hide_index=True, width="stretch")
        st.download_button(
            "Detection CSV", rows.to_csv(index=False), "detections.csv", "text/csv"
        )
        st.download_button(
            "Annotated image",
            cv2.imencode(".jpg", output)[1].tobytes(),
            "detections.jpg",
            "image/jpeg",
        )


def video_results(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    counts = pd.read_csv(folder / "count_summary.csv")
    metrics = pd.read_csv(folder / "metrics.csv")
    st.subheader("Video results")
    cols = st.columns(3)
    cols[0].metric("Frames processed", meta["frames"])
    cols[1].metric("Gate crossings", int(counts["count"].sum()))
    cols[2].metric("Duration", f"{meta['frames']/meta['fps']:.1f} s")
    movie = folder / "playback.mp4"
    if movie.exists():
        st.video(str(movie))
    else:
        st.image(str(folder / "preview.jpg"))
        st.caption(
            "A preview frame is shown. Download the annotated MP4 for full playback."
        )
        movie = folder / "annotated.mp4"
    st.caption(
        f"{meta['source']} · {meta['weights']} · {meta['tracker']} · {meta['image_size']} px"
    )
    a, b = st.columns(2)
    a.download_button(
        "Download annotated video", movie.read_bytes(), "annotated.mp4", "video/mp4"
    )
    b.download_button(
        "Download CSV reports + scene",
        (folder / "reports.zip").read_bytes(),
        "traffic-reports.zip",
        "application/zip",
    )
    tab1, tab2 = st.tabs(["Lane metrics", "Directional counts"])
    with tab1:
        st.caption(
            "Five-minute bins. Short clips produce a partial bin. Flow is an hourly equivalent of observed gate crossings."
        )
        st.dataframe(metrics, hide_index=True, width="stretch")
    with tab2:
        if counts.empty:
            st.info("No tracked vehicle crossed a configured gate.")
        else:
            st.dataframe(counts, hide_index=True, width="stretch")


def monitor():
    heading(
        "Camera analytics",
        "Traffic monitor",
        "Inspect a road frame or track vehicles through a fixed-camera recording.",
    )
    mode = st.segmented_control(
        "Media",
        ["Upload image", "Video analysis"],
        default="Video analysis" if S.get("last_media") == "Video analysis" else "Upload image",
        key="monitor_media",
        label_visibility="collapsed",
    )
    S.last_media = mode or "Upload image"
    if S.last_media == "Upload image":
        photo = st.file_uploader("Road image", type=["jpg", "jpeg", "png", "webp"])
        if photo:
            still_view(save_input(photo, tmp), photo.name)
    elif mode == "Video analysis":
        def clear_video_selection():
            S.pop("uploaded_video", None)
            S.pop("video_ref", None)

        video = st.file_uploader(
            "Upload a video",
            type=["mp4", "mov", "avi", "mkv"],
            key="video_upload",
            on_change=clear_video_selection,
        )
        if video is not None:
            S.uploaded_video = (str(save_input(video, tmp)), video.name)
        elif S.get("uploaded_video"):
            st.button("Remove selected video", on_click=clear_video_selection)
        if not S.get("uploaded_video"):
            return
        S.video_ref = S.uploaded_video
        file, label = S.video_ref
        file = Path(file)
        frame = frame_from(file)
        h, w = frame.shape[:2]
        scene = S.get("scenes", {}).get(str(file), default_scene(w, h))
        st.caption(
            f"{label} · {w} × {h} px. Edit lanes, gates and calibration in Scene setup. The default uses the full frame and one horizontal gate."
        )
        key = (
            str(file),
            selected,
            stamp,
            conf,
            size,
            device,
            json.dumps(scene, sort_keys=True),
        )
        if st.button("Analyze video", type="primary", icon=":material/play_arrow:"):
            folder = tmp / uuid.uuid4().hex
            folder.mkdir()
            scene_file = folder / "scene.json"
            scene_file.write_text(json.dumps(scene, indent=2))
            bar = st.progress(0, text="Starting tracker…")

            def progress(n, total, frame):
                bar.progress(
                    min(1.0, n / max(total, n)),
                    text=(
                        f"Tracking frame {n:,} of {total:,}"
                        if total
                        else f"Tracking frame {n:,}"
                    ),
                )

            try:
                process_video(
                    file,
                    scene_file,
                    path,
                    folder,
                    size,
                    conf,
                    device,
                    progress,
                )
                finalize_run(folder, label)
            except Exception:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            finally:
                bar.empty()
            S.last_video = (key, str(folder))
        if S.get("last_video", (None,))[0] == key:
            video_results(Path(S.last_video[1]))
        else:
            st.image(frame, channels="BGR", caption="First frame", width="stretch")


def scene_page():
    heading(
        "Camera geometry",
        "Scene setup",
        "Define the road regions and counting gates for a fixed camera.",
    )
    file, label = S.get("video_ref", (str(ASSETS / "junction.mp4"), "Example junction"))
    frame = frame_from(file)
    h, w = frame.shape[:2]
    scenes = S.setdefault("scenes", {})
    current = scenes.get(str(file), default_scene(w, h))
    upload = st.file_uploader(
        "Import a Fast50 scene JSON", type="json", key=f"scene_up_{Path(file).name}"
    )
    text_key = f"editor_{Path(file).name}"
    if upload and S.get("imported_scene") != (file, upload.file_id):
        S[text_key] = json.dumps(json.loads(upload.getvalue()), indent=2)
        S.imported_scene = (file, upload.file_id)
    a, b = st.columns([1.6, 1])
    with b:
        text = st.text_area(
            "Scene JSON · original-frame pixels",
            json.dumps(current, indent=2),
            height=360,
            key=text_key,
        )
        if st.button("Apply scene", type="primary"):
            scene = json.loads(text)
            test = tmp / "validate-scene.json"
            test.write_text(text)
            get_scene(test, w, h)
            if scene.get("start_utc"):
                pd.to_datetime(scene["start_utc"], utc=True, errors="raise")
            scenes[str(file)] = current = scene
            st.success("Scene applied to this recording.")
        st.download_button(
            "Download applied scene",
            json.dumps(current, indent=2),
            "scene.json",
            "application/json",
        )
    with a:
        for name, gate in current["gates"].items():
            pts = np.array(gate["points"], np.int32)
            cv2.polylines(frame, [pts], False, (47, 192, 255), 3)
            cv2.putText(
                frame,
                name,
                tuple(pts.mean(axis=0).astype(int)),
                0,
                0.75,
                (47, 192, 255),
                2,
            )
        for name, lane in current["lanes"].items():
            pts = np.array(lane["polygon"], np.int32)
            cv2.polylines(frame, [pts], True, (95, 224, 150), 3)
            cv2.putText(
                frame,
                name,
                tuple(pts.mean(axis=0).astype(int)),
                0,
                0.75,
                (95, 224, 150),
                2,
            )
        for x in range(0, w, max(1, w // 8)):
            cv2.putText(frame, str(x), (x + 2, 22), 0, 0.5, (255, 255, 255), 1)
        for y in range(max(1, h // 6), h, max(1, h // 6)):
            cv2.putText(frame, str(y), (4, y), 0, 0.5, (255, 255, 255), 1)
        st.image(
            frame, channels="BGR", caption=f"{label} · {w} × {h} px · applied geometry"
        )
        st.caption(
            "Select a recording in Traffic monitor → Video analysis to edit its scene."
        )
    with st.expander("Coordinates, measurement and direction"):
        st.write(
            "Use original image pixels from the top-left. Define a polygon for each lane and a two-point line or ordered polyline for each gate. Positive crossings move to the positive side of its directed segment in image coordinates. Each track counts once per gate."
        )
        st.write(
            "For speed and stopped-vehicle estimates, supply four or more paired road-surface points in pixels and surveyed metres. Supply each lane’s measured length for vehicles/km/lane. Set start_utc to the recording’s actual timestamp to produce forecast-ready time bins."
        )


def library():
    st.caption("Add a checkpoint from your training run and activate it. Switch saved models in Additional settings.")
    upload = st.file_uploader("Add a trusted Ultralytics detector (.pt)", type="pt")
    if st.button("Add and activate", disabled=not upload, type="primary"):
        with st.spinner("Checking detector…"):
            S.use_next = install_detector(upload)
        st.rerun()
    if not path:
        return
    rec = model_record(str(path), stamp)
    st.subheader(selected)
    epoch = rec["epoch"] + 1 if rec["epoch"] >= 0 else None
    a, b, c = st.columns(3)
    a.metric(
        "Saved epoch",
        f"{epoch} / {rec['args'].get('epochs','?')}" if epoch else "Stripped",
    )
    b.metric("Classes", len(rec["names"]))
    c.metric("Checkpoint size", f"{path.stat().st_size/1024**2:.1f} MiB")
    st.write(" · ".join(n.title() for n in rec["names"].values()))
    if selected in ("best (7).pt", "last (2).pt"):
        st.caption(
            "The two supplied epoch-32 files have the same SHA-256 digest. Either produces the same detector."
        )
    with st.expander("Checkpoint recovery"):
        if rec["resume"]:
            st.write(
                "Optimizer state is present. If the training job is interrupted, use your Fast50 script on the training server with the server-side checkpoint path."
            )
            st.code(
                'python Traffic_Monitoring_A100_Fast50.py --mode full --resume "/path/to/weights/last.pt"',
                language="bash",
            )
        else:
            st.info(
                "This detector has no saved optimizer state for resuming the original run."
            )
    with st.expander("Export detector to ONNX"):
        st.caption(f"Exports a fixed {size} × {size} detector at opset 17.")
        export_key = (selected, stamp, size)
        if st.button("Create ONNX file"):
            with st.spinner("Exporting detector…"):
                S.onnx_export = (export_key, str(export_detector(path, tmp, size)))
        if S.get("onnx_export", (None,))[0] == export_key:
            f = Path(S.onnx_export[1])
            st.download_button("Download ONNX", f.read_bytes(), f.name)


try:
    if page == "Additional features":
        st.title("Additional features")
        with st.expander("Model library", expanded=True):
            library()
    elif page == "Forecast":
        forecast_page(heading)
    elif page == "Evaluation":
        evaluation_page(heading, path, stamp, model_record, tmp)
    elif page == "Scene setup":
        scene_page()
    elif path:
        monitor()
    else:
        st.info("Open Additional features → Model library to add a trusted detector.")
except Exception as exc:
    st.error(f"{type(exc).__name__} · {exc}")
