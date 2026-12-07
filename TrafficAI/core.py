from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
import hashlib
import json
import os
import shutil
import subprocess
import threading
import uuid
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
ASSETS = ROOT / "assets"
MODEL_LIBRARY_LOCK = threading.Lock()
os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(gettempdir()) / "traffic-ai-settings")
)
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
from ultralytics import YOLO


def read_detector(path):
    model = YOLO(str(path))
    if model.task != "detect":
        raise ValueError("Choose an Ultralytics object detection checkpoint.")
    return model


def install_detector(upload):
    name = Path(upload.name).name
    if Path(name).suffix.lower() != ".pt":
        raise ValueError("Choose a .pt checkpoint.")
    digest = hashlib.sha256(upload.getbuffer()).hexdigest()
    with TemporaryDirectory(dir=MODELS) as td:
        staged = Path(td) / "candidate.pt"
        staged.write_bytes(upload.getbuffer())
        read_detector(staged)
        with MODEL_LIBRARY_LOCK:
            destination = MODELS / name
            if (
                destination.exists()
                and hashlib.sha256(destination.read_bytes()).hexdigest() != digest
            ):
                destination = MODELS / f"{Path(name).stem}-{digest[:12]}.pt"
            if not destination.exists():
                staged.replace(destination)
    return destination.name


def default_scene(w, h):
    return {
        "frame_size": [w, h],
        "fixed_camera": True,
        "start_utc": None,
        "road_image_points": [],
        "road_world_points_m": [],
        "lanes": {
            "scene": {
                "polygon": [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                "length_m": None,
            }
        },
        "gates": {
            "midline": {"points": [[0, h // 2], [w - 1, h // 2]], "lane": "scene"}
        },
    }


def frame_from(path):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(
                "Could not decode the first frame. Choose another video or encode it as MP4."
            )
        return frame
    finally:
        cap.release()


def load_image(src):
    with Image.open(src) as img:
        return cv2.cvtColor(
            np.array(ImageOps.exif_transpose(img).convert("RGB")), cv2.COLOR_RGB2BGR
        )


def detect_image(model, frame, conf, size, device):
    result = model.predict(frame, imgsz=size, conf=conf, device=device, verbose=False)[
        0
    ]
    rows = []
    palette = [
        (91, 222, 147),
        (59, 178, 253),
        (234, 179, 109),
        (248, 163, 214),
        (240, 223, 91),
    ]
    annotated = frame.copy()
    for row in result.boxes.data.cpu().tolist():
        x1, y1, x2, y2, score, cls = row
        name = model.names[int(cls)]
        rows.append([name, score, x1, y1, x2, y2])
        color = palette[int(cls) % len(palette)]
        x, y = int(x1), int(y1)
        cv2.rectangle(annotated, (x, y), (int(x2), int(y2)), color, 2, cv2.LINE_AA)
        label = f"{name} {score:.2f}"
        scale = max(0.34, min(0.65, frame.shape[1] / 2300))
        (tw, th), base = cv2.getTextSize(label, 0, scale, 1)
        top = max(0, y - th - base - 4)
        cv2.rectangle(annotated, (x, top), (x + tw + 5, top + th + base + 4), color, -1)
        cv2.putText(
            annotated,
            label,
            (x + 2, top + th + 1),
            0,
            scale,
            (19, 34, 29),
            1,
            cv2.LINE_AA,
        )
    return annotated, pd.DataFrame(
        rows, columns=["class", "confidence", "x1", "y1", "x2", "y2"]
    )


def save_input(upload, folder):
    key = uuid.uuid5(uuid.NAMESPACE_OID, str(upload.file_id)).hex
    path = folder / (key + Path(upload.name).suffix.lower())
    if not path.exists():
        path.write_bytes(upload.getbuffer())
    return path


def finalize_run(folder, source_name):
    meta_path = folder / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["source"] = source_name
    meta_path.write_text(json.dumps(meta, indent=2))
    try:
        import imageio_ffmpeg

        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(folder / "annotated.mp4"),
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(folder / "playback.mp4"),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
    except (ImportError, OSError, subprocess.SubprocessError):
        (folder / "playback.mp4").unlink(missing_ok=True)
    with zipfile.ZipFile(
        folder / "reports.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for file in [*folder.glob("*.csv"), meta_path, folder / "scene.json"]:
            z.write(file, file.name)


def export_detector(path, folder, imgsz):
    with TemporaryDirectory(dir=folder) as temp:
        copied = Path(temp) / "detector.pt"
        shutil.copyfile(path, copied)
        output = read_detector(copied).export(
            format="onnx", imgsz=imgsz, device="cpu", simplify=False, opset=17
        )
        target = folder / f"{path.stem}-{imgsz}.onnx"
        shutil.move(output, target)
        return target
