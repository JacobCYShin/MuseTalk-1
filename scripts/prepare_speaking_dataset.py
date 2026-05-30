import argparse
import csv
import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


VIDEO_EXTS = {".mp4", ".mov", ".m4v"}
HEADER = "# meta_json"
PREVIEW_HEADER = "# preview_json"


@dataclass
class VideoRecord:
    source_path: str
    rel_path: str
    stem_key: str
    duration: float | None
    width: int | None
    height: int | None
    fps: float | None
    audio_sample_rate: int | None
    audio_channels: int | None
    status: str
    reason: str = ""


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required command not found: {name}")


def mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Any) -> None:
    mkdir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    mkdir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def log(message: str) -> None:
    print(message, flush=True)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    mkdir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_stem_key(rel_path: str) -> str:
    path = Path(rel_path)
    parts = [*path.parent.parts, path.stem]
    return "__".join(p for p in parts if p not in ("", "."))


def get_camera_name(rel_path: str) -> str:
    parts = Path(rel_path).parts
    if parts:
        return parts[0]
    return "root"


def select_crop_profile(args: argparse.Namespace, row: dict[str, Any]) -> dict[str, Any]:
    profile = {
        "crop_size": args.crop_size,
        "crop_center_x": args.crop_center_x,
        "crop_center_y": args.crop_center_y,
    }
    if getattr(args, "crop_profiles", None):
        profiles = read_json(Path(args.crop_profiles).expanduser().resolve())
        camera_name = get_camera_name(row["rel_path"])
        if camera_name in profiles:
            selected = profiles[camera_name]
            profile["crop_size"] = int(selected.get("crop_size", profile["crop_size"]))
            profile["crop_center_x"] = float(selected.get("crop_center_x", profile["crop_center_x"]))
            profile["crop_center_y"] = float(selected.get("crop_center_y", profile["crop_center_y"]))
    return profile


def crop_box(width: int, height: int, crop_size: int, center_x: float, center_y: float) -> tuple[int, int, int, int]:
    side = min(width, height)
    if crop_size > 0:
        side = min(side, crop_size)
    x1 = int(round(width * center_x - side / 2))
    y1 = int(round(height * center_y - side / 2))
    x1 = max(0, min(x1, width - side))
    y1 = max(0, min(y1, height - side))
    return x1, y1, x1 + side, y1 + side


def crop_frame(frame: Image.Image, crop_size: int, center_x: float, center_y: float) -> Image.Image:
    x1, y1, x2, y2 = crop_box(frame.width, frame.height, crop_size, center_x, center_y)
    return frame.crop((x1, y1, x2, y2))


def frame_to_image(frame) -> Image.Image:
    return Image.fromarray(frame)


def load_face_cascade():
    import cv2

    cascade_names = [
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_frontalface_alt.xml",
    ]
    for name in cascade_names:
        cascade_path = Path(cv2.data.haarcascades) / name
        if cascade_path.exists():
            cascade = cv2.CascadeClassifier(str(cascade_path))
            if not cascade.empty():
                return cascade, str(cascade_path)
    raise RuntimeError("Unable to load an OpenCV Haar face cascade")


def load_face_mesh():
    import mediapipe as mp

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    return face_mesh, "mediapipe.face_mesh"


def load_face_landmarker(model_path: Path):
    import importlib

    vision = importlib.import_module("mediapipe.tasks.python.vision")
    base_options = importlib.import_module("mediapipe.tasks.python.core.base_options")
    running_mode = importlib.import_module("mediapipe.tasks.python.vision.core.vision_task_running_mode")

    options = vision.FaceLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
        running_mode=running_mode.VisionTaskRunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    return landmarker, "mediapipe.face_landmarker"


def detect_face_bbox(frame_rgb, cascade, max_dim: int = 960) -> tuple[int, int, int, int] | None:
    import cv2

    height, width = frame_rgb.shape[:2]
    scale = 1.0
    resized = frame_rgb
    if max(height, width) > max_dim:
        scale = max_dim / float(max(height, width))
        resized = cv2.resize(frame_rgb, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    if scale != 1.0:
        inv = 1.0 / scale
        x = int(round(x * inv))
        y = int(round(y * inv))
        w = int(round(w * inv))
        h = int(round(h * inv))
    return x, y, x + w, y + h


def detect_face_mesh_bbox(frame_rgb, face_mesh) -> tuple[tuple[int, int, int, int] | None, list[tuple[int, int]]]:
    height, width = frame_rgb.shape[:2]
    result = face_mesh.process(frame_rgb)
    if not result.multi_face_landmarks:
        return None, []

    landmarks = result.multi_face_landmarks[0].landmark
    xs = [int(round(lm.x * width)) for lm in landmarks]
    ys = [int(round(lm.y * height)) for lm in landmarks]
    x1 = max(min(xs), 0)
    y1 = max(min(ys), 0)
    x2 = min(max(xs), width - 1)
    y2 = min(max(ys), height - 1)

    key_indices = [33, 133, 362, 263, 1, 61, 291, 152]
    key_points = []
    for idx in key_indices:
        if idx < len(landmarks):
            lm = landmarks[idx]
            key_points.append((int(round(lm.x * width)), int(round(lm.y * height))))
    return (x1, y1, x2, y2), key_points


def detect_face_landmarker_bbox(frame_rgb, landmarker) -> tuple[tuple[int, int, int, int] | None, list[tuple[int, int]], list[tuple[int, int]]]:
    import mediapipe as mp

    height, width = frame_rgb.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None, [], []

    landmarks = result.face_landmarks[0]
    landmark_points = [(int(round(lm.x * width)), int(round(lm.y * height))) for lm in landmarks]
    xs = [x for x, _ in landmark_points]
    ys = [y for _, y in landmark_points]
    x1 = max(min(xs), 0)
    y1 = max(min(ys), 0)
    x2 = min(max(xs), width - 1)
    y2 = min(max(ys), height - 1)

    key_indices = [33, 133, 362, 263, 1, 61, 291, 152]
    key_points = []
    for idx in key_indices:
        if idx < len(landmarks):
            lm = landmarks[idx]
            key_points.append((int(round(lm.x * width)), int(round(lm.y * height))))
    return (x1, y1, x2, y2), key_points, landmark_points


def draw_boxes(image: Image.Image, face_bbox: tuple[int, int, int, int] | None, crop_bbox: tuple[int, int, int, int] | None) -> Image.Image:
    draw = ImageDraw.Draw(image)
    if crop_bbox:
        draw.rectangle(crop_bbox, outline="#2f80ed", width=4)
    if face_bbox:
        draw.rectangle(face_bbox, outline="#eb5757", width=4)
    return image


def draw_points(image: Image.Image, points: list[tuple[int, int]], color: str = "#f2c94c", radius: int = 4) -> Image.Image:
    draw = ImageDraw.Draw(image)
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=color)
    return image


def sample_frame_indices(total_frames: int) -> list[int]:
    if total_frames <= 0:
        return [0]
    mid = max(total_frames // 2, 0)
    last = max(total_frames - 1, 0)
    return [0, mid, last]


def read_frame_at_index(video_path: str, frame_index: int):
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Unable to read frame {frame_index} from {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def iterate_frames(video_path: str):
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def make_contact_sheet(images: list[Image.Image], labels: list[str], cols: int = 3) -> Image.Image:
    if not images:
        raise ValueError("No images supplied")
    font = ImageFont.load_default()
    label_height = 18
    cell_w = max(img.width for img in images)
    cell_h = max(img.height for img in images)
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for idx, (img, label) in enumerate(zip(images, labels)):
        row = idx // cols
        col = idx % cols
        x = col * cell_w
        y = row * (cell_h + label_height)
        resized = img.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x, y))
        draw.text((x + 4, y + 2), label, fill="black", font=font)
    return canvas


def sample_videos_by_camera(source_root: Path, videos_per_folder: int) -> list[Path]:
    per_camera: dict[str, list[Path]] = {}
    for path in iter_video_files(source_root):
        camera = path.relative_to(source_root).parts[0] if len(path.relative_to(source_root).parts) > 0 else "root"
        per_camera.setdefault(camera, []).append(path)
    selected = []
    for camera in sorted(per_camera):
        selected.extend(per_camera[camera][:videos_per_folder])
    return selected


def is_apple_double(path: Path) -> bool:
    return path.name.startswith("._")


def iter_video_files(source_root: Path) -> list[Path]:
    files = []
    for path in sorted(source_root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in VIDEO_EXTS:
            continue
        if is_apple_double(path):
            continue
        files.append(path)
    return files


def ffprobe(path: Path) -> dict[str, Any]:
    proc = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    return json.loads(proc.stdout)


def parse_fps(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    if "/" in value:
        num, den = value.split("/", 1)
        den_f = float(den)
        if den_f == 0:
            return None
        return float(num) / den_f
    return float(value)


def inspect_video(path: Path, source_root: Path) -> VideoRecord:
    rel_path = str(path.relative_to(source_root))
    stem_key = safe_stem_key(rel_path)
    try:
        data = ffprobe(path)
        video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
        audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
        if video is None:
            return VideoRecord(str(path), rel_path, stem_key, None, None, None, None, None, None, "broken", "no_video_stream")
        if audio is None:
            return VideoRecord(str(path), rel_path, stem_key, None, None, None, None, None, None, "broken", "no_audio_stream")
        duration = float(data.get("format", {}).get("duration", 0) or 0)
        if duration <= 0:
            return VideoRecord(str(path), rel_path, stem_key, duration, None, None, None, None, None, "broken", "zero_duration")
        return VideoRecord(
            source_path=str(path),
            rel_path=rel_path,
            stem_key=stem_key,
            duration=duration,
            width=int(video.get("width")) if video.get("width") else None,
            height=int(video.get("height")) if video.get("height") else None,
            fps=parse_fps(video.get("avg_frame_rate") or video.get("r_frame_rate")),
            audio_sample_rate=int(audio.get("sample_rate")) if audio.get("sample_rate") else None,
            audio_channels=int(audio.get("channels")) if audio.get("channels") else None,
            status="ok",
        )
    except Exception as exc:
        return VideoRecord(str(path), rel_path, stem_key, None, None, None, None, None, None, "broken", str(exc))


def record_to_dict(record: VideoRecord) -> dict[str, Any]:
    return {
        "source_path": record.source_path,
        "rel_path": record.rel_path,
        "stem_key": record.stem_key,
        "duration": record.duration,
        "width": record.width,
        "height": record.height,
        "fps": record.fps,
        "audio_sample_rate": record.audio_sample_rate,
        "audio_channels": record.audio_channels,
        "status": record.status,
        "reason": record.reason,
    }


def scan(args: argparse.Namespace) -> None:
    require_tool("ffprobe")
    source_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    manifest_dir = output_root / "manifests"
    files = iter_video_files(source_root)
    rows = []
    for index, path in enumerate(files, 1):
        record = inspect_video(path, source_root)
        rows.append(record_to_dict(record))
        if index % args.log_every == 0:
            print(f"scan: {index}/{len(files)} files inspected")
        if args.limit and index >= args.limit:
            break

    ok_rows = [row for row in rows if row["status"] == "ok"]
    broken_rows = [row for row in rows if row["status"] != "ok"]
    apple_double_count = sum(1 for path in source_root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTS and is_apple_double(path))

    write_jsonl(manifest_dir / "source_manifest.jsonl", rows)
    write_csv(manifest_dir / "broken_videos.csv", broken_rows, list(rows[0].keys()) if rows else ["source_path", "reason"])
    write_json(
        manifest_dir / "scan_summary.json",
        {
            "source_root": str(source_root),
            "total_real_videos": len(files),
            "ok_videos": len(ok_rows),
            "broken_videos": len(broken_rows),
            "excluded_apple_double_files": apple_double_count,
            "manifest": str(manifest_dir / "source_manifest.jsonl"),
        },
    )
    print(f"scan complete: ok={len(ok_rows)} broken={len(broken_rows)} apple_double_excluded={apple_double_count}")
    print(f"summary: {manifest_dir / 'scan_summary.json'}")


def normalized_paths(output_root: Path, row: dict[str, Any]) -> tuple[Path, Path]:
    rel = Path(row["rel_path"])
    video_out = output_root / "video_root_25fps" / rel.with_suffix(".mp4")
    wav_out = output_root / "video_audio_root" / rel.with_suffix(".wav")
    return video_out, wav_out


def ffmpeg_video_filter(max_height: int, crop_size: int, crop_center_x: float, crop_center_y: float) -> str | None:
    if crop_size > 0:
        side = f"min({crop_size}\\,min(iw\\,ih))"
        crop = (
            f"crop=w={side}:h={side}:"
            f"x=clip(iw*{crop_center_x}-{side}/2\\,0\\,iw-{side}):"
            f"y=clip(ih*{crop_center_y}-{side}/2\\,0\\,ih-{side})"
        )
        return crop
    if max_height > 0:
        return f"scale=-2:min({max_height}\\,ih)"
    return None


def normalize_one(
    row: dict[str, Any],
    output_root: Path,
    crf: int,
    max_height: int,
    crop_size: int,
    crop_center_x: float,
    crop_center_y: float,
    overwrite: bool,
) -> dict[str, Any]:
    source = Path(row["source_path"])
    video_out, wav_out = normalized_paths(output_root, row)
    mkdir(video_out.parent)
    mkdir(wav_out.parent)
    result = {**row, "normalized_mp4": str(video_out), "normalized_wav": str(wav_out), "normalize_status": "ok", "normalize_reason": ""}
    started = time.perf_counter()
    try:
        if overwrite or not video_out.exists():
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-r",
                "25",
            ]
            video_filter = ffmpeg_video_filter(max_height, crop_size, crop_center_x, crop_center_y)
            if video_filter:
                cmd.extend(["-vf", video_filter])
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-crf",
                    str(crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-b:a",
                    "128k",
                    "-map_metadata",
                    "-1",
                    str(video_out),
                ]
            )
            run(cmd)
        if overwrite or not wav_out.exists():
            run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-f",
                    "wav",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(wav_out),
                ]
            )
    except Exception as exc:
        result["normalize_status"] = "failed"
        result["normalize_reason"] = str(exc)
    result["normalize_seconds"] = round(time.perf_counter() - started, 3)
    return result


def normalize_task(task: tuple[dict[str, Any], Path, int, int, bool, dict[str, Any]]) -> dict[str, Any]:
    row, output_root, crf, max_height, overwrite, crop_profile = task
    return normalize_one(
        row,
        output_root,
        crf,
        max_height,
        int(crop_profile["crop_size"]),
        float(crop_profile["crop_center_x"]),
        float(crop_profile["crop_center_y"]),
        overwrite,
    )


def normalize(args: argparse.Namespace) -> None:
    require_tool("ffmpeg")
    output_root = Path(args.output_root).expanduser().resolve()
    manifest = Path(args.manifest).expanduser().resolve() if args.manifest else output_root / "manifests" / "source_manifest.jsonl"
    rows = [row for row in read_jsonl(manifest) if row.get("status") == "ok"]
    if args.limit:
        rows = rows[: args.limit]
    crop_profiles = [select_crop_profile(args, row) for row in rows]
    tasks = [
        (row, output_root, args.crf, args.max_height, args.overwrite, crop_profile)
        for row, crop_profile in zip(rows, crop_profiles, strict=True)
    ]
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    durations: list[float] = []
    log(
        "normalize start: "
        f"input={manifest} "
        f"items={len(rows)} "
        f"workers={args.workers} "
        f"crf={args.crf} "
        f"crop_size={args.crop_size or 'off'} "
        f"max_height={args.max_height or 'off'}"
    )
    if args.workers == 1:
        for index, task in enumerate(tasks, 1):
            row = normalize_task(task)
            results.append(row)
            durations.append(float(row.get("normalize_seconds") or 0.0))
            if index % args.log_every == 0:
                elapsed = time.perf_counter() - started
                avg = elapsed / index if index else 0.0
                remaining = max(len(rows) - index, 0) * avg
                log(f"normalize: {index}/{len(rows)} files processed elapsed={elapsed:.1f}s avg={avg:.2f}s/file eta={remaining/60:.1f}m")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_to_index = {executor.submit(normalize_task, task): index for index, task in enumerate(tasks, 1)}
            completed = 0
            indexed_results: list[tuple[int, dict[str, Any]]] = []
            for future in concurrent.futures.as_completed(future_to_index):
                row = future.result()
                indexed_results.append((future_to_index[future], row))
                durations.append(float(row.get("normalize_seconds") or 0.0))
                completed += 1
                if completed % args.log_every == 0:
                    elapsed = time.perf_counter() - started
                    avg = elapsed / completed if completed else 0.0
                    remaining = max(len(rows) - completed, 0) * avg
                    log(f"normalize: {completed}/{len(rows)} files processed elapsed={elapsed:.1f}s avg={avg:.2f}s/file eta={remaining/60:.1f}m")
            indexed_results.sort(key=lambda item: item[0])
            results = [row for _, row in indexed_results]

    ok_rows = [row for row in results if row["normalize_status"] == "ok"]
    failed_rows = [row for row in results if row["normalize_status"] != "ok"]
    write_jsonl(output_root / "manifests" / "normalized_manifest.jsonl", results)
    write_csv(output_root / "manifests" / "normalize_failed.csv", failed_rows, list(results[0].keys()) if results else ["source_path", "normalize_reason"])
    write_json(
        output_root / "manifests" / "normalize_summary.json",
        {
            "input_manifest": str(manifest),
            "normalized_ok": len(ok_rows),
            "normalized_failed": len(failed_rows),
            "video_root_25fps": str(output_root / "video_root_25fps"),
            "video_audio_root": str(output_root / "video_audio_root"),
            "max_height": args.max_height,
            "crop_size": args.crop_size,
            "crop_center_x": args.crop_center_x,
            "crop_center_y": args.crop_center_y,
            "crop_profiles": args.crop_profiles,
        },
    )
    total_elapsed = time.perf_counter() - started
    avg_task = statistics.mean(durations) if durations else 0.0
    log(f"normalize complete: ok={len(ok_rows)} failed={len(failed_rows)} elapsed={total_elapsed:.1f}s avg_task={avg_task:.2f}s/file")
    log(f"summary: {output_root / 'manifests' / 'normalize_summary.json'}")


def auto_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class AnalyzeFace:
    def __init__(self, device: str, config_file: str, checkpoint_file: str):
        from mmpose.apis import init_model
        from musetalk.utils.face_detection import FaceAlignment, LandmarksType

        self.device = device
        self.dwpose = init_model(config_file, checkpoint_file, device=device)
        self.facedet = FaceAlignment(LandmarksType._2D, flip_input=False, device=device)

    def __call__(self, image):
        import numpy as np
        from mmpose.apis import inference_topdown
        from mmpose.structures import merge_data_samples

        if image.ndim == 3:
            image_batch = np.expand_dims(image, axis=0)
        else:
            image_batch = image
        bbox = self.facedet.get_detections_for_batch(np.asarray(image_batch))
        results = inference_topdown(self.dwpose, np.asarray(image_batch)[0])
        results = merge_data_samples(results)
        keypoints = results.pred_instances.keypoints
        if len(keypoints) == 0:
            return [], bbox
        face_landmark = keypoints[0][23:91].astype("int32")
        return face_landmark, bbox


def make_meta_one(row: dict[str, Any], output_root: Path, analyzer: AnalyzeFace, overwrite: bool) -> dict[str, Any]:
    video_path = Path(row["normalized_mp4"])
    wav_path = Path(row["normalized_wav"])
    meta_path = output_root / "meta" / f"{row['stem_key']}.json"
    result = {**row, "meta_path": str(meta_path), "meta_name": meta_path.name, "meta_status": "ok", "meta_reason": ""}
    if meta_path.exists() and not overwrite:
        return result

    total_bbox_list = []
    total_pts_list = []
    isvalid = True
    video_height = video_width = face_height = face_width = 0
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        frame_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx == 0:
                video_height, video_width, _ = frame_bgr.shape
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pts_list, bbox_list = analyzer(frame_bgr)

            if len(bbox_list) > 0 and None not in bbox_list:
                bbox = [int(x) for x in bbox_list[0]]
            else:
                isvalid = False
                result["meta_status"] = "invalid"
                result["meta_reason"] = f"face_not_detected_frame_{frame_idx}"
                break

            if len(pts_list) > 0:
                pts = pts_list.tolist()
            else:
                isvalid = False
                result["meta_status"] = "invalid"
                result["meta_reason"] = f"landmark_not_detected_frame_{frame_idx}"
                break

            if frame_idx == 0:
                x1, y1, x2, y2 = bbox
                face_height, face_width = y2 - y1, x2 - x1

            total_pts_list.append(pts)
            total_bbox_list.append(bbox)
            frame_idx += 1

        cap.release()
        if total_frames == 0:
            total_frames = frame_idx

        meta_data = {
            "mp4_path": str(video_path),
            "wav_path": str(wav_path),
            "source_path": row["source_path"],
            "video_size": [int(video_height), int(video_width)],
            "face_size": [int(face_height), int(face_width)],
            "frames": int(total_frames),
            "face_list": total_bbox_list,
            "landmark_list": total_pts_list,
            "isvalid": bool(isvalid),
        }
        mkdir(meta_path.parent)
        write_json(meta_path, meta_data)
    except Exception as exc:
        result["meta_status"] = "failed"
        result["meta_reason"] = str(exc)
    return result


def meta(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root).expanduser().resolve()
    manifest = Path(args.manifest).expanduser().resolve() if args.manifest else output_root / "manifests" / "normalized_manifest.jsonl"
    rows = [row for row in read_jsonl(manifest) if row.get("normalize_status") == "ok"]
    if args.limit:
        rows = rows[: args.limit]
    device = args.device or auto_device()
    analyzer = AnalyzeFace(device, args.dwpose_config, args.dwpose_checkpoint)
    results = []
    for index, row in enumerate(rows, 1):
        results.append(make_meta_one(row, output_root, analyzer, args.overwrite))
        if index % args.log_every == 0:
            print(f"meta: {index}/{len(rows)} files analyzed")

    valid_rows = [row for row in results if row["meta_status"] == "ok"]
    invalid_rows = [row for row in results if row["meta_status"] != "ok"]
    write_jsonl(output_root / "manifests" / "meta_manifest.jsonl", results)
    write_csv(output_root / "manifests" / "meta_invalid.csv", invalid_rows, list(results[0].keys()) if results else ["meta_path", "meta_reason"])
    write_json(
        output_root / "manifests" / "meta_summary.json",
        {
            "input_manifest": str(manifest),
            "device": device,
            "meta_ok": len(valid_rows),
            "meta_invalid_or_failed": len(invalid_rows),
            "meta_root": str(output_root / "meta"),
        },
    )
    print(f"meta complete: ok={len(valid_rows)} invalid_or_failed={len(invalid_rows)}")
    print(f"summary: {output_root / 'manifests' / 'meta_summary.json'}")


def split(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root).expanduser().resolve()
    manifest = Path(args.manifest).expanduser().resolve() if args.manifest else output_root / "manifests" / "meta_manifest.jsonl"
    rows = [row for row in read_jsonl(manifest) if row.get("meta_status") == "ok"]
    min_frames = args.min_frames
    eligible = []
    too_short = []
    for row in rows:
        with Path(row["meta_path"]).open("r", encoding="utf-8") as f:
            meta_data = json.load(f)
        if meta_data.get("isvalid") and int(meta_data.get("frames", 0)) >= min_frames:
            eligible.append(row)
        else:
            too_short.append(row)

    rng = random.Random(args.seed)
    rng.shuffle(eligible)
    val_count = max(args.min_val, int(round(len(eligible) * args.val_ratio))) if eligible else 0
    val_count = min(val_count, len(eligible))
    val_rows = sorted(eligible[:val_count], key=lambda row: row["meta_name"])
    train_rows = sorted(eligible[val_count:], key=lambda row: row["meta_name"])

    train_path = output_root / "train.txt"
    val_path = output_root / "val.txt"
    for path, split_rows in ((train_path, train_rows), (val_path, val_rows)):
        with path.open("w", encoding="utf-8") as f:
            f.write(HEADER + "\n")
            for row in split_rows:
                f.write(row["meta_name"] + "\n")

    write_json(
        output_root / "manifests" / "split_summary.json",
        {
            "input_manifest": str(manifest),
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "min_frames": min_frames,
            "eligible": len(eligible),
            "excluded_by_validity_or_length": len(too_short),
            "train": len(train_rows),
            "val": len(val_rows),
            "train_txt": str(train_path),
            "val_txt": str(val_path),
            "note": "train.txt and val.txt include a header because musetalk.data.dataset.FaceDataset skips the first line.",
        },
    )
    print(f"split complete: train={len(train_rows)} val={len(val_rows)} excluded={len(too_short)}")
    print(f"summary: {output_root / 'manifests' / 'split_summary.json'}")


def qa(args: argparse.Namespace) -> None:
    require_tool("ffmpeg")
    output_root = Path(args.output_root).expanduser().resolve()
    manifest = Path(args.manifest).expanduser().resolve() if args.manifest else output_root / "manifests" / "meta_manifest.jsonl"
    rows = [row for row in read_jsonl(manifest) if row.get("meta_status") == "ok"]
    if args.limit:
        rows = rows[: args.limit]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.count]
    qa_dir = output_root / "qa_samples"
    mkdir(qa_dir)
    qa_rows = []
    for row in rows:
        video = Path(row["normalized_mp4"])
        image_out = qa_dir / f"{row['stem_key']}.jpg"
        clip_out = qa_dir / f"{row['stem_key']}.mp4"
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vf", "select=eq(n\\,0)", "-frames:v", "1", str(image_out)], check=False)
        if args.make_clips:
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-t", str(args.clip_seconds), "-c", "copy", str(clip_out)], check=False)
        qa_rows.append({"stem_key": row["stem_key"], "image": str(image_out), "clip": str(clip_out) if args.make_clips else "", "video": str(video)})
    write_json(output_root / "manifests" / "qa_summary.json", {"samples": qa_rows, "qa_dir": str(qa_dir)})
    print(f"qa complete: samples={len(qa_rows)} dir={qa_dir}")


def profile_crops(args: argparse.Namespace) -> None:
    source_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    selected = sample_videos_by_camera(source_root, args.videos_per_folder)
    if args.limit:
        selected = selected[: args.limit]

    profile_dir = output_root / "crop_profiles"
    mkdir(profile_dir)
    landmarker = None
    landmarker_name = ""
    face_mesh = None
    face_mesh_name = ""
    cascade = None
    cascade_name = ""
    detector_backend = args.face_detector
    model_path = Path(args.face_landmarker_model).expanduser().resolve()

    if detector_backend in ("auto", "mediapipe"):
        try:
            if model_path.exists():
                landmarker, landmarker_name = load_face_landmarker(model_path)
                detector_backend = "mediapipe.face_landmarker"
            else:
                raise FileNotFoundError(model_path)
        except Exception as exc:
            if detector_backend == "mediapipe":
                raise
            print(f"profile-crops: mediapipe face landmarker unavailable, trying face_mesh / haar ({exc})")

    if landmarker is None and detector_backend in ("auto", "mediapipe"):
        try:
            face_mesh, face_mesh_name = load_face_mesh()
            detector_backend = "mediapipe.face_mesh"
        except Exception as exc:
            if detector_backend == "mediapipe":
                raise
            print(f"profile-crops: mediapipe face mesh unavailable, falling back to haar ({exc})")

    if landmarker is None and face_mesh is None:
        cascade, cascade_name = load_face_cascade()
        detector_backend = "haar"

    per_camera: dict[str, dict[str, Any]] = {}
    sample_rows: list[dict[str, Any]] = []

    try:
        for idx, path in enumerate(selected, 1):
            rel_path = str(path.relative_to(source_root))
            camera_name = get_camera_name(rel_path)
            try:
                import cv2

                cap = cv2.VideoCapture(str(path))
                if not cap.isOpened():
                    raise RuntimeError(f"Unable to open video: {path}")

                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                frame_ids = sample_frame_indices(total_frames)
                frames: dict[int, Image.Image] = {}
                detections: list[dict[str, Any]] = []
                frame_idx = 0
                wanted = set(frame_ids)

                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    if frame_idx in wanted:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        image = frame_to_image(frame_rgb)
                        frames[frame_idx] = image

                        key_points: list[tuple[int, int]] = []
                        landmark_points: list[tuple[int, int]] = []
                        if landmarker is not None:
                            face_bbox, key_points, landmark_points = detect_face_landmarker_bbox(frame_rgb, landmarker)
                        elif face_mesh is not None:
                            face_bbox, key_points = detect_face_mesh_bbox(frame_rgb, face_mesh)
                            landmark_points = key_points
                        else:
                            face_bbox = detect_face_bbox(frame_rgb, cascade, max_dim=args.detect_max_dim)

                        if face_bbox is not None:
                            x1, y1, x2, y2 = face_bbox
                            width = image.width
                            height = image.height
                            face_center_x = ((x1 + x2) / 2.0) / width
                            face_center_y = ((y1 + y2) / 2.0) / height
                            face_width = (x2 - x1) / width
                            face_height = (y2 - y1) / height
                            crop_bbox_for_frame = crop_box(width, height, args.crop_size, face_center_x, face_center_y)
                            keypoints_inside = 0
                            if key_points:
                                cx1, cy1, cx2, cy2 = crop_bbox_for_frame
                                keypoints_inside = sum(1 for px, py in key_points if cx1 <= px <= cx2 and cy1 <= py <= cy2)
                            landmarks_inside = 0
                            if landmark_points:
                                cx1, cy1, cx2, cy2 = crop_bbox_for_frame
                                landmarks_inside = sum(1 for px, py in landmark_points if cx1 <= px <= cx2 and cy1 <= py <= cy2)
                            detections.append(
                                {
                                    "camera": camera_name,
                                    "source_path": str(path),
                                    "rel_path": rel_path,
                                    "frame_index": frame_idx,
                                    "frame_width": width,
                                    "frame_height": height,
                                    "detector_backend": detector_backend,
                                    "face_bbox": [x1, y1, x2, y2],
                                    "face_center_x": face_center_x,
                                    "face_center_y": face_center_y,
                                    "face_width_ratio": face_width,
                                    "face_height_ratio": face_height,
                                    "key_points": key_points,
                                    "key_points_count": len(key_points),
                                    "key_points_inside_crop": keypoints_inside,
                                    "key_points_inside_ratio": (keypoints_inside / len(key_points)) if key_points else None,
                                    "landmark_points_count": len(landmark_points),
                                    "landmarks_inside_crop": landmarks_inside,
                                    "landmarks_inside_ratio": (landmarks_inside / len(landmark_points)) if landmark_points else None,
                                }
                            )
                    frame_idx += 1

                cap.release()
                if total_frames == 0:
                    total_frames = frame_idx

                if not frames:
                    raise RuntimeError(f"No frames decoded from {path}")

                frame_height_values = [d["frame_height"] for d in detections] or [next(iter(frames.values())).height]
                frame_width_values = [d["frame_width"] for d in detections] or [next(iter(frames.values())).width]
                face_center_x_median = statistics.median([d["face_center_x"] for d in detections]) if detections else 0.5
                face_center_y_median = statistics.median([d["face_center_y"] for d in detections]) if detections else 0.5
                face_width_median = statistics.median([d["face_width_ratio"] for d in detections]) if detections else 0.25
                face_height_median = statistics.median([d["face_height_ratio"] for d in detections]) if detections else 0.25
                frame_height_median = statistics.median(frame_height_values)
                frame_width_median = statistics.median(frame_width_values)
                key_points_inside_ratio_median = (
                    statistics.median([d["key_points_inside_ratio"] for d in detections if d["key_points_inside_ratio"] is not None])
                    if any(d["key_points_inside_ratio"] is not None for d in detections)
                    else None
                )
                landmarks_inside_ratio_median = (
                    statistics.median([d["landmarks_inside_ratio"] for d in detections if d["landmarks_inside_ratio"] is not None])
                    if any(d["landmarks_inside_ratio"] is not None for d in detections)
                    else None
                )

                target_anchor_y = args.target_face_anchor_y
                y_bias = (target_anchor_y - 0.5) * (args.crop_size / frame_height_median)
                crop_center_x = min(max(face_center_x_median, 0.0), 1.0)
                crop_center_y = min(max(face_center_y_median - y_bias, 0.0), 1.0)

                per_camera[camera_name] = {
                    "crop_size": args.crop_size,
                    "crop_center_x": crop_center_x,
                    "crop_center_y": crop_center_y,
                    "target_face_anchor_x": args.target_face_anchor_x,
                    "target_face_anchor_y": target_anchor_y,
                    "samples": len(frame_ids),
                    "detections": len(detections),
                    "sample_videos": per_camera.get(camera_name, {}).get("sample_videos", []) + [rel_path],
                    "face_center_x_median": face_center_x_median,
                    "face_center_y_median": face_center_y_median,
                    "face_width_ratio_median": face_width_median,
                    "face_height_ratio_median": face_height_median,
                    "frame_width_median": frame_width_median,
                    "frame_height_median": frame_height_median,
                    "face_detect_max_dim": args.detect_max_dim,
                    "face_detector": detector_backend,
                    "face_landmarker_model": str(model_path) if landmarker is not None else "",
                    "face_mesh": face_mesh_name,
                    "face_cascade": cascade_name,
                    "key_points_inside_ratio_median": key_points_inside_ratio_median,
                    "landmarks_inside_ratio_median": landmarks_inside_ratio_median,
                }

                for frame_id in frame_ids:
                    image = frames.get(frame_id)
                    if image is None:
                        continue
                    detection = next((d for d in detections if d["frame_index"] == frame_id), None)
                    face_bbox = tuple(detection["face_bbox"]) if detection else None
                    key_points = detection["key_points"] if detection else []
                    crop_bbox = crop_box(image.width, image.height, args.crop_size, crop_center_x, crop_center_y)
                    source_view = image.copy()
                    source_view = draw_boxes(source_view, face_bbox, crop_bbox)
                    source_view = draw_points(source_view, key_points)
                    crop_view = crop_frame(image, args.crop_size, crop_center_x, crop_center_y)
                    detection_label = "face:ok" if detection else "face:miss"
                    if detection and detection.get("key_points_inside_ratio") is not None:
                        detection_label += f" kp:{detection['key_points_inside_ratio']:.2f}"
                    if detection and detection.get("landmarks_inside_ratio") is not None:
                        detection_label += f" lm:{detection['landmarks_inside_ratio']:.2f}"
                    sheet = make_contact_sheet(
                        [source_view, crop_view],
                        [f"source:{frame_id}:{detection_label}", f"crop:{frame_id}"],
                        cols=2,
                    )
                    sheet_path = profile_dir / f"{camera_name}__{path.stem}__frame-{frame_id}.jpg"
                    sheet.save(sheet_path, quality=95)
                    sample_rows.append(
                        {
                            "camera": camera_name,
                            "source_path": str(path),
                            "rel_path": rel_path,
                            "frame_index": frame_id,
                            "preview_path": str(sheet_path),
                            "face_detected": bool(detection),
                            "detector_backend": detector_backend,
                            "crop_center_x": crop_center_x,
                            "crop_center_y": crop_center_y,
                            "crop_size": args.crop_size,
                            "key_points_count": detection["key_points_count"] if detection else 0,
                            "key_points_inside_crop": detection["key_points_inside_crop"] if detection else 0,
                            "key_points_inside_ratio": detection["key_points_inside_ratio"] if detection else None,
                            "landmark_points_count": detection["landmark_points_count"] if detection else 0,
                            "landmarks_inside_crop": detection["landmarks_inside_crop"] if detection else 0,
                            "landmarks_inside_ratio": detection["landmarks_inside_ratio"] if detection else None,
                        }
                    )

                if idx % args.log_every == 0:
                    print(f"profile-crops: {idx}/{len(selected)} videos processed")
            except Exception as exc:
                per_camera.setdefault(camera_name, {})
                per_camera[camera_name]["error"] = str(exc)
                sample_rows.append(
                    {
                        "camera": camera_name,
                        "source_path": str(path),
                        "rel_path": rel_path,
                        "error": str(exc),
                    }
                )
    finally:
        if landmarker is not None:
            landmarker.close()
        if face_mesh is not None:
            face_mesh.close()

    profiles_out = Path(args.profiles_out).expanduser().resolve() if args.profiles_out else output_root / "manifests" / "crop_profiles.json"
    write_json(profiles_out, per_camera)
    write_jsonl(output_root / "manifests" / "crop_profile_samples.jsonl", sample_rows)
    write_json(
        output_root / "manifests" / "crop_profile_summary.json",
        {
            "source_root": str(source_root),
            "output_root": str(output_root),
            "selected_videos": len(selected),
            "profiles_out": str(profiles_out),
            "profile_dir": str(profile_dir),
            "crop_size": args.crop_size,
            "target_face_anchor_x": args.target_face_anchor_x,
            "target_face_anchor_y": args.target_face_anchor_y,
            "detect_max_dim": args.detect_max_dim,
            "face_detector": detector_backend,
            "face_landmarker_model": str(model_path) if landmarker is not None else "",
            "face_mesh": face_mesh_name,
            "face_cascade": cascade_name,
            "per_camera": per_camera,
        },
    )
    print(f"profile-crops complete: selected={len(selected)} profiles={profiles_out}")
    print(f"diagnostic images: {profile_dir}")


def preview(args: argparse.Namespace) -> None:
    require_tool("ffmpeg")
    source_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    selected = sample_videos_by_camera(source_root, args.videos_per_folder)
    if args.limit:
        selected = selected[: args.limit]
    preview_dir = output_root / "previews"
    mkdir(preview_dir)
    rows = []
    for idx, path in enumerate(selected, 1):
        rel_path = str(path.relative_to(source_root))
        camera_name = get_camera_name(rel_path)
        try:
            import cv2

            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open video: {path}")
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            target_mid = max(total_frames // 2, 0)
            frame_ids = [0, target_mid, max(total_frames - 1, 0)]
            frames_by_slot: dict[int, Image.Image] = {}
            last_frame = None
            frame_idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                img = frame_to_image(frame_rgb)
                if frame_idx == 0:
                    frames_by_slot[0] = img
                if frame_idx == target_mid:
                    frames_by_slot[1] = img
                last_frame = img
                frame_idx += 1
            cap.release()
            if last_frame is None:
                raise RuntimeError(f"No frames decoded from {path}")
            frames = [
                frames_by_slot.get(0, last_frame),
                frames_by_slot.get(1, last_frame),
                last_frame,
            ]
            crop_profile = {
                "crop_size": args.crop_size,
                "crop_center_x": args.crop_center_x,
                "crop_center_y": args.crop_center_y,
            }
            if args.crop_profiles:
                profiles = read_json(Path(args.crop_profiles).expanduser().resolve())
                if camera_name in profiles:
                    selected_profile = profiles[camera_name]
                    crop_profile["crop_size"] = int(selected_profile.get("crop_size", crop_profile["crop_size"]))
                    crop_profile["crop_center_x"] = float(selected_profile.get("crop_center_x", crop_profile["crop_center_x"]))
                    crop_profile["crop_center_y"] = float(selected_profile.get("crop_center_y", crop_profile["crop_center_y"]))
            cropped = [
                crop_frame(frame, crop_profile["crop_size"], crop_profile["crop_center_x"], crop_profile["crop_center_y"])
                for frame in frames
            ]
            sheet = make_contact_sheet(
                [*frames, *cropped],
                [
                    "source:first",
                    "source:mid",
                    "source:last",
                    "crop:first",
                    "crop:mid",
                    "crop:last",
                ],
                cols=3,
            )
            sheet_path = preview_dir / f"{camera_name}__{Path(path).stem}.jpg"
            sheet.save(sheet_path, quality=95)
            rows.append(
                {
                    "source_path": str(path),
                    "rel_path": rel_path,
                    "camera": camera_name,
                    "frame_ids": frame_ids,
                    "preview_path": str(sheet_path),
                    "crop_size": crop_profile["crop_size"],
                    "crop_center_x": crop_profile["crop_center_x"],
                    "crop_center_y": crop_profile["crop_center_y"],
                }
            )
            if idx % args.log_every == 0:
                print(f"preview: {idx}/{len(selected)} videos processed")
        except Exception as exc:
            rows.append({"source_path": str(path), "rel_path": rel_path, "camera": camera_name, "error": str(exc)})
    write_jsonl(output_root / "manifests" / "preview_manifest.jsonl", rows)
    write_json(
        output_root / "manifests" / "preview_summary.json",
        {
            "source_root": str(source_root),
            "selected_videos": len(selected),
            "preview_dir": str(preview_dir),
            "crop_size": args.crop_size,
            "crop_center_x": args.crop_center_x,
            "crop_center_y": args.crop_center_y,
            "crop_profiles": args.crop_profiles,
        },
    )
    print(f"preview complete: selected={len(selected)} dir={preview_dir}")


def all_steps(args: argparse.Namespace) -> None:
    scan(args)
    args.manifest = None
    normalize(args)
    args.manifest = None
    meta(args)
    args.manifest = None
    split(args)
    qa(args)


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-root", required=True, help="Output dataset root. Original source files are never modified.")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N items for quick validation. 0 means no limit.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare controlled speaking videos for MuseTalk training.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan", help="Exclude AppleDouble files and ffprobe-check source videos.")
    add_common(p)
    p.add_argument("--source-root", required=True)
    p.set_defaults(func=scan)

    p = sub.add_parser("normalize", help="Write 25fps mp4 and 16kHz mono wav files into output-root.")
    add_common(p)
    p.add_argument("--manifest")
    p.add_argument("--crf", type=int, default=15)
    p.add_argument("--max-height", type=int, default=0, help="0 keeps original resolution; e.g. 1920 or 1080 reduces processing cost.")
    p.add_argument("--crop-size", type=int, default=0, help="Output square crop size. Use 768 for the first rough-crop pass. 0 disables square crop.")
    p.add_argument("--crop-center-x", type=float, default=0.5, help="Horizontal crop center ratio in the source frame.")
    p.add_argument("--crop-center-y", type=float, default=0.45, help="Vertical crop center ratio in the source frame; 0.45 is slightly above center for portrait presenter shots.")
    p.add_argument("--crop-profiles", default=None, help="Optional JSON file with per-folder crop settings.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="Number of parallel worker processes for normalization.")
    p.set_defaults(func=normalize)

    p = sub.add_parser("meta", help="Generate MuseTalk-style bbox/landmark JSON metadata.")
    add_common(p)
    p.add_argument("--manifest")
    p.add_argument("--device", default=None, help="Default auto-selects cuda, then mps, then cpu.")
    p.add_argument("--dwpose-config", default="./musetalk/utils/dwpose/rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py")
    p.add_argument("--dwpose-checkpoint", default="./models/dwpose/dw-ll_ucoco_384.pth")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=meta)

    p = sub.add_parser("split", help="Create train.txt and val.txt from valid metadata.")
    add_common(p)
    p.add_argument("--manifest")
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--min-val", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-frames", type=int, default=160, help="160 frames is about 6.4s at 25fps for MuseTalk stage2 T=16.")
    p.set_defaults(func=split)

    p = sub.add_parser("qa", help="Export a few first-frame images and optional short clips for manual review.")
    add_common(p)
    p.add_argument("--manifest")
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--make-clips", action="store_true")
    p.add_argument("--clip-seconds", type=float, default=3.0)
    p.set_defaults(func=qa)

    p = sub.add_parser("profile-crops", help="Detect faces per camera and derive crop profile JSON plus diagnostic sheets.")
    add_common(p)
    p.add_argument("--source-root", required=True)
    p.add_argument("--videos-per-folder", type=int, default=2)
    p.add_argument("--crop-size", type=int, default=768)
    p.add_argument("--target-face-anchor-x", type=float, default=0.5)
    p.add_argument("--target-face-anchor-y", type=float, default=0.4)
    p.add_argument("--detect-max-dim", type=int, default=960)
    p.add_argument("--face-detector", choices=["auto", "mediapipe", "haar"], default="auto", help="Use mediapipe landmarks when available; fall back to Haar if needed.")
    p.add_argument("--face-landmarker-model", default="./models/mediapipe/face_landmarker.task", help="Path to the MediaPipe Face Landmarker task model.")
    p.add_argument("--profiles-out", default=None, help="Optional JSON path for the generated crop profiles. Defaults under output-root/manifests.")
    p.set_defaults(func=profile_crops)

    p = sub.add_parser("preview", help="Create visual review sheets for first/mid/last frames before normalization.")
    add_common(p)
    p.add_argument("--source-root", required=True)
    p.add_argument("--videos-per-folder", type=int, default=2)
    p.add_argument("--crop-size", type=int, default=768)
    p.add_argument("--crop-center-x", type=float, default=0.5)
    p.add_argument("--crop-center-y", type=float, default=0.45)
    p.add_argument("--crop-profiles", default=None)
    p.set_defaults(func=preview)

    p = sub.add_parser("all", help="Run scan, normalize, meta, split, and qa in order.")
    add_common(p)
    p.add_argument("--source-root", required=True)
    p.add_argument("--crf", type=int, default=15)
    p.add_argument("--max-height", type=int, default=0)
    p.add_argument("--crop-size", type=int, default=0)
    p.add_argument("--crop-center-x", type=float, default=0.5)
    p.add_argument("--crop-center-y", type=float, default=0.45)
    p.add_argument("--crop-profiles", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dwpose-config", default="./musetalk/utils/dwpose/rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py")
    p.add_argument("--dwpose-checkpoint", default="./models/dwpose/dw-ll_ucoco_384.pth")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--min-val", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-frames", type=int, default=160)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--make-clips", action="store_true")
    p.add_argument("--clip-seconds", type=float, default=3.0)
    p.set_defaults(func=all_steps)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
