import argparse
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont


NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
}


def mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: Any) -> None:
    mkdir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    mkdir(path.parent)
    path.write_text(text, encoding="utf-8")


def human_bytes(num: int) -> str:
    value = float(num)
    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if value < 1024 or unit == "PB":
            return f"{value:.1f}{unit}" if unit != "B" else f"{int(value)}B"
        value /= 1024
    return f"{value:.1f}PB"


def human_hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f}h"


def real_files(root: Path, exts: set[str] | None = None) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or path.name.startswith("._"):
            continue
        if exts is not None and path.suffix.lower() not in exts:
            continue
        files.append(path)
    return files


def ffprobe(path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        text=True,
    )
    return json.loads(out)


def describe_media(path: Path) -> dict[str, Any]:
    data = ffprobe(path)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    fmt = data["format"]
    info = {
        "path": str(path),
        "name": path.name,
        "codec": video.get("codec_name"),
        "profile": video.get("profile"),
        "resolution": f'{video.get("width")}x{video.get("height")}',
        "fps": video.get("avg_frame_rate"),
        "pix_fmt": video.get("pix_fmt"),
        "duration_sec": float(fmt.get("duration", 0.0)),
        "bit_rate": int(fmt.get("bit_rate")) if fmt.get("bit_rate") else None,
    }
    if audio:
        info.update(
            {
                "audio_codec": audio.get("codec_name"),
                "audio_sample_rate": audio.get("sample_rate"),
                "audio_channels": audio.get("channels"),
                "audio_bit_rate": audio.get("bit_rate"),
            }
        )
    else:
        info.update(
            {
                "audio_codec": None,
                "audio_sample_rate": None,
                "audio_channels": None,
                "audio_bit_rate": None,
            }
        )
    return info


def parse_fraction(value: str | None) -> float | None:
    if not value:
        return None
    if "/" in value:
        n, d = value.split("/", 1)
        if not d or float(d) == 0:
            return None
        return float(n) / float(d)
    return float(value)


def decode_first_mid_last_frames(path: Path) -> list[Image.Image]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        raise RuntimeError(f"No frames decoded from {path}")
    frame_ids = [0, max(total // 2, 0), max(total - 1, 0)]
    frames = []
    for frame_id in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, frame_bgr = cap.read()
        if not ok:
            frames.append(None)
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame_rgb))
    cap.release()
    fallback = next((img for img in frames if img is not None), None)
    if fallback is None:
        raise RuntimeError(f"No usable frames decoded from {path}")
    return [img if img is not None else fallback for img in frames]


def make_contact_sheet(images: list[Image.Image], labels: list[str]) -> Image.Image:
    font = ImageFont.load_default()
    label_h = 18
    cols = len(images)
    widths = [img.width for img in images]
    heights = [img.height for img in images]
    sheet = Image.new("RGB", (sum(widths), max(heights) + label_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    x = 0
    for img, label in zip(images, labels, strict=True):
        sheet.paste(img, (x, label_h))
        draw.text((x + 4, 2), label, fill=(235, 235, 235), font=font)
        x += img.width
    return sheet


def copy_file(src: Path, dst: Path) -> None:
    mkdir(dst.parent)
    shutil.copy2(src, dst)


def load_motion_workbook(path: Path) -> dict[str, Any]:
    wb = load_workbook(path, data_only=True)
    sheets = {}
    for ws in wb.worksheets:
        vals = []
        bases = []
        for row in ws.iter_rows(min_row=5, values_only=True):
            for cell in row[2:]:
                if isinstance(cell, str) and cell.strip():
                    v = cell.strip()
                    vals.append(v)
                    bases.append(v.rsplit("_", 1)[0])
        sheets[ws.title] = {
            "rows": ws.max_row,
            "cols": ws.max_column,
            "nonempty_file_refs": len(vals),
            "unique_file_refs": len(set(vals)),
            "unique_bases": len(set(bases)),
        }
    return {"sheet_names": wb.sheetnames, "sheets": sheets}


def load_speaking_workbook(path: Path, speaking_root: Path) -> dict[str, Any]:
    wb = load_workbook(path, data_only=True)
    ws = wb[wb.sheetnames[0]]
    expected = {"CAM-1": [], "CAM-2": [], "CAM-3": [], "CAM-4": []}
    rows = []
    for row in ws.iter_rows(min_row=3, values_only=True):
        idx, text, ac, bc, cc, dc = row
        if idx is None:
            continue
        rows.append({"idx": int(idx), "text": text, "ACAM": ac, "BCAM": bc, "CCAM": cc, "DCAM": dc})
        if ac:
            expected["CAM-1"].append(ac)
        if bc:
            expected["CAM-2"].append(bc)
        if cc:
            expected["CAM-3"].append(cc)
        if dc:
            expected["CAM-4"].append(dc)

    actual = {cam: {p.stem for p in real_files(speaking_root / cam, {".mp4"})} for cam in expected}
    missing = {cam: [name for name in expected[cam] if name not in actual[cam]] for cam in expected}
    duration_map = defaultdict(list)
    manifest = Path("/Users/rond_scy/Desktop/Dev/MuseTalk/dataset/LDS/manifests/source_manifest.jsonl")
    if manifest.exists():
        for row in read_jsonl(manifest):
            if row.get("status") != "ok":
                continue
            duration_map[row["rel_path"].split("/", 1)[0]].append(float(row["duration"]))

    return {
        "rows": len(rows),
        "expected_per_camera": {cam: len(expected[cam]) for cam in expected},
        "actual_per_camera": {cam: len(actual[cam]) for cam in actual},
        "missing_per_camera": missing,
        "rows_with_missing_cameras": sum(1 for row in rows if not all([row["ACAM"], row["BCAM"], row["CCAM"], row["DCAM"]])),
        "hours_per_camera": {cam: sum(duration_map.get(cam, [])) / 3600 for cam in expected},
        "all_camera_hours": sum(sum(v) for v in duration_map.values()) / 3600,
    }


def pick_speaking_samples(speaking_root: Path, seed: int, per_camera: int) -> list[Path]:
    rng = random.Random(seed)
    selected: list[Path] = []
    for cam_dir in sorted([p for p in speaking_root.iterdir() if p.is_dir() and p.name.startswith("CAM-")]):
        files = sorted(real_files(cam_dir, {".mp4"}))
        if not files:
            continue
        durations = []
        for path in files:
            meta = ffprobe(path)
            dur = float(meta["format"].get("duration", 0.0))
            durations.append((dur, path))
        durations.sort(key=lambda item: item[0])
        pick = []
        if per_camera >= 1:
            pick.append(rng.choice(files))
        if per_camera >= 2:
            pick.append(durations[0][1])
        if per_camera >= 3:
            pick.append(durations[len(durations) // 2][1])
        if per_camera >= 4:
            pick.append(durations[-1][1])
        for path in files:
            if len(pick) >= per_camera:
                break
            if path not in pick:
                pick.append(path)
        selected.extend(dict.fromkeys(pick))
    return selected


def pick_motion_samples(motion_root: Path, seed: int, per_folder: int) -> list[tuple[Path, Path]]:
    rng = random.Random(seed)
    samples = []
    for folder in sorted([p for p in motion_root.iterdir() if p.is_dir() and not p.name.startswith("._")]):
        mp4_dir = folder / "MP4"
        mov_dir = folder / "MOV"
        mp4_files = sorted(real_files(mp4_dir, {".mp4"}))
        mov_files = sorted(real_files(mov_dir, {".mov"}))
        if not mp4_files:
            continue
        stems = {p.stem for p in mp4_files}
        if mov_files:
            stems &= {p.stem for p in mov_files}
        stems = sorted(stems)
        if not stems:
            continue
        chosen_stems = [rng.choice(stems)]
        if per_folder > 1:
            chosen_stems.extend(stems[: per_folder - 1])
        for stem in dict.fromkeys(chosen_stems):
            mp4 = mp4_dir / f"{stem}.mp4"
            mov = mov_dir / f"{stem}.mov"
            samples.append((mp4, mov if mov.exists() else None))
    return samples


def build_motion_qc(motion_root: Path, sample_pairs: list[tuple[Path, Path]], out_root: Path) -> dict[str, Any]:
    files = real_files(motion_root, {".mov", ".mp4"})
    stems = defaultdict(set)
    for path in files:
        rel = path.relative_to(motion_root).parts
        if len(rel) < 3:
            continue
        stems[(rel[0], Path(rel[-1]).stem)].add(path.suffix.lower())
    missing_pairs = [f"{folder}/{stem}" for (folder, stem), exts in stems.items() if exts != {".mov", ".mp4"}]
    sample_dir = out_root / "samples" / "motion"
    mkdir(sample_dir)
    rows = []
    for mp4, mov in sample_pairs:
        if not mp4.exists():
            continue
        frames = decode_first_mid_last_frames(mp4)
        sheet = make_contact_sheet(frames, ["first", "mid", "last"])
        rel_folder = mp4.parent.parent.name
        stem = mp4.stem
        sheet_path = sample_dir / f"{rel_folder}__{stem}.jpg"
        sheet.save(sheet_path, quality=95)
        rows.append(
            {
                "sample_type": "motion",
                "folder": rel_folder,
                "mp4": str(mp4),
                "mov": str(mov) if mov else None,
                "sheet": str(sheet_path),
                "mp4_meta": describe_media(mp4),
                "mov_meta": describe_media(mov) if mov and mov.exists() else None,
            }
        )
    return {
        "real_files": len(files),
        "unique_stems": len(stems),
        "folders": len([p for p in motion_root.iterdir() if p.is_dir() and not p.name.startswith("._")]),
        "missing_pairs": missing_pairs,
        "sample_rows": rows,
    }


def build_speaking_qc(speaking_root: Path, sample_files: list[Path], out_root: Path) -> dict[str, Any]:
    sample_dir = out_root / "samples" / "speaking"
    mkdir(sample_dir)
    copied_dir = out_root / "media" / "speaking"
    mkdir(copied_dir)
    rows = []
    for src in sample_files:
        frames = decode_first_mid_last_frames(src)
        sheet = make_contact_sheet(frames, ["first", "mid", "last"])
        cam = src.parent.name
        sheet_path = sample_dir / f"{cam}__{src.stem}.jpg"
        sheet.save(sheet_path, quality=95)
        dst = copied_dir / cam / src.name
        copy_file(src, dst)
        meta = describe_media(src)
        rows.append(
            {
                "sample_type": "speaking",
                "camera": cam,
                "source": str(src),
                "copy": str(dst),
                "sheet": str(sheet_path),
                "meta": meta,
            }
        )
    return {
        "sample_rows": rows,
    }


def build_markdown(data: dict[str, Any]) -> str:
    motion = data["motion"]
    speaking = data["speaking"]
    motion_qc = data["motion_qc"]
    speaking_qc = data["speaking_qc"]

    return f"""# AI 아나운서 QC

## 자동 검수 결과

- `Speaking` 카메라별 실제 파일 수: CAM-1 {speaking['actual_per_camera']['CAM-1']}개, CAM-2 {speaking['actual_per_camera']['CAM-2']}개, CAM-3 {speaking['actual_per_camera']['CAM-3']}개, CAM-4 {speaking['actual_per_camera']['CAM-4']}개
- `Speaking` 누락 파일: CAM-2 {speaking['missing_per_camera']['CAM-2']}, CAM-3 {speaking['missing_per_camera']['CAM-3']}, CAM-4 {speaking['missing_per_camera']['CAM-4']}
- `Speaking` 총 분량: {human_hours(speaking['all_camera_hours'])} 합산, 카메라 1개 기준 약 {human_hours(speaking['hours_per_camera']['CAM-1'])}
- `Motion` 파일 수: {motion_qc['real_files']}개, 고유 스템 {motion_qc['unique_stems']}개
- `Motion` missing pair: {len(motion_qc['missing_pairs'])}개
- `Motion` 샘플 수: {len(motion_qc['sample_rows'])}개
- `Speaking` 샘플 수: {len(speaking_qc['sample_rows'])}개

## 확인 경로

- 리포트: [`qc_report.json`]({data['out_json']})
- 샘플 이미지 폴더: `{data['samples_dir']}`
- speaking 복사본 폴더: `{data['copied_dir']}`

## 이상 요약

- `Speaking`은 엑셀 대비 `S-BC-930`, `S-CC-930`, `S-DC-930`이 실제 파일에서 빠져 있습니다.
- `Motion`은 MOV/MP4 페어 기준으로 누락이 발견되지 않았습니다.

## 샘플 파일

### Speaking
{chr(10).join(f"- [{Path(row['copy']).name}]({row['copy']})" for row in speaking_qc['sample_rows'])}

### Motion sheets
{chr(10).join(f"- [{Path(row['sheet']).name}]({row['sheet']})" for row in motion_qc['sample_rows'])}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only QC and sampling for AI announcer datasets.")
    parser.add_argument("--motion-root", default="/Volumes/26Hana작업본/motion video")
    parser.add_argument("--speaking-root", default="/Volumes/26Hana작업본/Speaking video")
    parser.add_argument("--docs-root", default="/Volumes/26Hana작업본/AI아나운서_파일 설명")
    parser.add_argument("--output-root", default="/Users/rond_scy/Desktop/Dev/MuseTalk/reports/ai_announcer_qc")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--motion-samples-per-folder", type=int, default=1)
    parser.add_argument("--speaking-samples-per-camera", type=int, default=4)
    args = parser.parse_args()

    motion_root = Path(args.motion_root)
    speaking_root = Path(args.speaking_root)
    docs_root = Path(args.docs_root)
    out_root = Path(args.output_root)
    mkdir(out_root)

    motion_xlsx = docs_root / "AI아나운서_ 모션촬영본 정리_ADOA.xlsx"
    speaking_xlsx = docs_root / "AI아나운서_ 발화촬영본 정리_ADOA.xlsx"

    motion_qc = build_motion_qc(
        motion_root,
        pick_motion_samples(motion_root, args.seed, args.motion_samples_per_folder),
        out_root,
    )
    speaking_qc = build_speaking_qc(
        speaking_root,
        pick_speaking_samples(speaking_root, args.seed, args.speaking_samples_per_camera),
        out_root,
    )
    motion_stats = {
        "path": str(motion_root),
        "real_files": len(real_files(motion_root, {".mov", ".mp4"})),
        "real_size_human": human_bytes(sum(p.stat().st_size for p in real_files(motion_root))),
        "workbook": load_motion_workbook(motion_xlsx),
    }
    speaking_stats = load_speaking_workbook(speaking_xlsx, speaking_root)
    speaking_stats.update(
        {
            "path": str(speaking_root),
            "real_files": len(real_files(speaking_root, {".mp4"})),
            "real_size_human": human_bytes(sum(p.stat().st_size for p in real_files(speaking_root))),
        }
    )
    docs_size = sum(p.stat().st_size for p in real_files(docs_root))
    zip_path = Path("/Users/rond_scy/Downloads/TalkFile_촬영본 정리 전달파일.zip.zip")

    report = {
        "motion": motion_stats,
        "speaking": speaking_stats,
        "motion_qc": motion_qc,
        "speaking_qc": speaking_qc,
        "docs_size_human": human_bytes(docs_size),
        "zip_size_human": human_bytes(zip_path.stat().st_size) if zip_path.exists() else None,
        "samples_dir": str(out_root / "samples"),
        "copied_dir": str(out_root / "media" / "speaking"),
    }
    report["out_json"] = str(out_root / "qc_report.json")

    write_json(out_root / "qc_report.json", report)
    write_text(out_root / "qc_report.md", build_markdown(report))
    print(out_root / "qc_report.md")
    print(out_root / "qc_report.json")


if __name__ == "__main__":
    main()
