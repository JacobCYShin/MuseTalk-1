import argparse
import json
import os
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def human_bytes(num: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if num < 1024 or unit == "PB":
            return f"{num:.1f}{unit}" if unit != "B" else f"{num}B"
        num /= 1024
    return f"{num:.1f}PB"


def format_hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f}h"


def walk_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()]


def real_media_files(root: Path, exts: set[str]) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and not p.name.startswith("._") and p.suffix.lower() in exts]


def first_real_file(root: Path, exts: set[str]) -> Path:
    files = sorted(real_media_files(root, exts))
    if not files:
        raise RuntimeError(f"No media files found under {root}")
    return files[0]


def dir_stats(root: Path, exts: set[str] | None = None) -> dict[str, Any]:
    files = walk_files(root)
    real = [
        p for p in files
        if not p.name.startswith("._") and (exts is None or p.suffix.lower() in exts)
    ]
    total_size = sum(p.stat().st_size for p in files)
    real_size = sum(p.stat().st_size for p in real)
    return {
        "path": str(root),
        "total_files": len(files),
        "real_files": len(real),
        "appledouble_files": sum(1 for p in files if p.name.startswith("._")),
        "total_size_bytes": total_size,
        "real_size_bytes": real_size,
        "total_size_human": human_bytes(total_size),
        "real_size_human": human_bytes(real_size),
    }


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
        "video_codec": video.get("codec_name"),
        "video_profile": video.get("profile"),
        "resolution": f'{video.get("width")}x{video.get("height")}',
        "fps": video.get("avg_frame_rate"),
        "pixel_format": video.get("pix_fmt"),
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
            "sample_refs": sorted(set(vals))[:10],
        }
    return {
        "path": str(path),
        "sheet_names": wb.sheetnames,
        "sheets": sheets,
    }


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

    actual = {cam: {p.stem for p in (speaking_root / cam).rglob("*.mp4") if not p.name.startswith("._")} for cam in expected}
    missing = {cam: [name for name in expected[cam] if name not in actual[cam]] for cam in expected}
    actual_counts = {cam: len(actual[cam]) for cam in actual}

    return {
        "path": str(path),
        "rows": len(rows),
        "expected_per_camera": {cam: len(expected[cam]) for cam in expected},
        "actual_per_camera": actual_counts,
        "missing_per_camera": missing,
        "sample_missing": {cam: miss[:5] for cam, miss in missing.items() if miss},
        "rows_with_missing_cameras": sum(1 for row in rows if not all([row["ACAM"], row["BCAM"], row["CCAM"], row["DCAM"]])),
    }


def extract_ppt_text(path: Path) -> list[str]:
    lines = []
    with zipfile.ZipFile(path) as z:
        slide_names = sorted([n for n in z.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")])
        for slide_name in slide_names:
            root = ET.fromstring(z.read(slide_name))
            texts = [t.text for t in root.findall(".//a:t", NS) if t.text]
            if texts:
                lines.append(" | ".join(texts))
    return lines


def build_report(data: dict[str, Any]) -> str:
    motion = data["motion"]
    speaking = data["speaking"]
    zip_info = data["zip"]
    motion_spec = data["motion_spec"]
    motion_mov_spec = data["motion_mov_spec"]
    speaking_spec = data["speaking_spec"]

    return f"""# 비디오 데이터 확보 현황

## 1. 모션 비디오

총 {motion["real_files"]}개 파일, {motion["unique_stems"]}종의 원본 클립입니다. 각 클립은 `MOV`와 `MP4` 두 포맷으로 저장되어 있어 전체 파일 수는 {motion["real_files"]}개입니다.

- 폴더 구조: {motion["top_level_concepts"]}개 상위 조합 폴더
- 파일 포맷: `MOV` {motion["ext_counts"].get(".mov", 0)}개, `MP4` {motion["ext_counts"].get(".mp4", 0)}개
- 대표 파일 스펙(MOV): {motion_mov_spec["video_codec"].upper()} {motion_mov_spec["video_profile"]}, {motion_mov_spec["resolution"]}, {motion_mov_spec["fps"]}, {motion_mov_spec["pixel_format"]}, 약 {motion_mov_spec["duration_sec"]:.2f}초
- 대표 파일 스펙(MP4): {motion_spec["video_codec"].upper()} {motion_spec["video_profile"]}, {motion_spec["resolution"]}, {motion_spec["fps"]}, {motion_spec["pixel_format"]}, 약 {motion_spec["duration_sec"]:.2f}초
- 오디오: motion 원본은 샘플 기준 오디오 트랙이 없습니다

엑셀 기준으로는 {motion["workbook"]["sheet_names"]} 4개 시트로 정리되어 있고, 시트당 {motion["workbook"]["sheets"]["모션CAM1"]["unique_bases"]}개의 기본 클립 그룹이 보입니다.

## 2. 발화 비디오

엑셀 기준 스크립트는 {speaking["workbook"]["rows"]}행이고, 실제 파일은 카메라별 각 {speaking["actual_per_camera"]["CAM-1"]}개씩, 총 {speaking["real_files"]}개입니다.

- 스크립트 수: {speaking["workbook"]["rows"]}개
- 실제 파일 수: {speaking["real_files"]}개
- 카메라별 파일 수: CAM-1 {speaking["actual_per_camera"]["CAM-1"]}개, CAM-2 {speaking["actual_per_camera"]["CAM-2"]}개, CAM-3 {speaking["actual_per_camera"]["CAM-3"]}개, CAM-4 {speaking["actual_per_camera"]["CAM-4"]}개
- 누락 파일: CAM-2 {speaking["missing_per_camera"]["CAM-2"]}, CAM-3 {speaking["missing_per_camera"]["CAM-3"]}, CAM-4 {speaking["missing_per_camera"]["CAM-4"]}
- 누락 행 예시: 930행의 `S-BC-930`, `S-CC-930`, `S-DC-930`
- 실촬영 발화 분량(카메라 1개 기준): 약 {speaking["unique_hours"]:.2f}시간
- 4카메라 합산 발화 분량: 약 {speaking["all_camera_hours"]:.2f}시간
- 대표 파일 스펙: {speaking_spec["video_codec"].upper()} {speaking_spec["video_profile"]}, {speaking_spec["resolution"]}, {speaking_spec["fps"]}, {speaking_spec["audio_codec"].upper()} {speaking_spec["audio_sample_rate"]}Hz {speaking_spec["audio_channels"]}ch, 약 {speaking_spec["duration_sec"]:.2f}초

## 3. 문서 파일

ZIP 안에는 실제로 문서 3개만 들어 있습니다.

- `AI아나운서_ 모션촬영본 정리_ADOA.xlsx`
- `AI아나운서_ 발화촬영본 정리_ADOA.xlsx`
- `AI아나운서_파일 설명_ADOA0511.pptx`

## 4. 데이터 용량

- motion video: {motion["real_size_human"]}
- Speaking video: {speaking["real_size_human"]}
- 설명 자료: {data["docs"]["real_size_human"]}
- ZIP 전달파일: {zip_info["size_human"]}
- 원본 합계: {data["total"]["size_human"]}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate read-only dataset statistics for AI announcer media.")
    parser.add_argument("--motion-root", default="/Volumes/26Hana작업본/motion video")
    parser.add_argument("--speaking-root", default="/Volumes/26Hana작업본/Speaking video")
    parser.add_argument("--docs-root", default="/Volumes/26Hana작업본/AI아나운서_파일 설명")
    parser.add_argument("--zip-path", default="/Users/rond_scy/Downloads/TalkFile_촬영본 정리 전달파일.zip.zip")
    parser.add_argument("--output-md", default="/Users/rond_scy/Desktop/Dev/MuseTalk/reports/ai_announcer_dataset_stats.md")
    parser.add_argument("--output-json", default="/Users/rond_scy/Desktop/Dev/MuseTalk/reports/ai_announcer_dataset_stats.json")
    args = parser.parse_args()

    motion_root = Path(args.motion_root)
    speaking_root = Path(args.speaking_root)
    docs_root = Path(args.docs_root)
    zip_path = Path(args.zip_path)
    motion_xlsx = docs_root / "AI아나운서_ 모션촬영본 정리_ADOA.xlsx"
    speaking_xlsx = docs_root / "AI아나운서_ 발화촬영본 정리_ADOA.xlsx"
    pptx_path = docs_root / "AI아나운서_파일 설명_ADOA0511.pptx"

    motion = dir_stats(motion_root, {".mov", ".mp4"})
    speaking = dir_stats(speaking_root, {".mp4"})
    docs = dir_stats(docs_root)
    zip_info = {
        "path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "size_human": human_bytes(zip_path.stat().st_size),
    }
    total_size = motion["real_size_bytes"] + speaking["real_size_bytes"] + docs["real_size_bytes"]

    motion_files = real_media_files(motion_root, {".mov", ".mp4"})
    motion_ext_counts = Counter(p.suffix.lower() for p in motion_files)
    motion["ext_counts"] = dict(motion_ext_counts)
    motion["unique_stems"] = len({p.stem for p in motion_files})
    motion["top_level_concepts"] = len([p for p in motion_root.iterdir() if p.is_dir() and not p.name.startswith("._")])
    motion["workbook"] = load_motion_workbook(motion_xlsx)

    speaking["workbook"] = load_speaking_workbook(speaking_xlsx, speaking_root)
    speaking["actual_per_camera"] = speaking["workbook"]["actual_per_camera"]
    speaking["missing_per_camera"] = speaking["workbook"]["missing_per_camera"]
    speaking["unique_hours"] = sum(float(row["duration"]) for row in read_jsonl(Path("/Users/rond_scy/Desktop/Dev/MuseTalk/dataset/LDS/manifests/source_manifest.jsonl")) if row.get("status") == "ok" and row.get("rel_path", "").startswith("CAM-1/")) / 3600
    speaking["all_camera_hours"] = sum(float(row["duration"]) for row in read_jsonl(Path("/Users/rond_scy/Desktop/Dev/MuseTalk/dataset/LDS/manifests/source_manifest.jsonl")) if row.get("status") == "ok") / 3600
    speaking_spec = describe_media(first_real_file(speaking_root / "CAM-1", {".mp4"}))
    motion_spec = describe_media(first_real_file(motion_root / "M-C1-D-1C" / "MP4", {".mp4"}))
    motion_mov_spec = describe_media(first_real_file(motion_root / "M-C1-D-1C" / "MOV", {".mov"}))

    pptx_lines = extract_ppt_text(pptx_path)

    data = {
        "motion": motion,
        "speaking": speaking,
        "docs": docs,
        "zip": zip_info,
        "motion_spec": motion_spec,
        "motion_mov_spec": motion_mov_spec,
        "speaking_spec": speaking_spec,
        "pptx_lines": pptx_lines,
        "total": {
            "size_bytes": total_size,
            "size_human": human_bytes(total_size),
        },
    }

    report = build_report(data)
    out_md = Path(args.output_md)
    out_json = Path(args.output_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report, encoding="utf-8")
    out_json.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out_md)
    print(out_json)


if __name__ == "__main__":
    main()
