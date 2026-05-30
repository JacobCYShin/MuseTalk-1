# Speaking Video Dataset Pipeline

This pipeline prepares controlled announcer videos for MuseTalk training without modifying source files.

All generated files go under `--output-root`. The source directory is only read.

## Recommended Output Root

Use MuseTalk's default hard-coded dataset path if you want to train without editing `musetalk/data/dataset.py`:

```bash
export SRC="/Volumes/26Hana작업본/Speaking video"
export OUT="./dataset/LDS"
```

Optional per-folder crop settings live in [`configs/training/speaking_crop_profiles.json`](/Users/rond_scy/Desktop/Dev/MuseTalk/configs/training/speaking_crop_profiles.json).

## 1. Scan Source Videos

Skips `._*.mp4` AppleDouble files and checks real videos with `ffprobe`.

```bash
python scripts/prepare_speaking_dataset.py scan \
  --source-root "$SRC" \
  --output-root "$OUT"
```

Check:

```bash
cat "$OUT/manifests/scan_summary.json"
open "$OUT/manifests/broken_videos.csv"
```

## 2. Derive Crop Profiles

Detects faces on a few sampled frames from each CAM folder and writes per-camera crop profiles plus diagnostic sheets.

```bash
python scripts/prepare_speaking_dataset.py profile-crops \
  --source-root "$SRC" \
  --output-root "$OUT" \
  --videos-per-folder 1 \
  --crop-size 1024
```

Check:

```bash
cat "$OUT/manifests/crop_profile_summary.json"
cat "$OUT/manifests/crop_profiles.json"
open "$OUT/crop_profiles"
open "$OUT/manifests/crop_profile_samples.jsonl"
```

The crop profile JSON can be used directly by later steps. Start with `--crop-size 1024`; if any CAM is still too tight, rerun this step with `--crop-size 1536` and re-check the diagnostics.

## 3. Preview Crop Quality

Use the generated crop profiles to confirm that the crop still keeps the face and speaking region safely inside the frame.

```bash
python scripts/prepare_speaking_dataset.py preview \
  --source-root "$SRC" \
  --output-root "$OUT" \
  --videos-per-folder 1 \
  --crop-profiles "$OUT/manifests/crop_profiles.json"
```

Check:

```bash
cat "$OUT/manifests/preview_summary.json"
open "$OUT/previews"
open "$OUT/manifests/preview_manifest.jsonl"
```

## 4. Normalize Video And Audio

Writes 25fps mp4 files and 16kHz mono wav files. It does not segment clips.

```bash
python scripts/prepare_speaking_dataset.py normalize \
  --output-root "$OUT" \
  --crf 15 \
  --crop-profiles "$OUT/manifests/crop_profiles.json"
```

Check:

```bash
cat "$OUT/manifests/normalize_summary.json"
open "$OUT/manifests/normalize_failed.csv"
```

Outputs:

```text
$OUT/video_root_25fps/
$OUT/video_audio_root/
```

## 5. Generate MuseTalk Metadata

Generates bbox and landmark JSON files in MuseTalk's training format.

```bash
python scripts/prepare_speaking_dataset.py meta \
  --output-root "$OUT" \
  --device cpu
```

Use `--device mps` only if the local MMPose and face detection stack works reliably with MPS.

Check:

```bash
cat "$OUT/manifests/meta_summary.json"
open "$OUT/manifests/meta_invalid.csv"
```

Output:

```text
$OUT/meta/
```

## 6. Create Train/Val Lists

For MuseTalk stage2, keep the default `--min-frames 160`, which is about 6.4 seconds at 25fps.

```bash
python scripts/prepare_speaking_dataset.py split \
  --output-root "$OUT" \
  --val-ratio 0.05 \
  --seed 42 \
  --min-frames 160
```

Check:

```bash
cat "$OUT/manifests/split_summary.json"
head "$OUT/train.txt"
head "$OUT/val.txt"
```

The list files include a header because `musetalk/data/dataset.py` skips the first line.

## 7. Manual QA Samples

Exports a small set of first frames and optional short clips for sync and crop review.

```bash
python scripts/prepare_speaking_dataset.py qa \
  --output-root "$OUT" \
  --count 30 \
  --make-clips
```

Check:

```bash
open "$OUT/qa_samples"
cat "$OUT/manifests/qa_summary.json"
```

## Run All Steps

Use this only after you are comfortable with the output root and options.

```bash
python scripts/prepare_speaking_dataset.py all \
  --source-root "$SRC" \
  --output-root "$OUT" \
  --crf 15 \
  --crop-profiles ./configs/training/speaking_crop_profiles.json \
  --device cpu \
  --val-ratio 0.05 \
  --min-frames 160 \
  --count 30 \
  --make-clips
```

## Safety Notes

- The script never deletes or edits files under `--source-root`.
- Existing output files are skipped unless `--overwrite` is passed.
- `._*.mp4` files are excluded during scan and never enter the manifest.
- Broken, failed, or invalid items remain visible in CSV reports instead of being silently removed.
