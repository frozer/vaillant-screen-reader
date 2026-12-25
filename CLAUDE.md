# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Computer vision project to read Vaillant heater LCD displays. Processes camera snapshots to extract:
- **Temperature** (2 digits: tens and ones positions)
- **5 Status Icons**: Burn, Heating, Hotwater, Pump, Gasvalve

The production system uses deep learning (scikit-learn MLPs) in `lcd_reader/`. A legacy classical CV approach (7-segment pattern matching) also exists in root-level scripts but is not recommended.

## Environment Setup

```bash
# Activate the virtual environment
source venv/bin/activate        # Linux/macOS
.\venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

## Code Architecture

### Deep Learning Pipeline

**Location**: `lcd_reader/` directory

1. **LCD Segmentation** (`lcd_segmentation_full.py`)
   - `find_display_region()`: First checks `camera_positions.json` (calibrated LCD box per camera position, chosen by the snapshot date in the filename; undated files use the latest position, snapshots older than every position use detection — see `calibrated_lcd_box()`). Otherwise locates LCD using dual edge detection (standard Canny + CLAHE-enhanced Canny), multi-criteria scoring (size, aspect ratio, position, contrast), edge-touching rejection, IoU deduplication, and expected-position fallback
   - `extract_all_regions(image_path, visualize=False, display_roi=None)`: Extracts 7 regions from the detected LCD using percentage-based layout. Pass `display_roi` to reuse an already-detected LCD crop (skips a second detection)
   - Regions: digit1 (tens), digit2 (ones), burn, heating, hotwater, pump, gasvalve
   - Returns preprocessed images (60x100px for digits, 60x60px for icons)
   - `screen_state_input_from_roi()` / `extract_screen_state_input()`: build the gate input — the LCD crop resized to 64×64 grayscale (`SCREEN_STATE_SIZE`)

2. **Model Inference** (`lcd_reader_dl.py`)
   - Loads 7 trained MLP models from `models_sklearn/`
   - Each model: 3 hidden layers (512-256-128 neurons)
   - Flattens images to 1D feature vectors
   - Returns predictions with confidence scores
   - **Fault check** (`fault_detector.py`): `read_lcd` detects the LCD once, then matches `fault_f_template.png` (the `F.` of a fault code) left of the digits, before the gate and all models. On a match it returns `screen_state: 'fault'` with everything else `None`. Needs no trained model; a missing template raises an error
   - **Screen-state gate (8th model, optional but shipped since 2026-12)**: if `screen_state_mlp.pkl` exists it loads automatically and runs *before* the 7 task models. It uses the same LCD crop, predicts `ok`/`off`/`unreadable` from the 64×64 crop, and on `off`/`unreadable` short-circuits — returning `screen_state` + `temperature: None` (all digits/icons `None`) instead of fabricating a reading. When loaded, the gate is the single owner of "dark/blank": `read_lcd` calls `validate_image(..., enforce_dark_floor=False)` so the brightness/contrast floor is disabled. Without the file, the gate is skipped and the brightness/contrast floor applies.

3. **Training Pipeline** (`train_sklearn.py`)
   - Trains individual models per task (digit1, digit2, 5 icons)
   - `load_dataset()` supports string class folder names, so the gate trains with `ok`/`off`/`unreadable` labels. String labels are fitted as integer codes and mapped back with `relabel_classes()` (sklearn's early stopping can't score string labels), so the saved gate still predicts names
   - `train_all_tasks()` appends `screen_state` to the task list only if `train/screen_state/` exists in the dataset
   - Uses class weighting for imbalance
   - Augmentation: 10 single types + 10 combined multi-transforms for rare classes

### Key Files

- `lcd_reader/lcd_reader_dl.py` - Main inference pipeline
- `lcd_reader/lcd_segmentation_full.py` - LCD region extraction (7 regions)
- `lcd_reader/fault_detector.py` - Fault code (`F.xx`) check
- `lcd_reader/train_sklearn.py` - Training pipeline
- `lcd_reader/models_sklearn/*.pkl` - 7 task models + the screen-state gate
- `lcd_reader/camera_positions.json` - Calibrated LCD box per camera position
- `lcd_reader/models_sklearn/*_results.json` - Training metrics
- `motion_reader.py` - JSON output wrapper for bash/script integration
- `generate_training_csv.py` - Auto-label new images using current models
- `research/prepare_full_dataset.py` - Dataset generation with augmentation
- `research/test_on_original_images.py` - End-to-end evaluation

## Running the Code

### Inference

```bash
# Human-readable output
python lcd_reader/lcd_reader_dl.py --image path/to/image.jpg --model-dir lcd_reader/models_sklearn

# JSON output (for scripts)
python motion_reader.py --filename path/to/image.jpg

# Full test suite
python research/test_on_original_images.py

# Unit tests (camera positions, gate training, dataset build, markup helper)
python -m pytest lcd_reader/tests markup_helper/api/tests -q
```

### Retraining

**Step 1: Label new images**
```bash
python generate_training_csv.py --source-dir path/to/new/images --output new_labels.csv
```
The CSV is 9 columns ending in `SourceDir;ScreenState`. `ScreenState` is the screen-state
enum: empty/`ok` = normal reading, `off` = blank/standby, `unreadable` = too
dark/blur/glare/corrupt, `fault` = fault code shown (all but `ok` keep Temperature + icons blank).
`fault` is filled automatically and never trained on; the gate fills `off`/`unreadable`
(without `screen_state_mlp.pkl`, fill them by hand). Use
`--source-label` to set the `SourceDir` value for clean merges. Verify CSV output, then
merge into `source_data/training_set_v3.csv`.

**Step 1b: Review labels** (see `markup_helper/README.md`)
```bash
python -m markup_helper.api.main --source-dir path/to/new/images --labels new_labels.csv
```
Browser review tool (FastAPI + React, http://127.0.0.1:8000 after `npm run build` in
`markup_helper/webapp`). Writes `new_labels.reviewed.csv`: the input columns with final values,
followed by `too_dark;confirmed;retrainNeeded` (`retrainNeeded` = `Col:recognized>corrected|...`).
Rows where the generator failed are treated as recognized "too dark". Burn ↔ GasValve are coupled
in the form. Then merge the reviewed rows into the training set:
```bash
python -m markup_helper.merge_reviewed --reviewed new_labels.reviewed.csv --source-dir source_data/<folder> [--fix] [--dry-run]
```
It skips pending rows, drops the review columns, adds `ScreenState` to the training-set header,
checks that every image resolves, refuses conflicting duplicates, and keeps a `.bak-<timestamp>`.
`unreadable`/`off` rows turn on the gate dataset in Step 2.

**Step 2: Regenerate dataset**
```bash
python research/prepare_full_dataset.py
```
Builds the 7 task datasets **and** the `screen_state` gate dataset (the latter only if any
`off`/`unreadable` rows exist). The gate dataset splits real source images first and
augments only the train split, so no augmented variant leaks into val/test. Each run first
deletes the `{train,val,test}/<task>` folders it writes (only those), so crops from an earlier
build with a different split can't leak into val/test.

**Step 3: Train**
```bash
python lcd_reader/train_sklearn.py --task all --dataset research/dataset --output-dir lcd_reader/models_sklearn
```
Trains the 7 task models, plus the `screen_state` gate when `train/screen_state/` exists.

**Step 4: Validate**
```bash
python research/test_on_original_images.py
```

Training is slow on CPU: about 8.5 hours for the 2026-12 dataset (62,721 crops per task) with three
tasks training at a time (the gate takes about 1 minute). To parallelize, run `--task <name>` in
separate processes with `OPENBLAS_NUM_THREADS=2`; digit models need several GB of memory each, so
stagger their starts. Only `--task all` writes `training_summary.json`. To compare before replacing
the current models, train into another `--output-dir`.

The gate's own val/test splits hold at most one `unreadable` image each, so its reported accuracy is
not meaningful; check it on readable images it wasn't trained on and by cross-validation.

## Performance Expectations

Measured with the full pipeline on 888 snapshots kept out of training (2026-12 models).

| Metric | Expected Value |
|--------|----------------|
| Temperature accuracy | 95.9% (97.4% on `2026-12-22`, 91.7% on older snapshots) |
| Temperature and all icons correct | 94.8% |
| Inference time | ~40ms per image (desktop CPU, models loaded) |

Wrong readings often have close to 100% confidence, so a confidence cutoff catches few of them.
Held-out images share camera positions with the training images; expect less after a camera move.

## Troubleshooting

**Issue: Low accuracy on new images**
- **Cause**: Images outside training distribution
- **Solution**: Label new images, regenerate dataset, retrain (see Retraining section above)

**Issue: "Model not found" error**
- **Cause**: Missing model files in `lcd_reader/models_sklearn/`
- **Solution**:
  ```bash
  ls lcd_reader/models_sklearn/*.pkl  # Should show 8 .pkl files (7 tasks + screen_state)
  python lcd_reader/train_sklearn.py --task all  # Retrain if missing
  ```

**Issue: Display detection fails**
- **Cause**: LCD region not clearly visible (pitch-black image, or camera angle change)
- **Solution**:
  ```python
  from lcd_reader.lcd_segmentation_full import find_display_region, extract_all_regions
  display = find_display_region('image.jpg')  # Returns None if too dark
  regions = extract_all_regions('image.jpg', visualize=True)  # Saves debug images
  ```

## Known Limitations

1. **Temperature range**: Labels cover 30-81 C, but nearly all are 35-54 C; other values have only a few examples each
2. **Icon bias**: Heating and Pump are ON in about 98% of the training data, so their OFF state is less reliable
3. **Display detection**: Pitch-black images (LCD off / camera in dark) return None. Edge detection only works for the original framing; when the camera moves, add a new entry to `lcd_reader/camera_positions.json` (`since` date, optionally with ` HH:MM:SS` for a mid-day move, + `lcd_box` framing the LCD window), otherwise the detector silently crops something else (in 2026-10 it cropped the control knob)
4. **Rare digit classes**: Some digit values have very few training samples; model may confuse visually similar digits
5. **Screen-state gate data**: no `off` examples exist, so the gate can't report `off` yet. Only about 40 `unreadable` images have a detectable LCD to train on. It wrongly rejects about 1% of readable images, mostly dim ones
6. **Fault codes**: only `F.75` has been seen; reports that there is a fault, not which one, and may miss it on very dark or unlit displays

## Motion JSON contract (additive)

`motion_reader.py` success output includes a `screenState` field (`ok`/`off`/`unreadable`/`fault`).
For `fault` (always active) and the gate's `off`/`unreadable` it emits a success result with `temperature: null`
and all icon booleans `false` (instead of the previous "Invalid temperature" error).
Downstream consumers must tolerate `temperature: null`. With the gate
model, images too dark to read give `unreadable` and exit code 0; without it they give an error and exit code 1.
