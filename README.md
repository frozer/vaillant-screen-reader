# Vaillant Screen Reader

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Computer vision system that reads Vaillant heater LCD displays from camera snapshots, extracting temperature and status icon states.

## Features

- **Temperature recognition** - reads 2-digit temperature (tens + ones) from the LCD
- **5 status icons** - detects Burn, Heating, Hot Water, Pump, and Gas Valve states
- **95% accuracy** overall, 98.6% per-task accuracy
- **Fast inference** - under 10ms per image (~1000 images/sec)
- **JSON output mode** - single-line JSON for easy bash/script integration
- **Automatic image validation** - rejects black, overexposed, or corrupted images
- **Fault detection** - reports `fault` instead of a made-up temperature when the display shows a
  fault code (`F.xx`); tested on `F.75`
- **Screen-state gate** *(optional)* - a learned model that, when present, classifies each
  image as `ok`, `off` (screen blank/standby), or `unreadable` (dark/blur/glare/corrupt)
  before reading, so the digit models never fabricate a temperature for a blank or
  unreadable display

## Quick Start

```bash
# Clone the repository
git clone https://github.com/frozer/vaillant-screen-reader.git
cd vaillant-screen-reader

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate   # Linux/macOS
# or
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt

# Run inference on an image
python lcd_reader/lcd_reader_dl.py --image path/to/image.jpg
```

## Usage

### Human-Readable Output

```bash
python lcd_reader/lcd_reader_dl.py --image path/to/image.jpg
```

```
============================================================
LCD READING RESULT (Deep Learning)
============================================================

Temperature: 47 degrees
  Digit 1: 4 (confidence: 98.54%)
  Digit 2: 7 (confidence: 99.94%)

Status Icons:
  Burn        : ON  (confidence: 100.00%)
  Heating     : ON  (confidence: 100.00%)
  Hotwater    : ON  (confidence: 100.00%)
  Pump        : ON  (confidence: 100.00%)
  Gasvalve    : ON  (confidence: 100.00%)
============================================================
```

### JSON Output (for Scripts)

```bash
python motion_reader.py --filename path/to/image.jpg
```

```json
{"screenState":"ok","temperature":47,"isGasBurning":true,"isHeating":true,"isHotWater":true,"isInternalPumpRunning":true,"isGasValveOpened":true}
```

When the screen-state gate is active and detects a blank or unreadable screen, the wrapper
emits a success result with `screenState` set and `temperature: null`:

```json
{"screenState":"off","temperature":null,"isGasBurning":false,"isHeating":false,"isHotWater":false,"isInternalPumpRunning":false,"isGasValveOpened":false}
```

A heater fault code (`F.xx`) gives the same shape with `"screenState":"fault"`. This check needs
no gate model, so it is always active.

The `screenState` field is additive: downstream consumers gain a `screenState` value
(`ok`/`off`/`unreadable`/`fault`) and must tolerate `temperature: null` for every state
except `ok`.

Exit codes: `0` = success, `1` = error. See [MOTION_INTEGRATION.md](MOTION_INTEGRATION.md) for full documentation.

## Python API

```python
from lcd_reader.lcd_reader_dl import LCDReaderDL

reader = LCDReaderDL(model_dir='lcd_reader/models_sklearn')
result = reader.read_lcd('path/to/image.jpg')

print(f"Temperature: {result['temperature']}°")
print(f"Digit 1: {result['digit1']['value']} ({result['digit1']['confidence']:.1%})")
print(f"Burn: {result['burn']['state']} ({result['burn']['confidence']:.1%})")
```

Result format:

```python
{
    'temperature': '47',
    'digit1': {'value': 4, 'confidence': 0.99},
    'digit2': {'value': 7, 'confidence': 0.99},
    'burn':     {'state': True, 'confidence': 1.0},
    'heating':  {'state': True, 'confidence': 1.0},
    'hotwater': {'state': True, 'confidence': 1.0},
    'pump':     {'state': True, 'confidence': 1.0},
    'gasvalve': {'state': True, 'confidence': 1.0},
    'success': True,
    'screen_state': 'ok'        # for normal readings, only when the gate model is loaded
}
```

When the display shows a fault code, or the gate is loaded and detects a non-readable screen, `read_lcd()` short-circuits
and returns `temperature`, the digits, and all icons as `None`:

```python
{
    'success': True,
    'screen_state': 'off',      # or 'unreadable' / 'fault'
    'confidence': 0.98,
    'temperature': None,
    'digit1': None, 'digit2': None,
    'burn': None, 'heating': None, 'hotwater': None, 'pump': None, 'gasvalve': None
}
```

### JSON Wrapper (`motion_reader.py`)

Designed for bash scripts, cron jobs, and Motion event handlers:

```bash
# Basic usage
python motion_reader.py --filename /path/to/image.jpg

# With confidence threshold
python motion_reader.py --filename /path/to/image.jpg --min-confidence 0.95

# Bash integration
METADATA=$(python motion_reader.py --filename "${IMAGE_PATH}" 2>/dev/null)
if [ $? -eq 0 ]; then
    TEMP=$(echo "${METADATA}" | jq -r '.temperature')
    echo "Temperature: ${TEMP}°C"
fi
```

See [MOTION_INTEGRATION.md](MOTION_INTEGRATION.md) for error handling, integration examples, and deployment guidance.

## How It Works

The system uses a 3-stage pipeline:

1. **LCD Detection** - Locates the LCD region using dual Canny edge detection with multi-criteria scoring and expected-position fallback
2. **Region Extraction** - Extracts 7 regions from the detected LCD using percentage-based layout: digit1 (tens), digit2 (ones), burn, heating, hotwater, pump, gasvalve
3. **Classification** - 7 independent scikit-learn MLP models (512-256-128 neurons each) classify each extracted region

Before any model runs, `fault_detector.py` compares the area left of the digits with a template
of the `F.` in a fault code. On a match the pipeline returns `screen_state: 'fault'`.

When the optional **screen-state gate** model (`screen_state_mlp.pkl`) is present, an 8th
model runs *before* the 7 task models: it resizes the detected LCD crop to 64×64 grayscale
and classifies the screen as `ok`, `off`, or `unreadable`. On `off`/`unreadable` the
pipeline short-circuits and reports the state instead of reading digits. With the gate
loaded it also becomes the single owner of "dark/blank" detection (the brightness/contrast
floor in `validate_image` is disabled). Until the model file exists, behavior is unchanged.

Models are stored as `.pkl` files in `lcd_reader/models_sklearn/` (~350 MB total).

## Project Structure

```
vaillant-screen-reader/
├── lcd_reader/
│   ├── lcd_reader_dl.py            # Main inference pipeline
│   ├── lcd_segmentation_full.py    # LCD detection and region extraction
│   ├── fault_detector.py           # Fault code (F.xx) check, with fault_f_template.png
│   ├── train_sklearn.py            # Model training pipeline
│   ├── README.md                   # Detailed LCD reader documentation
│   └── models_sklearn/             # 7 trained MLP models (.pkl)
├── motion_reader.py                # JSON output wrapper for scripts
├── generate_training_csv.py        # Auto-label new images using current models
├── research/
│   ├── prepare_full_dataset.py     # Dataset generation with augmentation
│   ├── test_on_original_images.py  # End-to-end evaluation
│   └── *.md                        # Research notes and reports
├── requirements.txt
├── MOTION_INTEGRATION.md           # Motion/bash integration guide
├── CLAUDE.md                       # AI assistant context
└── LICENSE
```

## Retraining

To improve accuracy or add support for new temperature ranges:

**1. Label new images**
```bash
python generate_training_csv.py --source-dir path/to/new/images --output new_labels.csv
```
The CSV uses 9 columns ending in `SourceDir;ScreenState`. The `ScreenState` column encodes
the screen state: empty or `ok` = a normal reading, `off` = screen blank/standby,
`unreadable` = too dark/blur/glare/corrupt, `fault` = fault code shown. Rows other than `ok` keep
Temperature and icon columns blank. `fault` is filled automatically, `off`/`unreadable` only if the
gate model exists; otherwise fill them by hand. Manually verify the CSV, then merge into `source_data/training_set_v3.csv`.

**1b. Review labels in the browser** *(optional, faster)*
```bash
python -m markup_helper.api.main --source-dir path/to/new/images --labels new_labels.csv
```
Shows each image next to a prefilled form. Confirm, mark too dark/off, or fix each row.
The results go to `new_labels.reviewed.csv`. Merge them into the training set with:
```bash
python -m markup_helper.merge_reviewed --reviewed new_labels.reviewed.csv --source-dir source_data/<folder> --dry-run
```
Drop `--dry-run` to write the file. See [markup_helper/README.md](markup_helper/README.md).

**2. Regenerate the dataset**
```bash
python research/prepare_full_dataset.py
```

**3. Train models**
```bash
python lcd_reader/train_sklearn.py --task all --dataset research/dataset --output-dir lcd_reader/models_sklearn
```

**4. Validate**
```bash
python research/test_on_original_images.py
```

Training takes ~25 minutes for all 7 tasks on CPU. See [lcd_reader/README.md](lcd_reader/README.md) for details.

## Performance

| Metric | Value |
|--------|-------|
| Overall accuracy | 95% |
| Per-task accuracy | 98.6% |
| Temperature accuracy | 95% |
| Icon accuracy | 95-100% |
| Inference time | <10ms per image |
| Average confidence | 98-99% |
| Model size | ~350 MB (7 models) |

## Limitations

- **Temperature range**: Trained on 42-81 C; may not generalize outside this range
- **Icon bias**: Heating and Pump icons are always ON in training data (no OFF examples exist)
- **Rare digits**: Some digit classes have very few training samples and may be confused with similar digits
- **Dark images**: ~30% of camera snapshots are pitch-black (LCD off / camera in dark) and are automatically rejected. With the screen-state gate loaded these (and blank/blurry/glare frames) are instead reported as `off`/`unreadable`
- **Fault codes**: Only `F.75` has been seen. The reader reports that there is a fault, not which one, and may miss it on very dark or unlit displays
- **Display detection**: Requires the LCD border to be visible for edge-based detection; falls back to expected-position crop otherwise. After the camera is moved, add the new LCD box to `lcd_reader/camera_positions.json` (applies to snapshots from its `since` date, or `YYYY-MM-DD HH:MM:SS`, on)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
