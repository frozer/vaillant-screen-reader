# Vaillant Screen Reader

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Computer vision system that reads Vaillant heater LCD displays from camera snapshots, extracting temperature and status icon states.

## Features

- **Temperature recognition** - reads 2-digit temperature (tens + ones) from the LCD
- **5 status icons** - detects Burn, Heating, Hot Water, Pump, and Gas Valve states
- **96% of temperatures read correctly** on held-out images (see [Performance](#performance))
- **Fast inference** - about 40 ms per image on a desktop CPU, after the models are loaded
- **JSON output mode** - single-line JSON for easy bash/script integration
- **Automatic image validation** - rejects overexposed or corrupted images
- **Fault detection** - reports `fault` instead of a made-up temperature when the display shows a
  fault code (`F.xx`); tested on `F.75`
- **Screen-state gate** - a model that runs before the digit models and reports `unreadable` for displays too dark
  to read, instead of a made-up temperature. It also supports `off` (blank/standby), but has no
  training examples of it yet
- **Moving camera support** - LCD positions are calibrated per date in
  `lcd_reader/camera_positions.json`
- **Label review tool** - browser app for checking auto-generated labels before retraining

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

# Run inference on an image (from the repository root)
python lcd_reader/lcd_reader_dl.py --image path/to/image.jpg --model-dir lcd_reader/models_sklearn
```

**Using your own camera?** The calibrated LCD positions in `lcd_reader/camera_positions.json` are for the
author's camera. Replace them with the LCD box from one of your snapshots; otherwise the reader
looks at the wrong part of the image and may still return a temperature.

## Usage

### Human-Readable Output

```bash
python lcd_reader/lcd_reader_dl.py --image path/to/image.jpg --model-dir lcd_reader/models_sklearn
```

```
============================================================
LCD READING RESULT (Deep Learning)
============================================================

Image Quality:
  Brightness: 142.0/255
  Contrast (std): 28.4
  Status: Image passed all validation checks

Temperature: 48 degrees
  Digit 1: 4 (confidence: 100.00%)
  Digit 2: 8 (confidence: 100.00%)

Status Icons:
  Burn        : ON  (confidence: 100.00%)
  Heating     : ON  (confidence: 100.00%)
  Hotwater    : OFF (confidence: 100.00%)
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

When the display is too dark to read, the wrapper still returns a success result, with
`screenState` set and `temperature: null`:

```json
{"screenState":"unreadable","temperature":null,"isGasBurning":false,"isHeating":false,"isHotWater":false,"isInternalPumpRunning":false,"isGasValveOpened":false}
```

A heater fault code (`F.xx`) gives the same shape with `"screenState":"fault"`, and a blank display
with `"screenState":"off"`.

Consumers must accept `temperature: null` for every state except `ok`. In those states the
booleans are always `false` and say nothing about the heater.

Exit codes: `0` = success (including the states without a reading), `1` = error, `2` = wrong
command-line arguments. Each call takes about 2 seconds, because it loads the models first. See [MOTION_INTEGRATION.md](MOTION_INTEGRATION.md) for full documentation.

## Python API

```python
import sys
sys.path.insert(0, 'lcd_reader')   # the modules import each other by plain name

from lcd_reader_dl import LCDReaderDL

reader = LCDReaderDL(model_dir='lcd_reader/models_sklearn')
result = reader.read_lcd('path/to/image.jpg')

if not result['success']:
    print(f"Error: {result['error']}")
elif result['temperature'] is None:
    print(f"No reading: {result['screen_state']}")   # 'unreadable', 'off' or 'fault'
else:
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
    'screen_state': 'ok',       # absent if the gate model file is missing
    'validation': {...}         # brightness/contrast metrics
}
```

When the display shows a fault code or can't be read, `read_lcd()` stops early and returns
`temperature`, the digits, and all icons as `None`:

```python
{
    'success': True,
    'screen_state': 'unreadable',   # or 'off' / 'fault'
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
    STATE=$(echo "${METADATA}" | jq -r '.screenState')
    if [ "${STATE}" = "ok" ]; then
        TEMP=$(echo "${METADATA}" | jq -r '.temperature')
        echo "Temperature: ${TEMP}°C"
    else
        echo "No reading: ${STATE}"
    fi
fi
```

See [MOTION_INTEGRATION.md](MOTION_INTEGRATION.md) for error handling, integration examples, and deployment guidance.

## How It Works

1. **LCD detection** - uses the calibrated LCD box for the snapshot's date from `lcd_reader/camera_positions.json`. Snapshots older than every entry fall back to edge detection. The date comes from the filename; files without one use the latest position
2. **Fault check** - `fault_detector.py` compares the area left of the digits with a template of the `F.` in a fault code. On a match the result is `fault` and no model runs
3. **Screen-state gate** - an MLP classifies the LCD crop (64×64 grayscale) as `ok`, `off` or `unreadable`. Anything but `ok` ends here
4. **Region extraction** - cuts 7 regions out of the LCD using a percentage-based layout: digit1 (tens), digit2 (ones), burn, heating, hotwater, pump, gasvalve
5. **Classification** - 7 independent scikit-learn MLPs (512-256-128 neurons each) classify the regions

The gate is optional: if `screen_state_mlp.pkl` is missing, step 3 is skipped and images that are too
dark are rejected with an error by a simple brightness/contrast check.

Models are stored as `.pkl` files in `lcd_reader/models_sklearn/` (~215 MB total).

## Project Structure

```
vaillant-screen-reader/
├── lcd_reader/
│   ├── lcd_reader_dl.py            # Main inference pipeline
│   ├── lcd_segmentation_full.py    # LCD detection and region extraction
│   ├── camera_positions.json       # Calibrated LCD box per camera position
│   ├── fault_detector.py           # Fault code (F.xx) check, with fault_f_template.png
│   ├── train_sklearn.py            # Model training pipeline
│   ├── README.md                   # Detailed LCD reader documentation
│   ├── models_sklearn/             # 7 task models + screen-state gate (.pkl)
│   └── tests/
├── motion_reader.py                # JSON output wrapper for scripts
├── generate_training_csv.py        # Auto-label new images using current models
├── markup_helper/                  # Browser tool for reviewing labels (FastAPI + React)
├── research/
│   ├── prepare_full_dataset.py     # Dataset generation with augmentation
│   ├── test_on_original_images.py  # End-to-end evaluation
│   └── *.md                        # Research notes and reports
├── plans/                          # Design notes for larger features
├── scripts/make_dist.cmd           # Build a deployable copy in dist/ (Windows)
├── requirements.txt
├── MOTION_INTEGRATION.md           # Motion/bash integration guide
├── CLAUDE.md                       # AI assistant context
└── LICENSE
```

## Retraining

Retrain to improve accuracy or to support new temperature ranges. If the camera has moved, first add its
new position to `lcd_reader/camera_positions.json`; otherwise the wrong part of the image is read.

The labeled snapshots (`source_data/`) are not in this repository, so a fresh clone needs its own images
and `source_data/training_set_v3.csv`.

**1. Label new images**
```bash
python generate_training_csv.py --source-dir path/to/new/images --output new_labels.csv
```
The CSV uses 9 columns ending in `SourceDir;ScreenState`. The `ScreenState` column encodes
the screen state: empty or `ok` = a normal reading, `off` = screen blank/standby,
`unreadable` = too dark/blur/glare/corrupt, `fault` = fault code shown. Rows other than `ok` keep
Temperature and icon columns blank. `fault`, `off` and `unreadable` are filled in
automatically where detected. Manually verify the CSV, then merge into `source_data/training_set_v3.csv`.

**1b. Review labels in the browser** *(optional, faster)*
```bash
# one-time setup (needs Node.js)
pip install -r markup_helper/api/requirements.txt
(cd markup_helper/webapp && npm install && npm run build)

# then open http://127.0.0.1:8000
python -m markup_helper.api.main --source-dir path/to/new/images --labels new_labels.csv
```
Shows each image next to a prefilled form. Confirm, mark too dark/off/fault, or fix each row.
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

Training runs on the CPU and is slow: about 8.5 hours for the current dataset (62,721 crops per task),
with three models training at a time. `--task all` trains them one after another, which may take longer.
To run some in parallel, use `--task <name>` in separate terminals; the digit models need several GB
of memory each. See [lcd_reader/README.md](lcd_reader/README.md) for details.

## Performance

Measured with the full pipeline on 888 labeled snapshots kept out of training (2025-12 to 2026-12).
A snapshot rejected as unreadable counts as wrong.

| Metric | Value |
|--------|-------|
| Temperature correct | 95.9% |
| Temperature, 2026-12-22 folder only (659 images) | 97.4% |
| Temperature and all 5 icons correct | 94.8% |
| Readable images wrongly rejected as unreadable | about 1% |
| Inference time | ~40 ms per image (desktop CPU, models loaded) |
| One `motion_reader.py` call | ~2 s, mostly loading the models |
| Model size | ~215 MB (8 models) |

The held-out snapshots come from the same camera positions as the training images, often minutes
apart, so expect lower accuracy after the camera moves.

## Limitations

- **Temperature range**: Labels cover 30-81 °C, but nearly all are 35-54 °C. Outside that range there are only a few examples per value
- **Confidence**: Wrong readings often have close to 100% confidence, so `--min-confidence` filters out few of them
- **Icon bias**: Heating and Pump are ON in about 98% of the training data, so their OFF state is less reliable
- **Dark images**: Very dim but readable displays are sometimes reported as `unreadable`
- **No `off` examples**: The gate has never seen a blank, lit display, so it can't report `off` yet
- **Fault codes**: Only `F.75` has been seen. The reader reports that there is a fault, not which one, and may miss it on very dark or unlit displays
- **Camera moves**: After the camera is moved, add the new LCD box to `lcd_reader/camera_positions.json` (applies to snapshots from its `since` date, or `YYYY-MM-DD HH:MM:SS`, on)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
