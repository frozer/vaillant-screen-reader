# Motion Integration - LCD Reader Wrapper

## Overview

`motion_reader.py` is a Motion event integration wrapper that processes Vaillant LCD display images and outputs structured JSON for easy integration into bash scripts and event handlers.

**Features:**
- Single-line JSON output (stdout only)
- Comprehensive error handling
- Bash-friendly design (command substitution compatible)
- Confidence threshold support
- Exit code signals (0=success, 1=error, 2=wrong arguments)
- Reports dark displays and fault codes instead of making up a temperature

---

## Installation

### Prerequisites

```bash
# Activate virtual environment
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate     # Windows

# Ensure dependencies are installed
pip install -r requirements.txt
```

### Files Required

- `motion_reader.py` - Main wrapper script
- `lcd_reader/` - Deep learning inference system
- `lcd_reader/models_sklearn/` - Trained models (8 .pkl files; only `screen_state_mlp.pkl` is optional)
- `lcd_reader/fault_detector.py` and `lcd_reader/fault_f_template.png` - Fault code check
- `lcd_reader/camera_positions.json` - Where the LCD is in the image

### Camera Position

The calibrated LCD positions in `lcd_reader/camera_positions.json` are for the
author's camera. For your own, replace them with the LCD box from one of your snapshots; otherwise
the reader looks at the wrong part of the image and may still return a temperature.

Add a new entry each time the camera moves. The entry is chosen by the date in the filename
(`YYYYMMDDhhmmss`, e.g. `cam01-snapshot-20261222120001.jpg`); files without one use the latest entry.

---

## Usage

### Command Line

```bash
# Basic usage
python motion_reader.py --filename /path/to/image.jpg

# With confidence threshold (optional)
python motion_reader.py --filename /path/to/image.jpg --min-confidence 0.95
```

### Bash Integration

```bash
#!/bin/bash

# Capture JSON output
METADATA=$(python motion_reader.py --filename "${IMAGE_PATH}" 2>/dev/null)
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "Success: ${METADATA}"

    # Parse with jq (must be installed). There is a temperature only when screenState is "ok".
    STATE=$(echo "${METADATA}" | jq -r '.screenState')
    if [ "${STATE}" = "ok" ]; then
        TEMP=$(echo "${METADATA}" | jq -r '.temperature')
        echo "Temperature: ${TEMP}°C"
    else
        echo "No reading: ${STATE}"   # unreadable, off or fault
    fi
else
    ERROR_MSG=$(echo "${METADATA}" | jq -r '.error.message')
    echo "Error: ${ERROR_MSG}"
fi
```

### Motion Event Handler Example

```bash
#!/bin/bash
# Motion on_picture_save event handler

PYTHON_BIN="/path/to/venv/bin/python"
READER_SCRIPT="/path/to/motion_reader.py"
IMAGE_PATH="$1"  # Motion passes filename as first argument

# Process LCD reading
METADATA=$("${PYTHON_BIN}" "${READER_SCRIPT}" --filename "${IMAGE_PATH}" 2>/dev/null)

# Log to syslog with metadata
logger -t "camera/event" "{\"event\":\"motion_detected\",\"metadata\":${METADATA}}"

# Send to monitoring system
curl -X POST http://monitoring.local/api/events \
     -H "Content-Type: application/json" \
     -d "{\"source\":\"heater_cam\",\"data\":${METADATA}}"
```

---

## Output Format

### Success Response

```json
{
  "screenState": "ok",
  "temperature": 45,
  "isGasBurning": true,
  "isHeating": true,
  "isHotWater": true,
  "isInternalPumpRunning": true,
  "isGasValveOpened": true
}
```

**Field Descriptions:**
- `screenState`: String - `ok` (normal reading), `off` (screen blank/standby), `unreadable` (too dark/blur/glare/corrupt), or `fault` (the display shows a fault code, `F.xx`)
- `temperature`: Integer (degrees Celsius), or `null` when `screenState` is `off`/`unreadable`/`fault`
- `isGasBurning`: Boolean - Burn/flame icon state
- `isHeating`: Boolean - Heating radiator icon state
- `isHotWater`: Boolean - Hot water faucet icon state
- `isInternalPumpRunning`: Boolean - Pump/circulation icon state
- `isGasValveOpened`: Boolean - Gas valve icon state

**Exit Code:** 0

### Screen Off / Unreadable Response

When the display is too dark to read, the wrapper returns a **success** result (exit code 0) with
`screenState` set and `temperature: null`, not an error. The booleans are placeholders, not readings:

```json
{
  "screenState": "unreadable",
  "temperature": null,
  "isGasBurning": false,
  "isHeating": false,
  "isHotWater": false,
  "isInternalPumpRunning": false,
  "isGasValveOpened": false
}
```

A blank, lit display has the same shape with `"screenState": "off"`. The current model has no training
examples of one, so expect `off` only after retraining with some.

> **Contract change:** `screenState` is always present on success, and consumers must accept
> `temperature: null` when it is `off`, `unreadable` or `fault`. Images too dark to read used to be
> an error (exit code 1) and are now a success (exit code 0). `off` and `unreadable` come from the
> screen-state model (`screen_state_mlp.pkl`). Without that file, dark images are an error again;
> `fault` still works.

### Heater Fault Response

When the display shows a fault code (`F.xx`), the wrapper returns a **success** result (exit
code 0) with `screenState: "fault"`, `temperature: null` and every boolean `false`. The
booleans are placeholders, not readings. The code itself isn't reported, so check the heater.
Only `F.75` has been tested.

```bash
if [ "$(echo "${METADATA}" | jq -r '.screenState')" = "fault" ]; then
    echo "Heater shows a fault code"   # send your alert here
fi
```

### Error Response

```json
{
  "error": {
    "message": "File not found",
    "description": "The specified image file does not exist: /path/to/image.jpg",
    "filename": "/path/to/image.jpg",
    "context": {
      "error_type": "FileNotFoundError"
    }
  }
}
```

**Field Descriptions:**
- `error.message`: Brief error summary
- `error.description`: Detailed error explanation
- `error.filename`: Path to the problematic file
- `error.context`: Additional debugging information

**Exit Code:** 1

Wrong command-line arguments are different: usage text on stderr, no JSON, exit code 2.

---

## Error Types

| Error Type | Message | Cause |
|------------|---------|-------|
| FileNotFoundError | File not found | Image file doesn't exist |
| InvalidFileError | Invalid file | The path is not a file |
| PermissionError | Permission denied | Cannot read image file |
| ConfigurationError | LCD reader not found | Missing lcd_reader directory |
| ImportError | Cannot import LCD reader | Missing Python dependencies or `lcd_reader/` files |
| InitializationError | Cannot initialize LCD reader | Missing model files |
| ProcessingError | Image processing failed | Unexpected error while reading the image |
| *(none)* | Recognition failed | Corrupt, overexposed or very small image; see `context.lcd_reader_error` |
| *(none)* | Low confidence | Predictions don't meet `--min-confidence`; see `context.low_confidence_fields` |

---

## Options

### --filename (required)

Full path to the LCD image file.

```bash
python motion_reader.py --filename /var/lib/motion/snapshot.jpg
```

### --min-confidence (optional)

Minimum confidence threshold for predictions (0.0-1.0). If any prediction falls below this threshold, returns an error. It applies only to normal readings, not to `unreadable`, `off` or `fault`.

Wrong readings often have close to 100% confidence, so this option catches few of them.

```bash
# Require 95% confidence
python motion_reader.py --filename image.jpg --min-confidence 0.95
```

**Default:** 0.0 (no filtering)

---

## Performance

| Metric | Value |
|--------|-------|
| Time per call | ~2 seconds, mostly loading the models (repeated on every call) |
| Inference alone | ~40 ms per image |
| Temperature accuracy | 95.9% |
| Temperature and all icons correct | 94.8% |

Times are from a desktop CPU; a small board will be slower. Accuracy was measured on 888 snapshots kept
out of training. See the [main README](README.md#performance) for details.

---

## Troubleshooting

### Issue: "Cannot import LCD reader" or "No module named 'numpy'"

**Cause:** Python dependencies not installed or wrong Python interpreter

**Solution:**
```bash
# Ensure virtual environment is active
source venv/bin/activate
python motion_reader.py --filename image.jpg

# Or use the venv Python directly
/path/to/venv/bin/python motion_reader.py --filename image.jpg
```

### Issue: "Cannot initialize LCD reader" or "Model not found"

**Cause:** Missing trained models

**Solution:**
```bash
# Check models exist
ls lcd_reader/models_sklearn/*.pkl

# Should show 8 files:
# digit1_mlp.pkl, digit2_mlp.pkl, burn_mlp.pkl,
# heating_mlp.pkl, hotwater_mlp.pkl, pump_mlp.pkl, gasvalve_mlp.pkl,
# screen_state_mlp.pkl (optional)

# If missing, restore them from git:
git checkout -- lcd_reader/models_sklearn
```

### Issue: "Recognition failed" or "Failed to extract LCD regions"

**Cause:** The image is corrupt, overexposed or very small, or the display wasn't found

**Solution:**
1. Check that the image opens and shows the LCD clearly
2. Check the lighting and camera exposure

### Issue: Wrong temperatures, or `unreadable` on clear images

**Cause:** Usually the camera moved, so the reader looks at the wrong part of the image

**Solution:** Add the new position to `lcd_reader/camera_positions.json` (see [Camera Position](#camera-position))

### Issue: JSON output contaminated with warnings

**Cause:** OpenCV or other libraries printing to stderr

**Solution:**
```bash
# Redirect stderr to suppress warnings
METADATA=$(python motion_reader.py --filename image.jpg 2>/dev/null)
```

### Issue: Low confidence errors when using --min-confidence

**Cause:** Predictions don't meet confidence threshold

**Solution:**
1. Lower the threshold (e.g., 0.90 instead of 0.95)
2. Improve image quality (better lighting, clearer LCD)
3. Retrain models with more diverse data
4. Check which specific fields have low confidence in error context

---

## Integration Examples

### 1. Motion Configuration

Add to `/etc/motion/motion.conf`:

```conf
# Execute on picture save
on_picture_save /path/to/process_lcd.sh %f
```

`/path/to/process_lcd.sh`:
```bash
#!/bin/bash
METADATA=$(/path/to/venv/bin/python /path/to/motion_reader.py --filename "$1" 2>/dev/null)
if [ $? -eq 0 ]; then
    logger -t "heater_monitor" "LCD reading: ${METADATA}"
fi
```

### 2. Cron Job for Periodic Capture

```bash
*/5 * * * * /path/to/capture_and_process.sh
```

`capture_and_process.sh`:
```bash
#!/bin/bash
# The date in the name selects the camera position. Use the same aspect ratio as its image_size.
IMAGE="/tmp/heater_snapshot_$(date +%Y%m%d%H%M%S).jpg"
fswebcam -r 640x480 --no-banner "$IMAGE"
RESULT=$(/path/to/venv/bin/python /path/to/motion_reader.py --filename "$IMAGE" 2>/dev/null)
echo "$RESULT" >> /var/log/heater_readings.jsonl
rm "$IMAGE"
```

---

## Deployment Checklist

- [ ] Virtual environment created and dependencies installed
- [ ] All 8 model files present in `lcd_reader/models_sklearn/`
- [ ] `lcd_reader/camera_positions.json` matches your camera
- [ ] Consumers accept `temperature: null`
- [ ] Integration script tested with sample images
- [ ] Error handling tested (missing files, invalid images)
- [ ] Logging configured (successful readings and errors)
- [ ] Monitoring alerts set up (for `fault`, repeated `unreadable`, and errors)
