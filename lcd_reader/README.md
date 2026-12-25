# Quick Start Guide: Deep Learning LCD Reader

## Overview

Complete deep learning solution for reading Vaillant heater LCD displays. Recognizes:
- **Temperature** (2 digits: tens and ones)
- **5 Status Icons**: Burn, Heating, Hotwater, Pump, Gasvalve

**Accuracy**: 95.9% of temperatures, 94.8% with all icons also correct (888 held-out snapshots)

**No made-up readings** - Automatically detects:
- Displays too dark to read (reported as `unreadable` by the screen-state gate)
- Fault codes, `F.xx` (reported as `fault`)
- Overexposed images (too bright)
- Invalid/corrupted images

> **Note:** Commands in this document assume your working directory is `lcd_reader/`. When running from the project root, prefix paths accordingly and pass the model folder (e.g., `python lcd_reader/lcd_reader_dl.py --model-dir lcd_reader/models_sklearn --image ...`).

---

## Prerequisites

```bash
# Activate virtual environment
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate     # Windows

# Required packages (already installed if using requirements.txt)
pip install opencv-python numpy scikit-learn matplotlib
```

---

## Usage

### 1. Single Image Inference

```bash
# Process a single LCD image
python lcd_reader_dl.py --image path/to/image.jpg

# With visualization
python lcd_reader_dl.py --image path/to/image.jpg --visualize
```

**Example output:**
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

### 2. Batch Processing

```python
from lcd_reader_dl import LCDReaderDL

# Initialize reader (loads the 7 task models and the gate)
reader = LCDReaderDL(model_dir='models_sklearn')

# Process image
result = reader.read_lcd('path/to/image.jpg')

# Access results
if not result['success']:
    print(f"Error: {result['error']}")
elif result['temperature'] is None:
    print(f"No reading: {result['screen_state']}")  # 'unreadable', 'off' or 'fault'
else:
    print(f"Temperature: {result['temperature']}°")
    print(f"Burn: {result['burn']['state']}")
    print(f"Heating: {result['heating']['state']}")
    # ... etc
```

### 3. Production Integration

```python
from lcd_reader_dl import LCDReaderDL

reader = LCDReaderDL()  # load the models once, not per image

def read_lcd_safe(image_path):
    try:
        result = reader.read_lcd(image_path)

        if not result['success']:
            print(f"Error: {result['error']}")
            return None

        # Dark display, blank display or fault code: digits and icons are None
        if result['temperature'] is None:
            print(f"No reading: {result['screen_state']}")
            return result

        # Low confidence is a hint only: wrong readings often have ~100% confidence
        if result['digit1']['confidence'] < 0.95:
            print(f"Warning: Low confidence on digit1")

        return result

    except Exception as e:
        print(f"Exception: {e}")
        return None
```

---

## File Structure

```
.
├── lcd_reader_dl.py              # Main inference pipeline
├── models_sklearn/               # Trained models (8 files)
│   ├── digit1_mlp.pkl
│   ├── digit2_mlp.pkl
│   ├── burn_mlp.pkl
│   ├── heating_mlp.pkl
│   ├── hotwater_mlp.pkl
│   ├── pump_mlp.pkl
│   ├── gasvalve_mlp.pkl
│   └── screen_state_mlp.pkl      # Gate: ok / off / unreadable
├── lcd_segmentation_full.py      # LCD detection and region extraction
├── camera_positions.json         # Calibrated LCD box per camera position
├── fault_detector.py             # Fault code (F.xx) check
├── fault_f_template.png          # Template used by the fault check
├── train_sklearn.py              # Training pipeline
└── tests/
```

---

## Training (If Needed)

### Retrain Single Task

```bash
# Retrain digit1 model
python train_sklearn.py --task digit1 --dataset ../research/dataset

# Retrain hotwater icon
python train_sklearn.py --task hotwater --dataset ../research/dataset
```

### Retrain All Tasks

```bash
python train_sklearn.py --task all --dataset ../research/dataset
```

**Training time**: about 1 to 5.5 hours per task on CPU with three tasks running at once (62,721 crops
per task); the gate takes about 1 minute. New models overwrite the ones in `models_sklearn/`; use
`--output-dir` to keep both and compare. The digit models need several GB of memory each.

---

## Testing

### Run Full Test Suite

```bash
# Test on original images from source_data/ (run from project root)
python research/test_on_original_images.py

# This will:
# 1. Load the held-out images from research/dataset/test
# 2. Run inference
# 3. Compare with ground truth
# 4. Generate evaluation report
```

---

## Performance Expectations

| Metric | Expected Value |
|--------|---------------|
| Temperature accuracy | 95.9% |
| Temperature and all icons correct | 94.8% |
| Inference time | ~40ms per image (desktop CPU, models loaded) |

Measured on 888 snapshots kept out of training. They share camera positions with the training images,
so expect lower accuracy after the camera moves.

---

## Image Validation

Dark displays are handled by the screen-state gate (`screen_state_mlp.pkl`), which returns a success
result with `screen_state: 'unreadable'` and `temperature: None`. The checks below cover the rest.

### Validation Checks

The system automatically validates:
1. **Brightness**: Image mean must be between 15-245 (on 0-255 scale). The lower limit applies only without the gate
2. **Contrast**: Standard deviation must be at least 5. Applies only without the gate
3. **Size**: Minimum 100x50 pixels

### Validation Thresholds

Configure validation when initializing the reader. While the gate model is loaded, `min_brightness`
and `min_std` have no effect:

```python
from lcd_reader_dl import LCDReaderDL

# Default thresholds (recommended)
reader = LCDReaderDL(
    model_dir='models_sklearn',
    min_brightness=15.0,   # Reject if mean < 15
    max_brightness=245.0,  # Reject if mean > 245
    min_std=5.0            # Reject if std < 5
)

# Stricter validation (less tolerant)
reader = LCDReaderDL(min_brightness=20.0, min_std=10.0)

# More permissive (allow darker images)
reader = LCDReaderDL(min_brightness=10.0, min_std=3.0)
```

### Skipping Validation (Not Recommended)

For debugging only:

```python
# Skip validation (may produce false positives)
result = reader.read_lcd('image.jpg', skip_validation=True)
```

### Validation Error Response

When validation fails, the error response includes metrics (this example is without the gate):

```python
{
  'success': False,
  'error': 'Image too dark (mean=0.2 < 15.0)',
  'error_type': 'validation_failed',
  'details': {
    'stage': 'image_validation',
    'metrics': {
      'mean_brightness': 0.25,
      'std_dev': 7.59,
      'shape': (480, 640),
      'min_value': 0.0,
      'max_value': 255.0
    }
  }
}
```

### Common Validation Failures

| Error | Cause | Solution |
|-------|-------|----------|
| Image too dark (without the gate) | Camera off/in darkness | Check camera power, lighting |
| Image too bright | Overexposed | Adjust camera exposure settings |
| No contrast (without the gate) | Uniform image | Check camera focus, verify LCD visible |

---

## Troubleshooting

### Issue: Low accuracy on new images

**Solution**: Images might be outside training distribution. Retrain with new samples:
1. If the camera moved, first add its position to `camera_positions.json`; that alone may fix it
2. Label and review the new images, then merge them into `training_set_v3.csv`
3. Run `research/prepare_full_dataset.py` to regenerate the dataset
4. Retrain (see [Training](#training-if-needed))

The [main README](../README.md#retraining) has the full steps.

### Issue: "Model not found" error

**Solution**: Ensure models exist in `models_sklearn/`:
```bash
ls models_sklearn/*.pkl
# Should show 8 .pkl files (only screen_state_mlp.pkl is optional)

# If missing, restore them from git:
git checkout -- models_sklearn
```

### Issue: Display detection fails

**Solution**: If the camera moved, add its position to `camera_positions.json`. Otherwise check that the
LCD is clearly visible:
```python
from lcd_segmentation_full import extract_all_regions

# Visualize extraction
regions = extract_all_regions('image.jpg', visualize=True)
```

---

## API Reference

### LCDReaderDL Class

```python
class LCDReaderDL:
    def __init__(self, model_dir='models_sklearn')
        """Load the 7 task models, and the gate if present"""

    def read_lcd(self, image_path, visualize=False, skip_validation=False)
        """
        Process LCD image and return predictions

        Returns:
        {
            'temperature': '47',
            'digit1': {'value': 4, 'confidence': 0.99},
            'digit2': {'value': 7, 'confidence': 0.99},
            'burn': {'state': True, 'confidence': 1.0},
            'heating': {'state': True, 'confidence': 1.0},
            'hotwater': {'state': True, 'confidence': 1.0},
            'pump': {'state': True, 'confidence': 1.0},
            'gasvalve': {'state': True, 'confidence': 1.0},
            'success': True,
            'screen_state': 'ok',   # absent without the gate model
            'validation': {...}
        }

        For 'unreadable', 'off' and 'fault' screens, 'success' is True and
        temperature, digits and icons are None.
        """
```

---

## Comparison with Classical CV

| Feature | Classical CV | Deep Learning |
|---------|-------------|---------------|
| Temperature accuracy | 64% | **96%** |
| Icon support | No | **Yes** |
| Setup time | Days | Hours |
| Inference speed | 3 img/sec | **~25 img/sec** |
| Manual tuning | Required | **Not required** |

**Recommendation**: Use deep learning for production.

---

## Deployment Checklist

- [ ] Verify all 8 models exist in `models_sklearn/`
- [ ] Include `camera_positions.json`, `fault_detector.py` and `fault_f_template.png`
- [ ] Make sure consumers accept an empty temperature (`unreadable`, `off`, `fault`)
- [ ] Test on sample images with `lcd_reader_dl.py`
- [ ] Validate accuracy meets requirements (>90%)
- [ ] Add a `camera_positions.json` entry whenever the camera moves
- [ ] Document expected temperature range
- [ ] Plan retraining schedule (quarterly recommended)
