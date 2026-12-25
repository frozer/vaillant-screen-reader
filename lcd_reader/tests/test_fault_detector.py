"""Tests for the fault-code check and how the reader and its wrappers report it.

Run from the repository root: python -m pytest lcd_reader/tests -q
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'lcd_reader'), str(ROOT)]

import fault_detector  # noqa: E402
import generate_training_csv  # noqa: E402
import lcd_reader_dl  # noqa: E402
import motion_reader  # noqa: E402
from research import prepare_full_dataset as prep  # noqa: E402

ICONS = ['burn', 'heating', 'hotwater', 'pump', 'gasvalve']


def lcd(fault=False):
    """Synthetic 330x189 LCD: '47' on a light background, optionally with 'F.'."""
    roi = np.full((189, 330), 190, np.uint8)
    cv2.putText(roi, '47', (185, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.5, 60, 6)
    if fault:
        f = cv2.imread(str(fault_detector.TEMPLATE_PATH), cv2.IMREAD_UNCHANGED)
        roi[2:92, 78:156] = np.where(f[:, :, 3] > 0, f[:, :, 0], 190)
    return roi


@pytest.mark.parametrize('scale', [1, 1 / 3])  # 1/3 is about the size in real snapshots
def test_detects_fault(scale):
    roi = cv2.resize(lcd(fault=True), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    is_fault, score = fault_detector.detect_fault(roi)
    assert is_fault and score > 0.9
    assert fault_detector.detect_fault(cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR))[0]


def test_detects_dim_low_contrast_fault():
    dim = (lcd(fault=True) * 0.15 + 40).astype(np.uint8)
    assert fault_detector.detect_fault(dim)[0]


@pytest.mark.parametrize('roi', [
    lcd(), np.full((63, 110), 120, np.uint8), np.zeros((63, 110, 3), np.uint8), None])
def test_no_fault(roi):
    assert fault_detector.detect_fault(roi)[0] is False


def test_missing_template_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(fault_detector, 'TEMPLATE_PATH', tmp_path / 'none.png')
    monkeypatch.setattr(fault_detector, '_templates', fault_detector._templates.__wrapped__)
    with pytest.raises(FileNotFoundError):
        fault_detector.detect_fault(lcd())


@pytest.fixture
def fault_result(monkeypatch):
    """read_lcd() on a fault display. No models are loaded, so using one would fail."""
    reader = lcd_reader_dl.LCDReaderDL.__new__(lcd_reader_dl.LCDReaderDL)
    monkeypatch.setattr(lcd_reader_dl, 'find_display_region', lambda path: lcd(fault=True))
    result = reader.read_lcd('any.jpg')
    assert 'FAULT' in reader.format_result(result)
    return result


def test_read_lcd_reports_fault_before_gate_and_models(fault_result):
    assert fault_result['success'] and fault_result['screen_state'] == 'fault'
    assert all(fault_result[k] is None for k in ['temperature', 'digit1', 'digit2', *ICONS])


@pytest.mark.parametrize('extra', [[], ['--min-confidence', '0.9']])
def test_motion_json(fault_result, extra, monkeypatch, tmp_path, capsys):
    class FakeReader:
        def __init__(self, model_dir):
            pass

        def read_lcd(self, path, visualize=False):
            return fault_result

    image = tmp_path / 'x.jpg'
    image.write_bytes(b'x')
    monkeypatch.setattr(lcd_reader_dl, 'LCDReaderDL', FakeReader)
    monkeypatch.setattr(sys, 'argv', ['motion_reader.py', '--filename', str(image), *extra])
    monkeypatch.setattr(sys, 'path', list(sys.path))

    with pytest.raises(SystemExit) as e:
        motion_reader.main()

    out = json.loads(capsys.readouterr().out)
    assert e.value.code == 0
    assert out.pop('screenState') == 'fault' and out.pop('temperature') is None
    assert len(out) == 5 and not any(out.values())


def test_auto_label_row(fault_result):
    assert generate_training_csv.result_to_row('x.jpg', fault_result, 'dir') == \
        'x.jpg;;;;;;;dir;fault\n'


def test_dataset_loaders_skip_fault_rows(tmp_path):
    path = tmp_path / 't.csv'
    path.write_text(generate_training_csv.HEADER
                    + 'a.jpg;45;true;true;false;true;true;d;ok\n'
                    + 'b.jpg;;;;;;;d;fault\n', encoding='utf-8')
    assert [s['filename'] for s in prep.load_training_set(path)] == ['a.jpg']
    assert prep.load_screen_state_samples(path) == (['d/a.jpg'], [], [])
