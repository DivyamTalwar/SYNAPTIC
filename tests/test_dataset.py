import json

import numpy as np
import pytest

from synaptic import ReasoningDataset


def test_missing_dataset_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError, match="never substitutes random"):
        ReasoningDataset(str(tmp_path / "missing.json"), "sudoku")


def test_arc_augmentation_keeps_input_and_target_aligned(tmp_path):
    data = [{"input": [[0, 1], [2, 3]], "target": [[10, 11], [12, 13]]}]
    path = tmp_path / "arc.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    np.random.seed(4)

    sample = ReasoningDataset(str(path), "arc", augment=True)[0]
    input_grid = sample["input_ids"].numpy().reshape(2, 2)
    target_grid = sample["labels"].numpy().reshape(2, 2)
    np.testing.assert_array_equal(target_grid - input_grid, np.full((2, 2), 10))


def test_malformed_dataset_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"input": [[1]]}]), encoding="utf-8")
    with pytest.raises(ValueError, match="input and target"):
        ReasoningDataset(str(path), "arc")
