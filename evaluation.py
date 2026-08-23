"""Task-level metrics for reasoning benchmarks."""

from typing import Dict, Optional

import torch


def exact_match(prediction: torch.Tensor, target: torch.Tensor) -> bool:
    return prediction.shape == target.shape and torch.equal(prediction, target)


def sudoku_is_valid(prediction: torch.Tensor, puzzle: Optional[torch.Tensor] = None) -> bool:
    """Validate Sudoku constraints and, when supplied, preserve non-zero clues."""

    if prediction.numel() != 81:
        return False
    grid = prediction.detach().to(device="cpu", dtype=torch.long).reshape(9, 9)
    expected = list(range(1, 10))

    if puzzle is not None:
        clues = puzzle.detach().to(device="cpu", dtype=torch.long).reshape(9, 9)
        fixed = clues != 0
        if not torch.equal(grid[fixed], clues[fixed]):
            return False

    groups = [grid[row] for row in range(9)]
    groups += [grid[:, column] for column in range(9)]
    groups += [
        grid[row : row + 3, column : column + 3].reshape(-1)
        for row in range(0, 9, 3)
        for column in range(0, 9, 3)
    ]
    return all(sorted(group.tolist()) == expected for group in groups)


def evaluate_batch(
    task_type: str,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    inputs: Optional[torch.Tensor] = None,
) -> Dict[str, int]:
    """Return additive counts so callers can aggregate without batch bias."""

    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have identical shapes")
    if predictions.ndim < 2:
        raise ValueError("a leading batch dimension is required")
    if inputs is not None and inputs.shape != predictions.shape:
        raise ValueError("inputs and predictions must have identical shapes")

    flat_predictions = predictions.reshape(predictions.shape[0], -1)
    flat_targets = targets.reshape(targets.shape[0], -1)
    totals = {
        "correct_cells": int((flat_predictions == flat_targets).sum().item()),
        "total_cells": int(flat_targets.numel()),
        "exact_examples": 0,
        "examples": int(flat_targets.shape[0]),
        "valid_examples": 0,
    }

    for index in range(flat_targets.shape[0]):
        totals["exact_examples"] += int(
            exact_match(flat_predictions[index], flat_targets[index])
        )
        if task_type == "sudoku":
            puzzle = None if inputs is None else inputs.reshape(inputs.shape[0], -1)[index]
            totals["valid_examples"] += int(
                sudoku_is_valid(flat_predictions[index], puzzle=puzzle)
            )
    return totals
