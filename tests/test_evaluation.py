import torch

from evaluation import evaluate_batch, sudoku_is_valid


SOLUTION = torch.tensor(
    [
        [5, 3, 4, 6, 7, 8, 9, 1, 2],
        [6, 7, 2, 1, 9, 5, 3, 4, 8],
        [1, 9, 8, 3, 4, 2, 5, 6, 7],
        [8, 5, 9, 7, 6, 1, 4, 2, 3],
        [4, 2, 6, 8, 5, 3, 7, 9, 1],
        [7, 1, 3, 9, 2, 4, 8, 5, 6],
        [9, 6, 1, 5, 3, 7, 2, 8, 4],
        [2, 8, 7, 4, 1, 9, 6, 3, 5],
        [3, 4, 5, 2, 8, 6, 1, 7, 9],
    ]
)


def test_sudoku_validity_checks_constraints_and_clues():
    puzzle = torch.zeros_like(SOLUTION)
    puzzle[0, 0] = 5
    assert sudoku_is_valid(SOLUTION, puzzle)

    invalid = SOLUTION.clone()
    invalid[0, 0] = 6
    assert not sudoku_is_valid(invalid, puzzle)


def test_sudoku_metrics_separate_cell_exact_and_validity():
    prediction = SOLUTION.reshape(1, -1)
    target = prediction.clone()
    metrics = evaluate_batch("sudoku", prediction, target, inputs=torch.zeros_like(prediction))
    assert metrics == {
        "correct_cells": 81,
        "total_cells": 81,
        "exact_examples": 1,
        "examples": 1,
        "valid_examples": 1,
    }


def test_arc_exact_match_is_not_cell_accuracy():
    target = torch.tensor([[1, 2, 3, 4]])
    prediction = torch.tensor([[1, 2, 3, 0]])
    metrics = evaluate_batch("arc", prediction, target)
    assert metrics["correct_cells"] == 3
    assert metrics["exact_examples"] == 0
    assert metrics["examples"] == 1
