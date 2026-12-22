import math

import pytest
import torch

from backend import metrics


def test_entropy_of_uniform_distribution():
    assert metrics.entropy(torch.zeros(16)) == pytest.approx(math.log(16))


def test_entropy_of_certain_distribution():
    assert metrics.entropy(torch.tensor([1000.0, 0.0, 0.0])) == pytest.approx(0.0)


def test_top_k_is_ordered_and_bounded():
    result = metrics.top_k(torch.tensor([0.0, 3.0, 1.0]), 5)

    assert [token for token, _ in result] == [1, 2, 0]
    assert sum(p for _, p in result) == pytest.approx(1.0)


def test_l2_norm():
    assert metrics.l2_norm(torch.tensor([3.0, 4.0])) == pytest.approx(5.0)
