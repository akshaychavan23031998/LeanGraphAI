"""Unit tests for vector similarity operations."""

import numpy as np
import pytest

from leangraph_ai import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
)


def test_cosine_identical_vectors():
    assert cosine_similarity(
        [1, 0], [1, 0]
    ) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors():
    assert cosine_similarity(
        [1, 0], [0, 1]
    ) == pytest.approx(0.0)


def test_cosine_opposite_vectors():
    assert cosine_similarity(
        [1, 0], [-1, 0]
    ) == pytest.approx(-1.0)


def test_cosine_scaled_vectors():
    assert cosine_similarity(
        [1, 2], [2, 4]
    ) == pytest.approx(1.0)


def test_euclidean_distance():
    assert euclidean_distance(
        [0, 0], [3, 4]
    ) == pytest.approx(5.0)


def test_euclidean_identical_vectors():
    assert euclidean_distance(
        [1, 2], [1, 2]
    ) == pytest.approx(0.0)


def test_dot_product():
    assert dot_product(
        [1, 2, 3], [4, 5, 6]
    ) == pytest.approx(32.0)


def test_zero_vector_cosine():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 1])


@pytest.mark.parametrize(
    "function",
    [
        cosine_similarity,
        euclidean_distance,
        dot_product,
    ],
)
def test_dimension_mismatch(function):
    with pytest.raises(ValueError):
        function([1, 2], [1, 2, 3])


@pytest.mark.parametrize(
    "function",
    [
        cosine_similarity,
        euclidean_distance,
        dot_product,
    ],
)
def test_empty_vectors(function):
    with pytest.raises(ValueError):
        function([], [])


@pytest.mark.parametrize(
    "function",
    [
        cosine_similarity,
        euclidean_distance,
        dot_product,
    ],
)
def test_invalid_values(function):
    with pytest.raises(ValueError):
        function([np.nan, 1], [1, 2])


def test_multidimensional_input():
    with pytest.raises(ValueError):
        cosine_similarity(
            [[1, 2]],
            [[1, 2]],
        )