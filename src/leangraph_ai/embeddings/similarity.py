"""Vector similarity and distance calculations."""

import numpy as np
from numpy.typing import ArrayLike


def _validate_vectors(
    vector_a: ArrayLike,
    vector_b: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:

    a = np.asarray(vector_a, dtype=np.float64)
    b = np.asarray(vector_b, dtype=np.float64)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError(
            "Vectors must be one-dimensional."
        )

    if a.size == 0 or b.size == 0:
        raise ValueError(
            "Vectors cannot be empty."
        )

    if a.shape != b.shape:
        raise ValueError(
            "Vectors must have identical dimensions."
        )

    if not np.isfinite(a).all():
        raise ValueError(
            "Vector A contains invalid values."
        )

    if not np.isfinite(b).all():
        raise ValueError(
            "Vector B contains invalid values."
        )

    return a, b


def cosine_similarity(
    vector_a: ArrayLike,
    vector_b: ArrayLike,
) -> float:

    a, b = _validate_vectors(vector_a, vector_b)

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        raise ValueError(
            "Cosine similarity is undefined for zero vectors."
        )

    return float(
        np.clip(
            np.dot(a, b) / denominator,
            -1.0,
            1.0,
        )
    )


def euclidean_distance(
    vector_a: ArrayLike,
    vector_b: ArrayLike,
) -> float:

    a, b = _validate_vectors(vector_a, vector_b)

    return float(np.linalg.norm(a - b))


def dot_product(
    vector_a: ArrayLike,
    vector_b: ArrayLike,
) -> float:

    a, b = _validate_vectors(vector_a, vector_b)

    return float(np.dot(a, b))