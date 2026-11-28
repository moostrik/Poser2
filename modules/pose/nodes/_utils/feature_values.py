"""A feature with new values, as the nodes that compute values on a feature's behalf hand it on."""

import numpy as np

from ...features import BaseFeature


def with_values(original: BaseFeature, values: np.ndarray) -> BaseFeature:
    """``original``'s feature with ``values`` in place of its own: its scores kept, and 0.0 where a value is NaN
    (for 2D data, where any coordinate of an element is)."""
    has_nan = np.any(np.isnan(values), axis=-1) if values.ndim > 1 else np.isnan(values)
    scores = np.where(has_nan, 0.0, original.scores).astype(np.float32)
    return type(original)(values=values, scores=scores)
