"""The array filter that fits a feature: the feature says what kind it is, the node asks it here."""

from typing import TypeVar

from ...features import BaseFeature

T = TypeVar('T')


def array_class(feature_type: type[BaseFeature], plain: type[T], circular: type[T], point: type[T]) -> type[T]:
    """``circular`` for a feature whose values wrap, ``point`` for 2D points, ``plain`` for any other."""
    if feature_type.circular():
        return circular
    if feature_type.dimensions() == 2:
        return point
    return plain
