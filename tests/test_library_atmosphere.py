"""Tests for the relationship between zenith angle and airmass."""

import numpy as np

from lezargus.library import atmosphere


def test_zenith_angle_from_airmass() -> None:
    """Check the secant, blended, and near-horizon regions in radians."""
    angles = np.deg2rad([[0, 60, 75, 77.5], [80, 85, 89.99, 90]])
    values = atmosphere.airmass(zenith_angle=angles)
    recovered = atmosphere.zenith_angle_from_airmass(values)
    np.testing.assert_allclose(recovered, angles, rtol=0, atol=1e-12)


def test_zenith_angle_scalar() -> None:
    """Airmass two corresponds to a zenith angle of sixty degrees."""
    angle = atmosphere.zenith_angle_from_airmass(2.0)
    assert isinstance(angle, float)
    np.testing.assert_allclose(angle, np.pi / 3)


def test_zenith_angle_out_of_range() -> None:
    """Invalid entries should not affect valid neighbors."""
    values = np.array([0.5, 1, 100, np.nan, np.inf])
    recovered = atmosphere.zenith_angle_from_airmass(values)
    np.testing.assert_allclose(recovered, [np.nan, 0, np.nan, np.nan, np.nan])
