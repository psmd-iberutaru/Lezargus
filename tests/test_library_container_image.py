"""Tests for the Lezargus image container."""

import numpy as np

from lezargus.library.container import LezargusImage


def test_image_scalar_wavelength() -> None:
    """Keep the one-element wavelength axis required by the FITS writer."""
    image = LezargusImage(data=np.ones((3, 4)), wavelength=5e-7)
    assert image.wavelength.shape == (1,)
    np.testing.assert_allclose(image.wavelength, [5e-7])
