"""Simulation code to simulate a SPECTRE observation.

This code simulates a SPECTRE observation, from the target on the sky, all
the way to the detector. We use other smaller simulators to simulate common
things (like the object itself or the atmosphere) and the specifics of their
implementations can be found there. Implementation specifics to the SPECTRE
instrument itself are found here.

By self-imposed convention, the attributes are generally named as `at_[stage]`
where the result is the simulated result right after simulating whichever
stage is named.

For ease, we package the smaller simulators within this single simulator class.
"""

# isort: split
# Import required to remove circular dependencies from type checking.
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lezargus.library import hint
# isort: split


import copy

import astropy.units
import numpy as np
import scipy.stats

import lezargus
from lezargus.library import logging


class SpectreSimulator:  # pylint: disable=too-many-public-methods
    """Main SPECTRE simulator class.

    By self-imposed convention, the attributes are generally named as
    `at_[stage]` where the result is the simulated result right after
    simulating whichever stage is named.
    """

    target: hint.TargetSimulator
    """The target object simulation. This is the working copy."""

    input_target: hint.TargetSimulator
    """The inputted target object simulation. We store this
    original copy as the actual working copy is being modified in place."""

    telescope: hint.IrtfTelescopeSimulator
    """The telescope simulation. This is the working copy."""

    input_telescope: hint.IrtfTelescopeSimulator
    """The inputted telescope simulation. We store this original copy as
    the actual working copy is being modified in place."""

    atmosphere: hint.AtmosphereSimulator
    """The atmosphere simulation. This is the working copy."""

    input_atmosphere: hint.AtmosphereSimulator | None
    """The inputted atmosphere simulation. We store this original copy as
    the actual working copy is being modified in place."""

    detector: hint.DetectorArray
    """The instance of the detector for the simulation. Each channel has
    their own detector instance and this is it, based on the channel."""

    channel: hint.Literal["visible", "nearir", "midir"]  # noqa: F821, UP037
    """The specific channel of the three channels of SPECTRE that we are
    simulating."""

    flat_lamp_in: bool = False
    """If True, the calibration apparatus flat lamp is considered in and on,
    and so the simulation injects it into the light path where required."""

    arc_lamp_in: bool = False
    """If True, the calibration apparatus arc lamp is considered in and on,
    and so the simulation injects it into the light path where required."""

    exposure_time: float
    """The exposure time of the integration, used near the end for Poisson
    statistics on the observation."""

    coadds: int
    """Co-adds are a way to combine multiple exposures into a single file,
    giving better signal to noise without saturating."""

    use_cache: bool = True
    """If True, we cache calculated values so that they do not need to
    be calculated every time when not needed. If False, caches are never
    returned and instead everything is always recomputed."""

    _cache_spectral_dispersion: hint.LezargusImage | None = None

    def __init__(
        self: SpectreSimulator,
        target: hint.TargetSimulator,
        telescope: hint.IrtfTelescopeSimulator,
        channel: str,
        exposure_time: float,
        coadds: int,
        atmosphere: hint.AtmosphereSimulator | None = None,
    ) -> None:
        """Initialize the SPECTRE simulator.

        Parameters
        ----------
        target : TargetSimulator
            The target simulator representing the object for simulated
            observing.
        telescope : IrtfTelescopeSimulator
            The telescope that the instrument is on. As the SPECTRE instrument
            is on the IRTF, we expect it to be an IRTF object.
        channel : str
            The name of the channel (of the three) which we are simulating.
        exposure_time : float
            The exposure time of the observation integration, in seconds.
        coadds : int
            The number of co-adds of the provided exposure time for the
            observation.
        atmosphere : AtmosphereSimulator, default = None
            The intervening atmosphere simulation object. If None, we skip
            applying an atmosphere; use this if the target object already has
            the correct atmosphere applied.

        Returns
        -------
        None

        """
        # We first store the original copies of the provided inputs.
        self.input_target = copy.deepcopy(target)
        self.input_telescope = copy.deepcopy(telescope)
        self.input_atmosphere = copy.deepcopy(atmosphere)
        # And the copies that we use.
        self.target = target
        self.telescope = telescope

        # Other miscellaneous values.
        self.coadds = coadds
        self.exposure_time = exposure_time

        # We need to make sure the atmosphere is properly applied.
        if atmosphere is None:
            # There is no provided atmosphere, check the target simulation.
            if target.atmosphere is None:
                logging.warning(
                    warning_type=logging.AccuracyWarning,
                    message="No atmosphere provided or found in the target.",
                )
            else:
                self.atmosphere = copy.deepcopy(target.atmosphere)
        else:
            # We apply the atmosphere to the target.
            self.atmosphere = atmosphere
            self.target.add_atmosphere(atmosphere=self.atmosphere)

        # Select the channel that this instance is simulating, and assign the
        # other parameters per the correct channel.
        channel = channel.casefold()
        if channel == "visible":
            self.channel = "visible"
            self.detector = lezargus.data.SPECTRE_DETECTOR_VISIBLE
        elif channel == "nearir":
            self.channel = "nearir"
            self.detector = lezargus.data.SPECTRE_DETECTOR_NEARIR
        elif channel == "midir":
            self.channel = "midir"
            self.detector = lezargus.data.SPECTRE_DETECTOR_MIDIR
        else:
            logging.error(
                error_type=logging.InputError,
                message=(
                    f"Channel name input {channel} does not match: visible,"
                    " nearir, midir."
                ),
            )

        # Just making sure the detector is up to date.
        self.detector.recalculate_detector()

        # All done.

    @classmethod
    def from_advanced_parameters(
        cls: type[hint.Self],
        target: hint.TargetSimulator,
        channel: str,
        exposure_time: float,
        coadds: int = 1,
        atmosphere_temperature: float = 275.15,
        atmosphere_pressure: float = 61500,
        atmosphere_ppw: float = 230,
        atmosphere_pwv: float = 0.001,
        atmosphere_seeing: float = 0.8 / 206265,
        zenith_angle: float = 0,
        parallactic_angle: float = 0,
        reference_wavelength: float = 0.550e-6,
        telescope_temperature: float = 275.15,
        transmission_generator: hint.AtmosphereSpectrumGenerator | None = None,
        radiance_generator: hint.AtmosphereSpectrumGenerator | None = None,
    ) -> hint.Self:
        """Initialize the SPECTRE simulator, only using parameter values.

        By default, the initialization of the SPECTRE simulator requires the
        creation of three different inner simulator classes. This convenience
        function does that for the user for two, as long as they provide the
        environmental parameters for the atmosphere and telescope. Note,
        default parameters are for typical conditions where available.

        Parameters
        ----------
        channel : str
            The name of the channel that will be simulated; one of three
            channels: visible, nearir, and midir.
        target : TargetSimulator
            The observed target which we are simulating. The creation of this
            target can be done manually for via other convenience functions.
        exposure_time : float
            The exposure time of the observation integration, in seconds.
        coadds : int, default = 1
            The number of co-adds of the provided exposure time for the
            observation.
        atmosphere_temperature : float, default = 275.15
            The temperature of the intervening atmosphere, in Kelvin.
        atmosphere_pressure : float, default = 61500
            The pressure of the intervening atmosphere, in Pascal.
        atmosphere_ppw : float, default = 230
            The partial pressure of water in the atmosphere, in Pascal.
        atmosphere_pwv : float, default = 0.001
            The precipitable water vapor in the atmosphere, in meters.
        atmosphere_seeing : float, default = 0.8 / 206265
            The seeing of the atmosphere, given as the FWHM of the seeing disk,
            often approximated as a Gaussian distribution, at zenith and at
            the reference wavelength. The units are in radians.
        zenith_angle : float, default = 0
            The zenith angle of the simulated object, at the reference
            wavelength in radians; primarily used to determine airmass.
        parallactic_angle : float, default = 0
            The parallactic angle of the simulated object, in radians; primarily
            used to atmospheric dispersion direction.
        reference_wavelength : float, default = 0.550e-6
            The reference wavelength which defines the seeing and zenith angle
            parameters. Assumed to be in the same units as the provided
            wavelength axis.
        telescope_temperature : float, default = 275.15
            The local temperature of the telescope, usually the temperatures
            of the primary and other mirrors; in Kelvin.
        transmission_generator : AtmosphereSpectrumGenerator, default = None
            The transmission spectrum generator used to generate the
            specific transmission spectra. If None, we default to the built-in
            generators.
        radiance_generator : AtmosphereSpectrumGenerator, default = None
            The transmission spectrum generator used to generate the
            specific transmission spectra. If None, we default to the built-in
            generators.

        Returns
        -------
        spectre_simulator : SpectreSimulator
            The simulator, with the properties provided from the parameters.

        """
        # Creating the three simulator objects.
        # The target.
        using_target = target

        # The atmosphere.
        using_atmosphere = lezargus.simulator.AtmosphereSimulator(
            temperature=atmosphere_temperature,
            pressure=atmosphere_pressure,
            ppw=atmosphere_ppw,
            pwv=atmosphere_pwv,
            seeing=atmosphere_seeing,
            zenith_angle=zenith_angle,
            parallactic_angle=parallactic_angle,
            reference_wavelength=reference_wavelength,
            transmission_generator=transmission_generator,
            radiance_generator=radiance_generator,
        )
        # The telescope.
        using_telescope = lezargus.simulator.IrtfTelescopeSimulator(
            temperature=telescope_temperature,
        )

        # Creating the main simulator class, using the above three component
        # simulators.
        spectre_simulator = cls(
            target=using_target,
            telescope=using_telescope,
            channel=channel,
            exposure_time=exposure_time,
            coadds=coadds,
            atmosphere=using_atmosphere,
        )

        # All done.
        return spectre_simulator

    @staticmethod
    def _calculate_field_view_spatial_sampling(
        spatial_oversample: int,
        location: tuple | str = "center",
    ) -> tuple:
        """Calculate the field of view and spatial sampling values.

        We just separate the computation of these values into this function
        to make it a little cleaner and to repeat less. These values really
        only depend on the spatial oversampling value anyways.

        Parameters
        ----------
        spatial_oversample : int
            The spatial oversampling ratio of the detector which we are using
            to determine the target simulation spatial grid.
        location : tuple | str, default = "center"
            The pixel location of where the target or object should be in the
            spatial field of view. This can also be an instruction.

        Returns
        -------
        field_of_view : tuple
            The field of view parameter for this simulator's target class.
        spatial_shape : tuple
            The spatial shape parameter for this simulator's target class.
        location : str
            The location, this really is just extra fluff and makes changing
            it easy should it ever need to be changed.

        """
        # First, we define the field-of-view and appropriate sampling values
        # to generate our target. These values are based on more fundamental
        # SPECTRE parameters and should not be changed.
        const_spectre_field_of_view_arcsec = 7.2
        const_spectre_plate_scale_arcsec = 0.1

        # It is good to have a buffer to the default field of view to deal
        # with atmospheric refraction and can be changed should the situation
        # require.
        field_of_view_buffer = 1.6

        # Determining the appropriate grid parameters.
        field_of_view_side = (
            const_spectre_field_of_view_arcsec + field_of_view_buffer
        )
        spatial_shape_side = (
            int(field_of_view_side / const_spectre_plate_scale_arcsec)
            * spatial_oversample
        )

        # Assembling the grid parameters. The field of view is in radians.
        spatial_shape = (spatial_shape_side, spatial_shape_side)
        field_of_view = (
            field_of_view_side / 206265,
            field_of_view_side / 206265,
        )
        return field_of_view, spatial_shape, location

    @classmethod
    def from_cube(
        cls: type[hint.Self],
        cube: hint.LezargusCube,
        channel: str,
        exposure_time: float,
        **kwargs: hint.Any,
    ) -> hint.Self:
        """Initialize a SPECTRE simulator via a cube.

        This is a convenience function to create a simulator using a single
        data cube with typical default environmental parameters. The spatial
        resolution of the data cube is the same as the simulation (as the
        target data cube is what defines it).

        Parameters
        ----------
        cube : LezargusCube
            The data cube of a point source object which we are attempting to
            simulate.
        channel : str
            The spectroscopic channel which we are simulating.
        exposure_time : float
            The exposure time of the observation integration, in seconds.
        **kwargs : Any
            Keyword arguments passed to the advanced parameter call.

        Returns
        -------
        spectre_simulator : SpectreSimulator
            The simulator, with the properties provided from the parameters.

        """
        # Assembling the target.
        using_target = lezargus.simulator.TargetSimulator.from_cube(cube=cube)

        spectre_simulator = cls.from_advanced_parameters(
            target=using_target,
            channel=channel,
            exposure_time=exposure_time,
            **kwargs,
        )

        # Assembling everything else.
        return spectre_simulator

    @classmethod
    def from_spectrum(
        cls: type[hint.Self],
        spectrum: hint.LezargusSpectrum,
        channel: str,
        exposure_time: float,
        spatial_oversample: int,
        location: tuple | str = "center",
        **kwargs: hint.Any,
    ) -> hint.Self:
        """Initialize a SPECTRE simulator via a spectrum.

        This is a convenience function to create a simulator using a single
        spectrum with typical default environmental parameters. The spatial
        sampling is determined based on an oversampling ratio of the detector
        pixels.

        Parameters
        ----------
        spectrum : LezargusSpectrum
            The spectra of a point source object which we are attempting to
            simulate.
        channel : str
            The spectroscopic channel which we are simulating.
        exposure_time : float
            The exposure time of the observation integration, in seconds.
        spatial_oversample : int
            The spatial oversampling ratio of the detector which we are using
            to determine the target simulation spatial grid.
        location : tuple or str, default = "center"
            The pixel location of the target/object in the space. It can also
            be a string instruction. See `broadcast_spectrum_to_cube` [[TODO]].
        **kwargs : Any
            Keyword arguments passed to the advanced parameter call.

        Returns
        -------
        spectre_simulator : SpectreSimulator
            The simulator, with the properties provided from the parameters.

        """
        # Calculating the field of view and spatial shape parameters.
        field_of_view, spatial_shape, location = (
            cls._calculate_field_view_spatial_sampling(
                spatial_oversample=spatial_oversample,
                location=location,
            )
        )

        # Assembling the target.
        using_target = lezargus.simulator.TargetSimulator.from_spectrum(
            spectrum=spectrum,
            spatial_grid_shape=spatial_shape,
            spatial_fov_shape=field_of_view,
            location=location,
        )

        spectre_simulator = cls.from_advanced_parameters(
            target=using_target,
            channel=channel,
            exposure_time=exposure_time,
            **kwargs,
        )

        # Assembling everything else.
        return spectre_simulator

    @classmethod
    def from_blackbody(
        cls: type[hint.Self],
        wavelength: hint.NDArray,
        blackbody_temperature: float,
        magnitude: float,
        photometric_filter: (
            hint.PhotometricABFilter | hint.PhotometricVegaFilter
        ),
        spectral_scale: float,
        channel: str,
        exposure_time: float,
        spatial_oversample: int,
        location: tuple | str = "center",
        **kwargs: hint.Any,
    ) -> hint.Self:
        """Initialize a SPECTRE simulator via a blackbody temperature.

        This is a convenience function to create a simulator using a single
        spectrum with typical default environmental parameters. The spatial
        sampling is determined based on an oversampling ratio of the detector
        pixels.

        Parameters
        ----------
        wavelength : ndarray
            The wavelength basis of the simulator; this defines the wavelength
            axis and are its values.
        blackbody_temperature : float
            The blackbody temperature of the object that we are simulating,
            in Kelvin.
        magnitude : float
            The simulated magnitude of the object. The photometric filter
            system this magnitude is in must match the inputted photometric
            filter.
        photometric_filter : PhotometricABFilter or PhotometricVegaFilter
            The photometric filter (system) that the inputted magnitude is in.
        spectral_scale : float
            The spectral scale of the simulated spectra, as a resolution,
            in wavelength separation (in meters) per pixel.
        channel : str
            The spectroscopic channel which we are simulating.
        exposure_time : float
            The exposure time of the observation integration, in seconds.
        spatial_oversample : int
            The spatial oversampling ratio of the detector which we are using
            to determine the target simulation spatial grid.
        location : tuple or str, default = "center"
            The pixel location of the target/object in the space. It can also
            be a string instruction. See `broadcast_spectrum_to_cube` [[TODO]].
        **kwargs : Any
            Keyword arguments passed to the advanced parameter call.

        Returns
        -------
        spectre_simulator : SpectreSimulator
            The simulator, with the properties provided from the parameters.

        """
        # Calculating the field of view and spatial shape parameters.
        field_of_view, spatial_shape, location = (
            cls._calculate_field_view_spatial_sampling(
                spatial_oversample=spatial_oversample,
                location=location,
            )
        )

        # Assembling the target.
        using_target = lezargus.simulator.TargetSimulator.from_blackbody(
            wavelength=wavelength,
            temperature=blackbody_temperature,
            magnitude=magnitude,
            photometric_filter=photometric_filter,
            spatial_grid_shape=spatial_shape,
            spatial_fov_shape=field_of_view,
            spectral_scale=spectral_scale,
            location=location,
        )

        # Assembling everything else.
        return cls.from_advanced_parameters(
            target=using_target,
            channel=channel,
            exposure_time=exposure_time,
            **kwargs,
        )

    def clear_cache(self: hint.Self) -> None:
        """Clear the cache of computed result objects.

        This function clears the cache of computed results, allowing for
        updated values to properly be utilized in future calculations and
        simulations.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        # We first clear the cache of the target itself as well. Though it is
        # not likely needed, it makes things work as expected from the surface.
        self.target.clear_cache()

        # We get all of the names of the cache attributes to then clear.
        cache_prefix = "_cache"
        self_attributes = dir(self)
        cache_attributes = [
            keydex
            for keydex in self_attributes
            if keydex.startswith(cache_prefix)
        ]
        # Removing the cache values by removing their reference and then
        # setting them to None as the default.
        for keydex in cache_attributes:
            setattr(self, keydex, None)
        # All done.

    def _convert_to_photon(
        self: hint.Self,
        container: hint.LezargusContainerArithmetic,
    ) -> hint.LezargusContainerArithmetic:
        """Convert Lezargus spectral flux density to photon flux density.

        The core implementation can be found in
        py:mod:`lezargus.simulator.target._convert_to_photon`.

        Parameters
        ----------
        container : LezargusContainerArithmetic
            The container we are converting, or more accurately, a subclass
            of the container.

        Returns
        -------
        photon_container : LezargusContainerArithmetic
            The converted container as a photon flux instead of an energy flux.
            However, please note that the units may change in unexpected ways.

        """
        photon_container = self.target._convert_to_photon(  # noqa: SLF001 # pylint: disable=W0212
            container=container,
        )
        return photon_container

    def add_target_artificial_spectral_lines(
        self: hint.Self,
        line_wavelengths: hint.NDArray,
        line_amplitude_ratio: hint.NDArray,
        line_sigma: hint.NDArray | None = None,
        line_equivalent_width: hint.NDArray | None = None,
    ) -> None:
        """Add artificial emission or absorption lines to the target spectrum.

        Sometimes it is useful to add Gaussian emission or absorption lines to
        the spectrum. This is a convenience function to add artificial
        spectral lines to an already defined target (blackbody or spectrum
        only). We modify the spectrum in-place.

        This function wraps and exposes
        `lezargus.simulator.TargetSimulator.add_target_artificial_spectral_lines()`
        to the main simulator class. For the most part, the parameters
        provided to this function are passed to it. See that function for
        more information.

        Parameters
        ----------
        line_wavelengths : NDArray
            List of central wavelengths of the emission lines. Units are
            the same as the target spectrum wavelength (typically meters).
        line_amplitude_ratio : NDArray
            List of peak amplitude to continuum ratios of the emission lines.
            If the amplitude is negative, an absorption line is made.
        line_sigma : NDArray, default = None
            List of the (Gaussian) sigma width of the emission lines. Units are
            the same as the target spectrum wavelength (typically meters).
            Exclusive with `line_equivalent_width`.
        line_equivalent_width : NDArray, default = None
            List of the equivalent width values of the emission lines. Units
            are the same as the target spectrum wavelength (typically meters).
            The amplitude parameter distinguishes absorption and emission, a
            negative EW is absolute valued. Exclusive with `line_sigma`.


        Returns
        -------
        None

        """
        # We are mostly just calling to the inner target function which
        # does the actual work.

        # The new target, with the lines, is purely derived from the old
        # target.
        new_target = copy.deepcopy(self.target)
        new_target.clear_cache()

        # If the target does not have a target spectrum class, that means it
        # was created by means other than a blackbody or spectrum. The
        # addition of artificial spectral lines are a little beyond this now.
        if not isinstance(
            new_target.target_spectrum,
            lezargus.library.container.LezargusSpectrum,
        ):
            logging.error(
                error_type=logging.WrongOrderError,
                message=(
                    "No target spectrum, spectral lines cannot be added to"
                    " simulators defined by cubes."
                ),
            )

        # Adding the emission or absorption lines.
        new_target.add_target_artificial_spectral_lines(
            line_wavelengths=line_wavelengths,
            line_amplitude_ratio=line_amplitude_ratio,
            line_sigma=line_sigma,
            line_equivalent_width=line_equivalent_width,
        )

        # As we are changing the target, all caches are void.
        self.clear_cache()

        # Replacing the current target with the new target.
        self.target = new_target

        # All done.

    def change_nondestructive_reads(self: hint.Self, ndr_count: int) -> None:
        """Change the NDR count.

        We change the number of NDRs the detector uses. We also perform some
        checks to make sure that the NDR count is physically possible. That is,
        the integration time is long enough for enough NDRs. See the
        documentation for more information.

        Parameters
        ----------
        ndr_count : int
            The number of NDRs which is desired.

        Returns
        -------
        None

        """
        # Maybe it will be okay?
        using_ndr_count = ndr_count

        # By definition, the visible channel NDR must equal 1 as it can only
        # destructively read.
        if self.channel == "visible" and ndr_count != 1:
            logging.error(
                error_type=logging.InputError,
                message=(
                    "Visible CCD NDR must equal 1 as it destructively reads,"
                    f" it is {ndr_count}."
                ),
            )
            using_ndr_count = 1

        # For both the near infrared and the mid infrared, the NDRs max at
        # 32, and have a minimum of 1.
        ndr_minimum = 1
        ndr_maximum = 32
        if self.channel in {"nearir", "midir"}:
            if ndr_count < ndr_minimum:
                logging.error(
                    error_type=logging.InputError,
                    message=(
                        f"Infrared {self.channel} channel NDR must be at least"
                        f" {ndr_minimum}, it is {ndr_count}"
                    ),
                )
                using_ndr_count = ndr_minimum
            elif ndr_count > ndr_maximum:
                logging.error(
                    error_type=logging.InputError,
                    message=(
                        f"Infrared {self.channel} channel NDR must be no more"
                        f" than {ndr_maximum}, it is {ndr_count}"
                    ),
                )
                using_ndr_count = ndr_maximum

        # We need to make sure that the number of NDRs can fix within the
        # current exposure time based on the overheads.
        ndr_overhead = self.detector.nondestructive_read_overhead
        exposure_time = self.exposure_time
        if ndr_overhead * ndr_count > exposure_time:
            logging.error(
                error_type=logging.InputError,
                message=(
                    f"Too many NDRs {ndr_count} for exposure time"
                    f" {exposure_time} provided overhead of {ndr_overhead}."
                ),
            )
            # Computing the maximum number of NDR which could fit in the first
            # place.
            exptime_ndr_max = int(exposure_time // ndr_overhead)
            logging.warning(
                warning_type=logging.AlgorithmWarning,
                message=(
                    f"Using {exptime_ndr_max} NDRs, the maximum which could fit"
                    f" within the {exposure_time} exposure time."
                ),
            )
            using_ndr_count = exptime_ndr_max

        # Finally, replacing it with the provided NDR count.
        logging.info(
            message=(
                f"Changing {self.channel} detector NDR count to"
                f" {using_ndr_count}."
            ),
        )
        self.detector.nondestructive_reads = using_ndr_count
        # All done.

    @property
    def at_target_spectrum(self: hint.Self) -> hint.LezargusSpectrum | None:
        """Exposing the target's `at_target_spectrum` instance.

        See
        py:meth:`lezargus.simulator.target.TargetSimulator.at_target_spectrum()`.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        return self.target.at_target_spectrum

    @property
    def at_target(self: hint.Self) -> hint.LezargusCube:
        """Exposing the target's `at_target` instance.

        See py:meth:`lezargus.simulator.target.TargetSimulator.at_target()`.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        return self.target.at_target

    @property
    def at_target_photon(self: hint.Self) -> hint.LezargusCube:
        """Exposing the target's `at_target_photon` instance.

        See
        py:meth:`lezargus.simulator.target.TargetSimulator.at_target_photon()`.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        return self.target.at_target_photon

    @property
    def at_transmission(self: hint.Self) -> hint.LezargusCube:
        """Exposing the target's `at_transmission` instance.

        See
        py:meth:`lezargus.simulator.target.TargetSimulator.at_transmission()`.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        return self.target.at_transmission

    @property
    def at_radiance(self: hint.Self) -> hint.LezargusCube:
        """Exposing the target's `at_radiance` instance.

        See py:meth:`lezargus.simulator.target.TargetSimulator.at_radiance()`.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        return self.target.at_radiance

    @property
    def at_seeing(self: hint.Self) -> hint.LezargusCube:
        """Exposing the target's `at_seeing` instance.

        See py:meth:`lezargus.simulator.target.TargetSimulator.at_seeing()`.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        return self.target.at_seeing

    @property
    def at_refraction(self: hint.Self) -> hint.LezargusCube:
        """Exposing the target's `at_refraction` instance.

        See py:meth:`lezargus.simulator.target.TargetSimulator.at_refraction()`.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        return self.target.at_refraction

    @property
    def at_observed(self: hint.Self) -> hint.LezargusCube:
        """Exposing the target's `at_observed` instance.

        See py:meth:`lezargus.simulator.target.TargetSimulator.at_observed()`.

        Parameters
        ----------
        None

        Returns
        -------
        None

        """
        return self.target.at_observed

    @property
    def at_telescope(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after telescope area integration.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the area of the telescope.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_observed

        # Multiplying by the area of the telescope.
        telescope_area = self.telescope.telescope_area
        telescope_area_unit = lezargus.library.conversion.parse_astropy_unit(
            unit_input="m^2",
        )
        # Multiplying by the area, and adapting the unit.
        current_state = previous_state * telescope_area
        current_state.data_unit = previous_state.data_unit * telescope_area_unit

        return current_state

    @property
    def at_primary_reflectivity(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after primary mirror reflectivity.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the primary mirror reflectivity.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_telescope

        # We need to obtain the reflectivity.
        primary_reflectivity = self.telescope.primary_reflectivity_spectrum(
            wavelength=previous_state.wavelength,
        )
        # And, broadcasting the reflectivity spectra to allow us to apply it
        # to the previous state.
        broadcast_shape = previous_state.data.shape
        primary_reflectivity_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=primary_reflectivity,
                shape=broadcast_shape,
                location="full",
            )
        )
        current_state = previous_state * primary_reflectivity_broadcast

        return current_state

    @property
    def at_primary_emission(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after primary mirror emission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the primary mirror emission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_primary_reflectivity

        # We need to obtain the emission.
        solid_angle = previous_state.pixel_scale**2
        primary_emission = self.telescope.primary_emission_spectrum(
            wavelength=previous_state.wavelength,
            solid_angle=solid_angle,
        )
        # We want this emission in photon counting form.
        primary_photon_emission = self._convert_to_photon(
            container=primary_emission,
        )

        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        broadcast_shape = previous_state.data.shape
        primary_photon_emission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=primary_photon_emission,
                shape=broadcast_shape,
                location="full",
            )
        )
        # The integrated primary emission spectrum is calculated as the entire
        # area, and we assume that each pixel has an equal contribution.
        n_pixels = np.prod(broadcast_shape)
        n_pixels = 1
        primary_photon_emission_pixel = (
            primary_photon_emission_broadcast / n_pixels
        )

        current_state = previous_state + primary_photon_emission_pixel

        return current_state

    @property
    def at_secondary_reflectivity(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after secondary mirror reflectivity.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the secondary mirror reflectivity.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_primary_emission

        # We need to obtain the reflectivity.
        secondary_reflectivity = self.telescope.secondary_reflectivity_spectrum(
            wavelength=previous_state.wavelength,
        )
        # And, broadcasting the reflectivity spectra to allow us to apply it
        # to the previous state.
        broadcast_shape = previous_state.data.shape
        secondary_reflectivity_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=secondary_reflectivity,
                shape=broadcast_shape,
                location="full",
            )
        )
        current_state = previous_state * secondary_reflectivity_broadcast

        return current_state

    @property
    def at_secondary_emission(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after secondary mirror emission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the secondary mirror emission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_secondary_reflectivity

        # We need to obtain the emission.
        solid_angle = previous_state.pixel_scale**2
        secondary_emission = self.telescope.secondary_emission_spectrum(
            wavelength=previous_state.wavelength,
            solid_angle=solid_angle,
        )
        # We want this emission in photon counting form.
        secondary_photon_emission = self._convert_to_photon(
            container=secondary_emission,
        )

        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        broadcast_shape = previous_state.data.shape
        secondary_photon_emission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=secondary_photon_emission,
                shape=broadcast_shape,
                location="full",
            )
        )
        # The integrated secondary emission spectrum is calculated as the
        # entire area, and we assume that each pixel has an equal contribution.
        n_pixels = np.prod(broadcast_shape)
        n_pixels = 1
        secondary_photon_emission_pixel = (
            secondary_photon_emission_broadcast / n_pixels
        )

        current_state = previous_state + secondary_photon_emission_pixel

        return current_state

    @property
    def at_calibration_apparatus(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after the calibration lamp apparatus.

        The calibration apparatus comprises of the arc and flat lamps of the
        instrument. If a normal object is being simulated/observed, then
        the data is passed through. Otherwise, the simulation emulates
        the calibration lamp in the field of view.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the secondary mirror emission.

        """
        # Both the arc lamp and the flat lamp cannot physically be in the
        # light path at the same time.
        if self.arc_lamp_in and self.flat_lamp_in:
            logging.error(
                error_type=logging.WrongOrderError,
                message=(
                    f"Arc lamp mode: {self.arc_lamp_in}; flat lamp mode:"
                    f" {self.flat_lamp_in}. Both lamps cannot be in at the same"
                    " time."
                ),
            )
        # If neither are inside, then we just do a pass through.
        if not (self.arc_lamp_in or self.flat_lamp_in):
            # No cached value, we calculate it from the previous state.
            previous_state = self.at_secondary_emission
            return previous_state

        # In order to define the arc and flat lamps in a self-consistent
        # way, we base some parameters on the defined target for
        # the simulation.
        # We do not want to calculate things we do not need.
        reference_state = self.at_target

        # Then, we calculate the arc or flat lamp.
        # Both are simulated using a specific spectrum of uniform spatial
        # distribution.
        # ... The arc lamp.
        if self.arc_lamp_in:
            # Pulling the right of the three arc lamps.
            logging.error(
                error_type=logging.ToDoError,
                message=(
                    "Simulated arc lamps are broken into 3 channels; but there"
                    " is only one arc lamp. A full spectrum one should be"
                    " used."
                ),
            )
            raw_arclamp_spectrum = None
            if self.channel == "visible":
                raw_arclamp_spectrum = (
                    lezargus.data.SPECTRE_ARCLAMP_SIMULATION_VISIBLE
                )
            elif self.channel == "nearir":
                raw_arclamp_spectrum = (
                    lezargus.data.SPECTRE_ARCLAMP_SIMULATION_NEARIR
                )
            elif self.channel == "midir":
                raw_arclamp_spectrum = (
                    lezargus.data.SPECTRE_ARCLAMP_SIMULATION_MIDIR
                )
            else:
                logging.error(
                    error_type=logging.InputError,
                    message=(
                        f"SPECTRE channel {self.channel} is not as expected."
                    ),
                )
            # Ensuring SI to same unit compatability.
            raw_arclamp_spectrum_si = raw_arclamp_spectrum.to_unit(
                data_unit="W m^-1",
                wavelength_unit=reference_state.wavelength_unit,
            )
            # Need to rebase to the reference wavelength.
            arclamp_spectrum = raw_arclamp_spectrum_si.interpolate_spectrum(
                wavelength=reference_state.wavelength,
                extrapolate=False,
                interpolation_method=lezargus.library.interpolate.FluxConserve1DInterpolate,
            )
            # Issue 66: replace NaN with 0 as is causes trouble at the
            #           slice extraction step. Eventually we don't
            #           want any NaNs in the arc spectrum, but this
            #           avoids issues of there are .
            f = arclamp_spectrum.data
            isnan = np.isnan(f)
            index = np.where(isnan)
            arclamp_spectrum.data[index] = 0
            if len(index[0]) > 0:
                logging.error(
                    error_type=logging.ToDoError,
                    message=(
                        f"Arc spectrum SPECTRE channel {self.channel} has NaNs."
                        " Please fix?"
                    ),
                )
            # Parsing the arc lamp spectrum from previous known data upwards.
            calibration_spectrum = lezargus.library.container.LezargusSpectrum(
                wavelength=arclamp_spectrum.wavelength,
                data=arclamp_spectrum.data,
                uncertainty=None,
                wavelength_unit=arclamp_spectrum.wavelength_unit,
                data_unit=arclamp_spectrum.data_unit,
                spectral_scale=reference_state.spectral_scale,
                pixel_scale=reference_state.pixel_scale,
                slice_scale=reference_state.slice_scale,
                mask=None,
                flags=None,
                header=reference_state.header,
            )
        # ... The flat lamp.
        elif self.flat_lamp_in:
            # The lamp is just a simple blackbody; but we need to integrate it.
            lamp_temperature = 3000
            solid_angle = np.pi
            lamp_area = 1e-20
            blackbody_function = lezargus.library.wrapper.blackbody_function(
                temperature=lamp_temperature,
            )
            blackbody_wavelength = reference_state.wavelength
            blackbody_flux = blackbody_function(blackbody_wavelength)
            blackbody_flux_unit = "W m^-2 m^-1 sr^-1"
            # And integrating over the lamp itself.
            flatlamp_wavelength = blackbody_wavelength
            flatlamp_wavelength_unit = reference_state.wavelength_unit
            flatlamp_flux = blackbody_flux * solid_angle * lamp_area
            flatlamp_flux_units = blackbody_flux_unit + " sr " + " m^2 "
            # Parsing the lamp spectrum from previous known data upwards.
            flatlamp_spectrum = lezargus.library.container.LezargusSpectrum(
                wavelength=flatlamp_wavelength,
                data=flatlamp_flux,
                uncertainty=None,
                wavelength_unit=flatlamp_wavelength_unit,
                data_unit=flatlamp_flux_units,
                spectral_scale=reference_state.spectral_scale,
                pixel_scale=reference_state.pixel_scale,
                slice_scale=reference_state.slice_scale,
                mask=None,
                flags=None,
                header=reference_state.header,
            )
            calibration_spectrum = flatlamp_spectrum
        else:
            calibration_spectrum = None
            logging.critical(
                critical_type=logging.LogicFlowError,
                message=(
                    "Neither calibrations are in; the pass through should have"
                    " already happened."
                ),
            )

        # With the needed spectrum, we can just spatially broadcast it.
        calibration_cube = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=calibration_spectrum,
                shape=reference_state.data.shape,
                location="full",
                fill_value=0,
                fill_uncertainty=0,
            )
        )

        # Our spectrums are in energy units while at this stage we are already
        # dealing with photon units. It is easiest to go to the
        # previous unit system then convert to photons.
        calibration_photon_cube = self._convert_to_photon(
            container=calibration_cube,
        )

        # The new lamp state is ready.
        current_state = calibration_photon_cube
        return current_state

    @property
    def at_window_transmission(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after entrance window transmission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the secondary mirror emission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_calibration_apparatus

        # We get the window transmission spectrum.
        window_transmission = lezargus.data.SPECTRE_EFFICIENCY_WINDOW
        window_transmission_spectrum = window_transmission.interpolate_spectrum(
            wavelength=previous_state.wavelength,
            interpolation_method=lezargus.library.interpolate.Spline1DInterpolate,
        )
        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        broadcast_shape = previous_state.data.shape
        window_transmission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=window_transmission_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )
        current_state = previous_state * window_transmission_broadcast

        return current_state

    @property
    def at_window_emission(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after entrance window emission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the entrance window emission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_window_transmission

        # We need to obtain the window emission. The basic parameters which
        # are needed.
        window_temperature = 273
        science_beam_diameter = 0.025
        # Temporary fix, correct for the fact the window is closer to focal
        # plane; use ratio of primary/window distances
        solid_angle = previous_state.pixel_scale**2 * (16.369 / 0.363) ** 2
        common_wavelength = previous_state.wavelength
        # We assume a blackbody emission function.
        window_blackbody = lezargus.library.wrapper.blackbody_function(
            temperature=window_temperature,
        )
        window_blackbody_radiance = window_blackbody(common_wavelength)

        # The blackbody is modulated by...
        # ...the window's own transmission,
        window_transmission = lezargus.data.SPECTRE_EFFICIENCY_WINDOW
        window_transmission_data, __, __, __ = window_transmission.interpolate(
            wavelength=common_wavelength,
            extrapolate=False,
        )
        emission_efficiency = 1 - window_transmission_data
        # ...the area of the window, more specifically, the area of the science
        # beam,
        window_area = (np.pi / 4) * science_beam_diameter**2
        # ...and the integrating solid angle. Though, this is custom provided.
        solid_angle = float(solid_angle)

        # Performing the "integration" of the blackbody.
        window_emission = (emission_efficiency * window_blackbody_radiance) * (
            window_area * solid_angle
        )

        # We want this emission in photon counting form. As we multiplied by
        # the science beam's area, we need to reflect that in the units. We
        # are explict here for the sake of clarity; the inner code handles it
        # upon the conversion to photons.
        window_emission_spectrum = lezargus.library.container.LezargusSpectrum(
            wavelength=common_wavelength,
            data=window_emission,
            uncertainty=0,
            wavelength_unit=previous_state.wavelength_unit,
            data_unit="W m^-2 m^-1 m^2",
        )
        window_photon_emission = self._convert_to_photon(
            container=window_emission_spectrum,
        )

        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        broadcast_shape = previous_state.data.shape
        window_photon_emission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=window_photon_emission,
                shape=broadcast_shape,
                location="full",
            )
        )
        # The integrated window emission spectrum is calculated as the
        # entire area, and we assume that each pixel has an equal contribution.
        n_pixels = np.prod(broadcast_shape)
        n_pixels = 1
        window_photon_emission_pixel = (
            window_photon_emission_broadcast / n_pixels
        )

        current_state = previous_state + window_photon_emission_pixel

        return current_state

    @property
    def at_window_ghost(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after the entrance window ghost.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the entrance window ghost.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_window_emission

        # Skipping for now.
        logging.error(
            error_type=logging.ToDoError,
            message="SPECTRE Window ghost to be done.",
        )
        current_state = previous_state

        return current_state

    @property
    def at_foreoptics(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after fore-optics.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the fore-optics.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_window_ghost

        # We get the transmission (or reflectivity) spectra for the collimator
        # and camera mirrors of the fore-optics.
        collimator_transmission = lezargus.data.SPECTRE_EFFICIENCY_COLLIMATOR
        spline_interpolation = lezargus.library.interpolate.Spline1DInterpolate
        collimator_transmission_spectrum = (
            collimator_transmission.interpolate_spectrum(
                wavelength=previous_state.wavelength,
                interpolation_method=spline_interpolation,
            )
        )
        camera_transmission = lezargus.data.SPECTRE_EFFICIENCY_CAMERA
        camera_transmission_spectrum = camera_transmission.interpolate_spectrum(
            wavelength=previous_state.wavelength,
            interpolation_method=spline_interpolation,
        )
        foreoptics_transmission_spectrum = (
            collimator_transmission_spectrum * camera_transmission_spectrum
        )
        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        broadcast_shape = previous_state.data.shape
        foreoptics_transmission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=foreoptics_transmission_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )
        current_state = previous_state * foreoptics_transmission_broadcast

        return current_state

    @property
    def at_ifu_transmission(self: hint.Self) -> hint.LezargusCube:
        """State of simulation after the transmission of the IFU.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the IFU transmission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_foreoptics

        # We get the transmission (or reflectivity) spectra for the image
        # slicer portion of the IFU.
        slicer_transmission = lezargus.data.SPECTRE_EFFICIENCY_IMAGE_SLICER
        slicer_transmission_spectrum = slicer_transmission.interpolate_spectrum(
            wavelength=previous_state.wavelength,
            interpolation_method=lezargus.library.interpolate.Spline1DInterpolate,
        )
        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        broadcast_shape = previous_state.data.shape
        slicer_transmission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=slicer_transmission_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )
        current_state = previous_state * slicer_transmission_broadcast

        return current_state

    @property
    def at_ifu_image_slicer(self: hint.Self) -> tuple[hint.LezargusCube, ...]:
        """State of simulation after the IFU image slicer.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the IFU image slicer.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_ifu_transmission

        # For convenience, we just wrap array slicing so we only need to
        # supply a slice number.
        def image_slice_array(
            array: hint.NDArray,
            slice__: int,
        ) -> hint.NDArray:
            """Slice an image array based on the slice index.

            Parameters
            ----------
            array : NDArray
                The array which we are going to slice, should be the 3D array
                of data, uncertainties, or something similar.
            slice__ : int
                The slice which we are slicing out. We follow the general
                slice numbering convention.

            Returns
            -------
            sliced_array : NDArray
                The sliced portion of the array, sliced for the given slice.

            """
            # Basic information of the current situation.
            fov_arcsec = 7.2
            slice_count = 36
            pixel_scale = previous_state.pixel_scale
            slice_scale = previous_state.slice_scale

            # The field of view ought to be in radians per the SI convention.
            fov_radian = lezargus.library.conversion.convert_units(
                value=fov_arcsec,
                value_unit="arcsec",
                result_unit="radian",
            )

            # We need to make sure there is actually a provided pixel scale
            # and slice scale, else we cannot assume the size of the current
            # array.
            if pixel_scale is None:
                logging.error(
                    error_type=logging.InputError,
                    message="Pixel scale is None, needs to be provided.",
                )
                pixel_scale = np.nan
            if slice_scale is None:
                logging.error(
                    error_type=logging.InputError,
                    message="Slice scale is None, needs to be provided.",
                )
                slice_scale = np.nan
            # We determine the pixel size of the cropped array, given that
            # we are determining the crop based on array slicing.
            # Pixels...
            pixel_modulo, __ = lezargus.library.math.modulo(
                numerator=fov_radian,
                denominator=pixel_scale,
            )
            if not np.isclose(pixel_modulo, 0):
                logging.warning(
                    warning_type=logging.AccuracyWarning,
                    message=(
                        "Non-integer pixel edge length"
                        f" {fov_radian / pixel_scale}, based on pixel scale at"
                        " image slicer stop; overcropping."
                    ),
                )
            max_pixel_dim = int(np.floor(fov_radian / pixel_scale))
            # Slices...
            slice_modulo, __ = lezargus.library.math.modulo(
                numerator=fov_radian,
                denominator=slice_scale,
            )
            if not np.isclose(slice_modulo, 0):
                logging.warning(
                    warning_type=logging.AccuracyWarning,
                    message=(
                        "Non-integer slice edge length"
                        f" {fov_radian / slice_scale}, based on slice scale at"
                        " image slicer stop; overcropping."
                    ),
                )
            max_slice_dim = int(np.floor(fov_radian / slice_scale))

            # We assume the center of the array is the center of the crop.
            crop_array = lezargus.library.transform.crop_3d(
                array=array,
                new_shape=(
                    max_pixel_dim,
                    max_slice_dim,
                    len(previous_state.wavelength),
                ),
                location="center",
            )

            # Now we just slice the array, based on the number of array pixel
            # elements per slice and indexing it.
            crop_modulo, __ = lezargus.library.math.modulo(
                numerator=crop_array.shape[1],
                denominator=slice_count,
            )
            if not np.isclose(crop_modulo, 0):
                logging.warning(
                    warning_type=logging.AccuracyWarning,
                    message=(
                        "Non-integer number of array pixels"
                        f" {crop_array.shape[1] / slice_count} within a single"
                        " slice, underslicing."
                    ),
                )
            pixel_per_slice = int(crop_array.shape[1] / slice_count)

            # Slicing the array based on the slice index.
            sliced_array = crop_array[
                pixel_per_slice * slice__ : pixel_per_slice * (slice__ + 1),
                :,
                :,
            ]
            return sliced_array

        # We create sub-cubes for each of the slices.
        slice_count = 36
        slice_cube_list = []
        for slicedex in range(slice_count):
            # Slicing the important parts of the cube.
            data_slice = image_slice_array(
                array=previous_state.data,
                slice__=slicedex,
            )
            uncertainty_slice = image_slice_array(
                array=previous_state.uncertainty,
                slice__=slicedex,
            )
            mask_slice = image_slice_array(
                array=previous_state.mask,
                slice__=slicedex,
            )
            flag_slice = image_slice_array(
                array=previous_state.flags,
                slice__=slicedex,
            )
            # We copy over all of the other parts of the data that are not
            # sliced.
            wavelength = previous_state.wavelength
            wavelength_unit = previous_state.wavelength_unit
            data_unit = previous_state.data_unit
            spectral_scale = previous_state.spectral_scale
            header = previous_state.header
            # The cropping of the image by the image slicer (acting as the
            # stop) does not change the spatial resolution. However, if
            # the input arrays do not have evenly divisible shapes, this can
            # lead to problematic array shapes and data loss. The image slice
            # array warns about it.
            pixel_scale = previous_state.pixel_scale
            slice_scale = previous_state.slice_scale
            # We construct the new data cube that represents this slice.
            slice_cube = lezargus.library.container.LezargusCube(
                wavelength=wavelength,
                data=data_slice,
                uncertainty=uncertainty_slice,
                wavelength_unit=wavelength_unit,
                data_unit=data_unit,
                spectral_scale=spectral_scale,
                pixel_scale=pixel_scale,
                slice_scale=slice_scale,
                mask=mask_slice,
                flags=flag_slice,
                header=header,
            )
            slice_cube_list.append(slice_cube)

        # All done.
        current_state = tuple(slice_cube_list)
        return current_state

    @property
    def at_ifu_pupil_mirror_transmission(
        self: hint.Self,
    ) -> tuple[hint.LezargusCube, ...]:
        """State of simulation after the IFU pupil mirror transmission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the IFU pupil mirror transmission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_ifu_image_slicer

        # We get the transmission (or reflectivity) spectra pupil mirrors.
        # For now, we assume a single transmission spectra.
        pupil_mirror_transmission = (
            lezargus.data.SPECTRE_EFFICIENCY_PUPIL_MIRROR
        )
        interpolation_method = lezargus.library.interpolate.Spline1DInterpolate
        pupil_mirror_transmission_spectrum = (
            pupil_mirror_transmission.interpolate_spectrum(
                wavelength=previous_state[0].wavelength,
                interpolation_method=interpolation_method,
            )
        )
        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        # The previous state is a tuple of the slice cubes, we just need one
        # for the sake of defining the shape of the broadcast.
        broadcast_shape = previous_state[0].data.shape
        pupil_mirror_transmission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=pupil_mirror_transmission_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )

        # We then apply the transmission function to each of the slices.
        new_state = list(previous_state)
        for index, slicedex in enumerate(previous_state):
            new_state[index] = slicedex * pupil_mirror_transmission_broadcast

        # All done.
        current_state = tuple(new_state)
        return current_state

    @property
    def at_ifu_diffraction(self: hint.Self) -> tuple[hint.LezargusCube, ...]:
        """State of simulation after the IFU image slicer diffraction.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the IFU image slicer diffraction.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_ifu_pupil_mirror_transmission

        # Skipping for now.
        logging.error(
            error_type=logging.ToDoError,
            message="SPECTRE IFU image slicer diffraction needs to be done.",
        )
        current_state = previous_state

        return current_state

    @property
    def at_dichroic(self: hint.Self) -> tuple[hint.LezargusCube, ...]:
        """State of simulation after the channel dichroic transmission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the channel dichroic transmission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_ifu_diffraction

        # We get the transmission (or reflectivity) spectra of the channel
        # dichroic, which of course depends on the channel.
        if self.channel == "visible":
            dichroic_transmission = (
                lezargus.data.SPECTRE_EFFICIENCY_DICHROIC_VISIBLE
            )
        elif self.channel == "nearir":
            dichroic_transmission = (
                lezargus.data.SPECTRE_EFFICIENCY_DICHROIC_NEARIR
            )
        elif self.channel == "midir":
            dichroic_transmission = (
                lezargus.data.SPECTRE_EFFICIENCY_DICHROIC_MIDIR
            )
        else:
            dichroic_transmission = None
            logging.error(
                error_type=logging.DevelopmentError,
                message=(
                    f"Channel name is {self.channel}, which is not a supported"
                    " channel."
                ),
            )
        # Interpolating it to the wavelength grid.
        interpolation_method = lezargus.library.interpolate.Spline1DInterpolate
        dichroic_transmission_spectrum = (
            dichroic_transmission.interpolate_spectrum(
                wavelength=previous_state[0].wavelength,
                interpolation_method=interpolation_method,
            )
        )
        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        # The previous state is a tuple of the slice cubes, we just need one
        # for the sake of defining the shape of the broadcast.
        broadcast_shape = previous_state[0].data.shape
        dichroic_transmission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=dichroic_transmission_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )

        # We then apply the transmission function to each of the slices.
        new_state = list(previous_state)
        for index, slicedex in enumerate(previous_state):
            new_state[index] = slicedex * dichroic_transmission_broadcast

        # All done.
        current_state = tuple(new_state)
        return current_state

    @property
    def at_relay_mirrors(self: hint.Self) -> tuple[hint.LezargusCube, ...]:
        """State of simulation after the channel relay mirrors transmission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the channel relay mirrors transmission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_dichroic

        # We get the transmission (or reflectivity) spectra of the channel
        # dichroic, which of course depends on the channel.
        if self.channel == "visible":
            relay_transmission = lezargus.data.SPECTRE_EFFICIENCY_RELAY_VISIBLE
        elif self.channel == "nearir":
            relay_transmission = lezargus.data.SPECTRE_EFFICIENCY_RELAY_NEARIR
        elif self.channel == "midir":
            relay_transmission = lezargus.data.SPECTRE_EFFICIENCY_RELAY_MIDIR
        else:
            relay_transmission = None
            logging.error(
                error_type=logging.DevelopmentError,
                message=(
                    f"Channel name is {self.channel}, which is not a supported"
                    " channel."
                ),
            )
        # There are three relay mirrors. The transmission curve for all three
        # are the same.
        trirelay_transmission = relay_transmission**3
        # Interpolating it to the wavelength grid.
        interpolation_method = lezargus.library.interpolate.Spline1DInterpolate
        trirelay_transmission_spectrum = (
            trirelay_transmission.interpolate_spectrum(
                wavelength=previous_state[0].wavelength,
                interpolation_method=interpolation_method,
            )
        )

        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        # The previous state is a tuple of the slice cubes, we just need one
        # for the sake of defining the shape of the broadcast.
        broadcast_shape = previous_state[0].data.shape
        trirelay_transmission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=trirelay_transmission_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )

        # We then apply the transmission function to each of the slices.
        new_state = list(previous_state)
        for index, slicedex in enumerate(previous_state):
            new_state[index] = slicedex * trirelay_transmission_broadcast

        # All done.
        current_state = tuple(new_state)
        return current_state

    @property
    def at_prisms_transmission(
        self: hint.Self,
    ) -> tuple[hint.LezargusCube, ...]:
        """State of simulation after the channel prisms transmission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the prisms transmission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_relay_mirrors

        # We get the transmission (or reflectivity) spectra of the channel
        # prisms. They are sometimes different materials.
        if self.channel == "visible":
            bk7_1_transmission = lezargus.data.SPECTRE_EFFICIENCY_PRISM_BK7_1
            bk7_2_transmission = lezargus.data.SPECTRE_EFFICIENCY_PRISM_BK7_2
            # We need to re
            prism_transmission = bk7_1_transmission * bk7_2_transmission
        elif self.channel == "nearir":
            silica_transmission = lezargus.data.SPECTRE_EFFICIENCY_PRISM_SILICA
            znse_transmission = lezargus.data.SPECTRE_EFFICIENCY_PRISM_ZNSE
            prism_transmission = silica_transmission * znse_transmission
        elif self.channel == "midir":
            corning_transmission = (
                lezargus.data.SPECTRE_EFFICIENCY_PRISM_CORNING
            )
            prism_transmission = corning_transmission
        else:
            prism_transmission = None
            logging.error(
                error_type=logging.DevelopmentError,
                message=(
                    f"Channel name is {self.channel}, which is not a supported"
                    " channel."
                ),
            )
        # The prisms are in double pass, so the transmission function is
        # applied twice.
        double_prism_transmission = prism_transmission**2
        interpolation_method = lezargus.library.interpolate.Spline1DInterpolate

        # Interpolating it to the wavelength grid.
        double_prism_transmission_spectrum = (
            double_prism_transmission.interpolate_spectrum(
                wavelength=previous_state[0].wavelength,
                interpolation_method=interpolation_method,
            )
        )

        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        # The previous state is a tuple of the slice cubes, we just need one
        # for the sake of defining the shape of the broadcast.
        broadcast_shape = previous_state[0].data.shape
        double_prism_transmission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=double_prism_transmission_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )

        # We then apply the transmission function to each of the slices.
        new_state = list(previous_state)
        for index, slicedex in enumerate(previous_state):
            new_state[index] = slicedex * double_prism_transmission_broadcast

        # All done.
        current_state = tuple(new_state)
        return current_state

    @property
    def at_fold_mirror(self: hint.Self) -> tuple[hint.LezargusCube, ...]:
        """State of simulation after the channel fold mirror transmission.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the channel fold mirror transmission.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_prisms_transmission

        # We get the transmission (or reflectivity) spectra of the channel
        # fold mirror, which of course depends on the channel.
        if self.channel == "visible":
            fold_transmission = lezargus.data.SPECTRE_EFFICIENCY_FOLD_VISIBLE
        elif self.channel == "nearir":
            fold_transmission = lezargus.data.SPECTRE_EFFICIENCY_FOLD_NEARIR
        elif self.channel == "midir":
            fold_transmission = lezargus.data.SPECTRE_EFFICIENCY_FOLD_MIDIR
        else:
            fold_transmission = None
            logging.error(
                error_type=logging.DevelopmentError,
                message=(
                    f"Channel name is {self.channel}, which is not a supported"
                    " channel."
                ),
            )

        # Interpolating it to the wavelength grid.
        fold_transmission_spectrum = fold_transmission.interpolate_spectrum(
            wavelength=previous_state[0].wavelength,
            interpolation_method=lezargus.library.interpolate.Spline1DInterpolate,
        )

        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        # The previous state is a tuple of the slice cubes, we just need one
        # for the sake of defining the shape of the broadcast.
        broadcast_shape = previous_state[0].data.shape
        fold_transmission_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=fold_transmission_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )

        # We then apply the transmission function to each of the slices.
        new_state = list(previous_state)
        for index, slicedex in enumerate(previous_state):
            new_state[index] = slicedex * fold_transmission_broadcast

        # All done.
        current_state = tuple(new_state)
        return current_state

    @property
    def at_detector_quantum_efficiency(
        self: hint.Self,
    ) -> tuple[hint.LezargusCube, ...]:
        """State of simulation after the detector quantum efficiency.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusCube
            The state of the simulation after applying the effects of
            the detector quantum efficiency.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_fold_mirror

        # We get the quantum efficiency profile of the channel's detector,
        # as based on the detector. Compiling it into a single spectrum, so
        # that we may broadcast it out.
        efficiency_wavelength = previous_state[0].wavelength
        detector_efficiency_spectrum = self.detector.efficiency_spectrum(
            wavelength=efficiency_wavelength,
            spectral_scale=previous_state[0].spectral_scale,
        )

        # And, broadcasting the emission spectra to allow us to apply it
        # to the previous state.
        # The previous state is a tuple of the slice cubes, we just need one
        # for the sake of defining the shape of the broadcast.
        broadcast_shape = previous_state[0].data.shape
        detector_efficiency_broadcast = (
            lezargus.library.container.functionality.broadcast_spectrum_to_cube(
                input_spectrum=detector_efficiency_spectrum,
                shape=broadcast_shape,
                location="full",
            )
        )

        # We then apply the transmission function to each of the slices.
        new_state = list(previous_state)
        for index, slicedex in enumerate(previous_state):
            new_state[index] = slicedex * detector_efficiency_broadcast

        # All done.
        current_state = tuple(new_state)
        return current_state

    @property
    def at_spectral_dispersion(self: hint.Self) -> hint.LezargusImage:
        """State of simulation after modeling spectral dispersion on detector.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after applying the effects of
            spectral dispersion onto the detector.

        """
        # The default parameters of the advanced function is considered the
        # "default" of the simulation.
        current_state = self.at_advanced_spectral_dispersion()
        return current_state

    def at_advanced_spectral_dispersion(  # noqa: PLR0915 # pylint: disable=too-many-statements
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after modeling spectral dispersion on detector.

        This is the advanced function and allow for more customization of the
        simulation of spectral dispersion. The standard spectral dispersion
        function calls this function, with the standard mode being the
        provided defaults here. We cache the results to ensure that a
        call to the base property provides the advanced computation, should
        it exist.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after applying the effects of
            spectral dispersion onto the detector.

        """
        # We use a cached value if there exists one.
        if self._cache_spectral_dispersion is not None and self.use_cache:
            return self._cache_spectral_dispersion

        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_quantum_efficiency

        # We need to apply all of the slice images to the same detector image.
        # However, it must have the same dimensions of the channel's detector
        # and we assume they are square.
        detector_size = int(self.detector.detector_shape[0])

        # We need to determine the binning factor. We bin the data after
        # it has been dispersed, simulating pixels. We assume all pixel scales
        # of the slices are the same.
        expected_pixel_scale = 0.1 / 206265
        actual_pixel_scale = previous_state[0].pixel_scale
        if actual_pixel_scale is None:
            logging.critical(
                critical_type=logging.DevelopmentError,
                message=(
                    "Simulated images need a pixel scale, this one does not."
                ),
            )
            # Dummy values.
            actual_pixel_scale = np.nan
            bin_factor_modulo = np.nan
        else:
            bin_factor_modulo, __ = lezargus.library.math.modulo(
                numerator=expected_pixel_scale,
                denominator=actual_pixel_scale,
            )
        if not np.isclose(bin_factor_modulo, 0):
            logging.warning(
                warning_type=logging.AccuracyWarning,
                message=(
                    "Binning factor is non-integer due to mismatch in"
                    " detector shapes."
                ),
            )
        bin_factor = int(expected_pixel_scale / actual_pixel_scale)

        # The detector image. We scale it up based on the binning factor
        # to match the current slices, we bin it down later.
        detector_shape = (
            detector_size * bin_factor,
            detector_size * bin_factor,
        )

        # We seperate the slice transformation functions to something a little
        # seperate because it is a little cleaner.
        # But, these functions really don't need to be outside anywhere else
        # so it is fine to define them here and borrow some variables.
        def __disperse_slice_to_detector(
            slice_cube: hint.LezargusCube,
            slice__: int,
        ) -> hint.NDArray:
            """Compute a slice dispersion onto a full detector.

            This method is a method used in the calculation of spectral
            dispersion. We break it out of the main function for ease. This
            function an entire slice individually and seperately from all of
            the slices, and so this computation can be paralleized to some
            degree.

            To simulate the dispersion of the slice on the detector, we find
            where a monochromatic image of the slice would be on the detector
            and add it to the rest. We go over all of the wavelengths.

            Parameters
            ----------
            slice_cube : LezargusCube
                The slice object which we are dispersing over the detector
                space.
            slice__ : int
                The slice index (or number) which we are computing for.

            Returns
            -------
            dispersed_slice_detector : NDArray
                The dispersed slice data as an array. Higher functions should
                utilize this data and properly pack it into its output.

            """
            # The output arrays are large, it is faster to work with arrays in
            # place so we define the output.
            dispersed_slice_detector = np.zeros(detector_shape)

            # Each wavelength slice of the cubes is integrated over their
            # wavelength spread. We compute it here and extend it for the
            # last wavelength point.
            slice_wavelength = np.asarray(slice_cube.wavelength)
            wavelength_delta = slice_wavelength[1:] - slice_wavelength[:-1]
            wavelength_delta = np.append(wavelength_delta, wavelength_delta[-1])

            # We need to determine where each of the monochromatic slices end up
            # in the detector array; simulating dispersion.
            spectre_disperser = lezargus.data.SPECTRE_DISPERSION
            new_bottom_left = spectre_disperser.get_slice_dispersion_pixel(
                channel=self.channel,
                slice_=slice__,
                location="bottom_left",
                wavelength=slice_wavelength,
            )
            new_bottom_right = spectre_disperser.get_slice_dispersion_pixel(
                channel=self.channel,
                slice_=slice__,
                location="bottom_right",
                wavelength=slice_wavelength,
            )
            new_top_left = spectre_disperser.get_slice_dispersion_pixel(
                channel=self.channel,
                slice_=slice__,
                location="top_left",
                wavelength=slice_wavelength,
            )
            new_top_right = spectre_disperser.get_slice_dispersion_pixel(
                channel=self.channel,
                slice_=slice__,
                location="top_right",
                wavelength=slice_wavelength,
            )
            # We structure the new coordinates in a way that makes the
            # main wavelength loop look a little better.
            new_coordinates_list = [
                [bl_dex, br_dex, tl_dex, tr_dex]
                for (bl_dex, br_dex, tl_dex, tr_dex) in zip(
                    new_bottom_left,
                    new_bottom_right,
                    new_top_left,
                    new_top_right,
                    strict=True,
                )
            ]

            # Going over every single wavelength, we need to put it on the
            # detector.
            for index, (wdeldex, coorddex) in enumerate(
                zip(wavelength_delta, new_coordinates_list, strict=False),
            ):
                # We also need to integrate the photon flux over the
                # wavelength range of the "monochromatic" image.
                datadex = slice_cube.data[:, :, index]
                integrated_data = datadex * wdeldex

                # We need to adapt the coordinates to the increased binning
                # scale of the current simualted data.
                new_scaled_coordinates = np.array(coorddex) * bin_factor

                # Now we compute the dispersed data.
                dispersed_slice_detector = __translate_slice_to_detector(
                    slice_array=integrated_data,
                    dispersive_corners=new_scaled_coordinates,
                    detector_shape=detector_shape,
                    detector_data=dispersed_slice_detector,
                )

            # All done.
            return dispersed_slice_detector

        def __translate_slice_to_detector(
            slice_array: hint.NDArray,
            dispersive_corners: hint.NDArray,
            detector_shape: tuple,
            detector_data: hint.NDArray | None = None,
        ) -> hint.NDArray:
            """Translate slice on the detector via quick an affine transform.

            This function does the leg-work of computing an affine
            transformation to emulate the spectral dispersion of mono-chromatic
            slice images. However, default transformations take a while so we
            short cut it by doing a smaller transform on a smaller array and
            putting the smaller array in the right place to emulate the
            full affine transform.

            Moreover, we find that the sheer act of addition is a bit of a
            bottleneck. So, we only add over the regions which the slice
            is actually being applied to, which, by definition, is also
            the same smaller array region for the affine transform.

            Parameters
            ----------
            slice_array : NDArray
                The mono-chromatic slice array data.
            dispersive_corners : NDArray
                The corner locations of where the slice should end up on the
                detector array to properly simulate its dispersion.
            detector_shape : tuple
                The shape of the detector that we are applying the slices to.
                If `detector_data` is provided, this parameter is ignored in
                favor of its shape.
            detector_data : NDArray, default = None
                The current detector data. When the monochromatic slice is
                added to the detector, we only add to the portion that matters
                but to do that, we need the previous data as well which this
                is. If None, we default to an all-zeros detector data based
                on the provided shape.

            Returns
            -------
            current_detector_data : NDArray
                The current data of the detector with the transformation
                applied.

            """
            # We are either working on a previous detector or a fresh detector.
            # The transformed slice data will be put applied based
            # on the provided detector shape or the actual previous detector
            # data, emulating the translation by placing it in the right
            # location.
            if detector_data is not None:
                current_detector_data = detector_data
                detector_shape = detector_data.shape
            else:
                current_detector_data = np.zeros(detector_shape)

            # Sightly pad out the slice array. We need the small extra padding
            # for the non-integer part of the translation.
            pad_width = 5
            padded_slice = np.pad(
                slice_array,
                pad_width=pad_width,
                mode="constant",
                constant_values=0,
            )

            # The location of the corners of the slice in this new padded array
            # needs to be determined. We can assume their locations based on the
            # pad.
            slice_height, slice_width = slice_array.shape
            padded_height, padded_width = padded_slice.shape
            # Determining the edge values makes the corners easier to define.
            # Assuming an origin point of 0,0.
            base_bottom_edge = 0 + pad_width
            base_top_edge = base_bottom_edge + slice_height
            base_left_edge = 0 + pad_width
            base_right_edge = base_left_edge + slice_width
            # And then defining the corners from there.
            base_bottom_left = (base_left_edge, base_bottom_edge)
            base_bottom_right = (base_right_edge, base_bottom_edge)
            base_top_left = (base_left_edge, base_top_edge)
            base_top_right = (base_right_edge, base_top_edge)
            base_corners = np.array(
                [
                    base_bottom_left,
                    base_bottom_right,
                    base_top_left,
                    base_top_right,
                ],
            )

            # The affine transformation calculaton with the two sets of points.
            affine_transform_matrix = (
                lezargus.library.transform.calculate_affine_matrix(
                    in_points=base_corners,
                    out_points=dispersive_corners,
                )
            )

            # To speed up the transformations, we break up the transformation
            # into one large translation (which will be manually done via
            # indexing)...
            x_shift = int(np.floor(affine_transform_matrix[0, 2]))
            y_shift = int(np.floor(affine_transform_matrix[1, 2]))
            # ...and the leftover affine transformation with a translation
            # reduction based on the aformentioned large translation.
            reduced_transform_matrix = np.array(
                affine_transform_matrix,
                copy=True,
            )
            reduced_transform_matrix[0, 2] = (
                affine_transform_matrix[0, 2] - x_shift
            )
            reduced_transform_matrix[1, 2] = (
                affine_transform_matrix[1, 2] - y_shift
            )

            # First, the affine transformation to deal with any higher order
            # transformations and the decimal part of the translation.
            transformed_data = lezargus.library.transform.affine_transform(
                array=padded_slice,
                matrix=reduced_transform_matrix,
                offset=None,
                constant=0,
            )

            # The original location of the array is the origin, so we assign
            # the new coordinates.
            transform_height, transform_width = transformed_data.shape
            transform_bottom_edge = y_shift
            transform_top_edge = transform_bottom_edge + transform_height
            transform_left_edge = x_shift
            transform_right_edge = transform_left_edge + transform_width
            # Adding the data to the detector, simulating the placing of the
            # monochromatic slice on the detector.
            try:
                current_detector_data[
                    transform_bottom_edge:transform_top_edge,
                    transform_left_edge:transform_right_edge,
                ] += transformed_data
            except ValueError:
                # Sometimes there is this error if the slice is off the
                # original detector.
                if (
                    transform_bottom_edge <= 0
                    or detector_shape[0] <= transform_top_edge
                    or transform_left_edge <= 0
                    or detector_shape[1] <= transform_right_edge
                ):
                    # The slice is off the array.
                    # Warning about it.
                    logging.warning(
                        warning_type=logging.AccuracyWarning,
                        message=(
                            "Dispersion for slice ends off the detector, doing"
                            " a full affine transform."
                        ),
                    )
                    # It is best just to compute
                    # the transformation in full.
                    expanded_slice = np.zeros(detector_shape)
                    expanded_slice[0:padded_height, 0:padded_width] = (
                        padded_slice
                    )
                    expanded_transformed_data = (
                        lezargus.library.transform.affine_transform(
                            array=expanded_slice,
                            matrix=affine_transform_matrix,
                            offset=None,
                            constant=0,
                        )
                    )
                    current_detector_data += expanded_transformed_data
                else:
                    # The error is something else...
                    logging.critical(
                        critical_type=logging.UndiscoveredError,
                        message=(
                            "Unknown ValueError for dispersion simulation"
                            " slice translation."
                        ),
                    )

            # All done.
            return current_detector_data

        # We tabulate all of the data here.
        total_detector_data = np.zeros(detector_shape)

        # Going over every single slice, we need to put it on the detector.
        for sliceindex, slicedex in enumerate(previous_state):
            # We compute the dispersion for a given slice.
            dispersed_slice_detector = __disperse_slice_to_detector(
                slice_cube=slicedex,
                slice__=sliceindex + 1,
            )

            # Putting it on the detector.
            total_detector_data += dispersed_slice_detector

        # Finally, we bin the resulting data down to the expected size.
        # Binning the current slice to match the resolution of the
        # detector.
        binned_detector_data = lezargus.library.array.bin_image_array(
            image=total_detector_data,
            x_bin=bin_factor,
            y_bin=bin_factor,
            mode="add",
        )

        # We now just assemble the LezargusImage from the data we have.
        detector_image = lezargus.library.container.LezargusImage(
            data=binned_detector_data,
            uncertainty=0,
            wavelength=None,
            wavelength_unit=None,
            data_unit="photon",
            spectral_scale=None,
            pixel_scale=previous_state[0].pixel_scale * bin_factor,
            slice_scale=previous_state[0].slice_scale * bin_factor,
            mask=None,
            flags=None,
            header=previous_state[0].header,
        )
        current_state = detector_image

        # Saving the result later in the cache.
        if self.use_cache:
            self._cache_spectral_dispersion = current_state

        return current_state

    @property
    def at_detector_exposure_time(self: hint.Self) -> hint.LezargusImage:
        """State of the simulation after exposure time integration.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after accounting for detector
            integration time from the exposure time.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_spectral_dispersion

        # Integrating the observation via time.
        integrated_data, integrated_uncertainty = (
            lezargus.library.math.multiply(
                multiplier=previous_state.data,
                multiplicand=self.exposure_time,
                multiplier_uncertainty=previous_state.uncertainty,
                multiplicand_uncertainty=0,
            )
        )
        # Units.
        integrated_unit = previous_state.data_unit * astropy.units.Unit("s")

        # Rebuilding the image from the new data.
        current_state = copy.deepcopy(previous_state)
        current_state.data = np.asarray(integrated_data)
        current_state.uncertainty = np.asarray(integrated_uncertainty)
        current_state.data_unit = integrated_unit

        # All done.
        return current_state

    @property
    def at_scattered_light(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after modeling scattered light.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after adding scattered light
            interfearence.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_exposure_time

        # We are just skipping it for now.
        logging.error(
            error_type=logging.ToDoError,
            message="Scattered light to be implemented.",
        )
        current_state = previous_state

        # All done.
        return current_state

    @property
    def at_photon_poisson_noise(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after accounting for photon poisson noise.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after adding photon noise.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_scattered_light

        # Generally, it is physically impossible to have less than zero
        # expected photon flux. We set the floor as so, just in case there
        # are some straggling parameters.
        photon_flux = previous_state.data
        minimum_photon_flux = 0
        real_photon_flux = np.where(
            photon_flux >= 0,
            photon_flux,
            minimum_photon_flux,
        )

        # We apply photon poisson statstics on the expected value: integrrated
        # flux values.
        poisson_data = scipy.stats.poisson.rvs(real_photon_flux)
        poisson_uncertainty = previous_state.uncertainty
        # No change needed.
        poisson_unit = previous_state.data_unit

        # Rebuilding the image from the new data.
        current_state = copy.deepcopy(previous_state)
        current_state.data = np.asarray(poisson_data)
        current_state.uncertainty = np.asarray(poisson_uncertainty)
        current_state.data_unit = poisson_unit

        # All done.
        return current_state

    @property
    def at_cosmic_rays(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after accounting for cosmic ray hits.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after adding cosmic ray hits.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_photon_poisson_noise

        # We can generate the cosmic ray map provided by the detector
        # simulation itself. There is no real uncertinity aspect to the
        # cosmic rays themselves, at least, one that matters.
        cosmic_ray_data = self.detector.simulate_cosmic_ray_frame(
            exposure_time=self.exposure_time,
        )
        cosmic_ray_uncertainty = 0

        # Just adding the cosmic ray information to the current state.
        current_state = copy.deepcopy(previous_state)
        current_state.data = previous_state.data + cosmic_ray_data
        current_state.uncertainty = (
            previous_state.uncertainty + cosmic_ray_uncertainty
        )

        # All done.
        return current_state

    @property
    def at_detector_flat_field(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after accounting the detector flat field.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after acconting for detector flat
            field variations.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_cosmic_rays

        # We generate a new flat field from the detector simulation.
        flat_field = self.detector.simulate_full_flat_frame()

        # Applying the flat field.
        flat_data, flat_uncertinity = lezargus.library.math.divide(
            numerator=previous_state.data,
            denominator=flat_field,
            numerator_uncertainty=previous_state.uncertainty,
            denominator_uncertainty=0,
        )

        # Rebuilding the image from the new data.
        current_state = copy.deepcopy(previous_state)
        current_state.data = np.asarray(flat_data)
        current_state.uncertainty = np.asarray(flat_uncertinity)
        current_state.data_unit = previous_state.data_unit

        # All done.
        return current_state

    @property
    def at_detector_bias(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after adding in the detector bias level.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after adding in the detector bias
            level.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_flat_field

        # The detector can generate the bias level for us.
        total_bias_level = self.detector.simulate_bias_frame()

        # Applying the bias.
        bias_data, bias_uncertinity = lezargus.library.math.add(
            augend=previous_state.data,
            addend=total_bias_level,
            augend_uncertainty=previous_state.uncertainty,
            addend_uncertainty=0,
        )

        # Rebuilding the image from the new data.
        current_state = copy.deepcopy(previous_state)
        current_state.data = np.asarray(bias_data)
        current_state.uncertainty = np.asarray(bias_uncertinity)
        current_state.data_unit = previous_state.data_unit

        # All done.
        return current_state

    @property
    def at_detector_dark_current(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after adding in the detector dark current.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after adding in the detector dark
            current

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_bias

        # The dark current can be simulated from the detector's simulation.
        dark_current_rate = self.detector.simulate_dark_current_frame()
        dark_current_data = dark_current_rate * self.exposure_time

        # Applying the dark current.
        dark_data, dark_uncertinity = lezargus.library.math.add(
            augend=previous_state.data,
            addend=dark_current_data,
            augend_uncertainty=previous_state.uncertainty,
            addend_uncertainty=0,
        )

        # Rebuilding the image from the new data.
        current_state = copy.deepcopy(previous_state)
        current_state.data = np.asarray(dark_data)
        current_state.uncertainty = np.asarray(dark_uncertinity)
        current_state.data_unit = previous_state.data_unit

        # All done.
        return current_state

    @property
    def at_detector_linearity(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after the detector linearity functions.

        This function is mostly applying an approximation of the effect,
        see the documentation for more information.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after acounting for the detector
            linearity functions.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_dark_current

        # Detector linearity is approximated by applying the effects of
        # each linearity on each co-add. Though we already combined them
        # together given the dark current and espeically the bias, this is
        # just an approximation.
        # The detector instance itself should have the linearity function.
        linearity = self.detector.linearity_function

        # Calculating the linearity function.
        current_data = self.coadds * linearity(
            previous_state.data / self.coadds,
        )
        current_uncertainty = previous_state.uncertainty

        # Applying the new linearity data.
        current_state = copy.deepcopy(previous_state)
        current_state.data = current_data
        current_state.uncertainty = current_uncertainty

        # All done.
        return current_state

    @property
    def at_detector_hot_dead_pixels(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after the detector hot and dead pixels.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after applying hot and dead pixels.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_linearity

        # We generated the hot and dead pixel maps from the detector instance.
        # It is easier to just pull the application from it.
        hot_pixel_map = self.detector.hot_pixel_map
        dead_pixel_map = self.detector.dead_pixel_map
        # And the values.
        hot_pixel_value = self.detector.hot_pixel_value
        dead_pixel_value = self.detector.dead_pixel_value

        # Applying them.
        current_state = copy.deepcopy(previous_state)
        current_state.data[np.where(hot_pixel_map)] = hot_pixel_value
        current_state.data[np.where(dead_pixel_map)] = dead_pixel_value

        # All done.
        return current_state

    @property
    def at_detector_read_noise(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after the detector read noise.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after acounting for the detector
            read noise.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_hot_dead_pixels

        # Calculating read noise given the co-adds. The NDR factor is already
        # taken care of.
        read_noise = np.zeros_like(previous_state.data)
        for __ in range(self.coadds):
            temp_read_noise = self.detector.simulate_read_noise_frame()
            read_noise = read_noise + temp_read_noise

        # Applying the noise.
        current_state = copy.deepcopy(previous_state)
        current_state.data = previous_state.data + read_noise
        current_state.uncertainty = previous_state.uncertainty

        # All done.
        return current_state

    @property
    def at_detector_gain(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation after accounting the detector gain.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation after acconting for the detetor gain
            factor.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_read_noise

        logging.error(
            error_type=logging.ToDoError,
            message=(
                "Proper ADU and electron unit handling between every system."
            ),
        )

        # We need to determine the detector gain.
        detector_gain_factor = self.detector.detector_gain

        # Applying the gain.
        current_state = previous_state * detector_gain_factor

        # All done.
        return current_state

    @property
    def at_fits_file(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """State of simulation near the read out of the FITS file.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the simulation ready to read out to a FITS file.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_detector_gain

        logging.error(
            error_type=logging.ToDoError,
            message=(
                "Fix up the detector so FITS handling is better, if needed."
            ),
        )

        # All done.
        current_state = previous_state
        return current_state

    @property
    def at_readout(
        self: hint.Self,
    ) -> hint.LezargusImage:
        """The state of the simulation at readout, fully simulated.

        This is mostly a convience function, but it is also done as a final
        caching level if needed.

        Parameters
        ----------
        None

        Returns
        -------
        current_state : LezargusImage
            The state of the finished simulation.

        """
        # No cached value, we calculate it from the previous state.
        previous_state = self.at_fits_file
        # All done.
        current_state = previous_state
        return current_state

    def at_write_disk(
        self: hint.Self,
        filename: str,
        overwrite: bool = False,
    ) -> None:
        """Write out the full state of the simulation, to disk.

        This is mostly a convience function. It takes the final read out of
        the function and allows for it to be read out as a FITS file, as
        typical of an instrument. Nothing is returned as the result is
        wrote to disk.

        Parameters
        ----------
        filename : str
            The FITS filename which we are writing the file out to.
        overwrite : bool
            If the file already exists, we overwrite it. Else, an error will
            be likely be raised.

        Returns
        -------
        None

        """
        lezargus.library.wrapper.do_nothing(filename, overwrite)
        logging.critical(
            critical_type=logging.ToDoError,
            message="Writing to disk is to be done.",
        )
