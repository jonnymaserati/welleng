"""Well survey management, coordinate transforms, and trajectory analysis."""

"""Survey management for directional drilling wellbores.

Provides classes and functions for creating, manipulating, and interpolating
well surveys using minimum curvature calculations, error models, and
coordinate transformations.
"""
# Typing note (issue #133): this module is fully annotated. The code-scoped
# `# type: ignore[...]` comments below suppress residual mypy findings that are
# not annotation errors — Optional attributes/params that are populated at
# runtime (post-__init__/min-curve) and numpy dtype-narrowness on scalar
# reductions. `warn_unused_ignores` is enabled, so each ignore must catch a real
# error. Lines tagged `LATENT BUG` flag genuine pre-existing issues (left as-is,
# out of typing scope) rather than masking them silently.
import copy
import numpy as np
import math
import warnings
from datetime import datetime
from pyproj import CRS, Proj, Transformer
from pyproj.aoi import AreaOfInterest
from pyproj.transformer import TransformerGroup
from pyproj.enums import TransformDirection
from scipy.spatial.transform import Rotation as R

from .version import __version__
from .utils import (
    MinCurve,
    VERTICAL_TOL,
    get_nev,
    get_vec,
    get_angles,
    HLA_to_NEV,
    NEV_to_HLA,
    get_xyz,
    radius_from_dls,
)
from .error import ErrorModel, ERROR_MODELS
from .geomag import GeomagLookupError, lookup_field
from .node import Node
# `from .connector import ...` is deliberately NOT here: connector ->
# sawaryn_analytical -> scipy.optimize, ~200 ms of the ~525 ms to import this
# module, and Connector is used only inside the four helpers below. The
# trajectory maths does not need it. Imported at those call sites instead.
from . import units
from .units import ureg

from typing import TYPE_CHECKING, Any, Optional, Union

if TYPE_CHECKING:  # pragma: no cover - typing only
    # pandas is a CONVENIENCE here: two DataFrame exporters at the end of this
    # module, and nothing in the trajectory maths. Importing it at module level
    # made it a hard dependency of `import welleng.survey` -- and made
    # export_csv's own `except ImportError: "Missing pandas dependency"`
    # unreachable, because the import it guards had already happened above.
    import pandas as pd
from numpy.typing import ArrayLike


AZI_REF = ["true", "magnetic", "grid"]


class SurveyParameters(Proj):
    """Class for calculating survey parameters for input to a Survey Header.

    This is a wrapper of pyproj that tries to simplify the process of getting
    convergence, declination and dip values for a survey header.

    Notes
    -----
    Requires ``pyproj``; the magnetic-field values need internet access (the
    BGS geomagnetic web service, via ``welleng.geomag``).

    For reference, here's some EPSG codes:
    {
        'UTM31_ED50': 'EPSG:23031',
        'UTM31_WGS84': 'EPSG:32631',
        'RD': 'EPSG:28992',
        'ED50-UTM31': 'EPSG:23031',
        'ED50-NEDTM': 'EPSG:23095',  # assume same as ED50-UTM31
        'ETRS89-UTM31': 'EPSG:25831',
        'ED50-UTM32': 'EPSG:23032',
        'ED50-GEOGR': 'EPSG:4230',
        'WGS84-UTM31': 'EPSG:32631'
    }

    References
    ----------
    For more info on transformations between maps, refer to the pyproj project
    [here](https://pypi.org/project/pyproj/).
    """
    def __init__(self, projection: str = "EPSG:23031") -> None:
        """Initiates a SurveyParameters object for conversion of map
        coordinates to WGS84 lat/lon for calculating magnetic field properties.

        Parameters
        ----------
        projection: str (default: "EPSG:23031")
            The EPSG code of the map of interest. The default represents
            ED50/UTM zone 31N.

        References
        ----------
        For codes refer to [EPSG](https://epsg.io).
        """
        self.crs = CRS(projection)
        super().__init__(self.crs)

    def get_factors_from_x_y(
        self, x: float, y: float, altitude: Optional[float] = None,
        date: Optional[str] = None
    ) -> dict:
        """Calculates the survey header parameters for a given map coordinate.

        Parameters
        ----------
        x: float
            The x or East/West coordinate.
        y: float
            The y or North/South coordinate.
        altitude: float (default: None)
            The altitude or z value coordinate in metres above mean sea
            level (negative for below MSL). If none is provided this will
            default to zero (sea level). Converted to km at the BGS
            magnetic-lookup boundary.
        date: str (default: None)
            The date of the survey, used when calculating the magnetic
            parameters. Will default to the current date.

        Returns
        -------
        dict:
            x: float
                The x coordinate.
            y: float
                The y coordinate.
            northing: float
                The Northing (negative values are South).
            easting: float
                The Easting (negative values are West).
            latitude: float
                The WGS84 latitude.
            longitude: float
                The WGS84 longitude.
            convergence: float
                Te grid convergence for the provided coordinates.
            scale_factor: float
                The scale factor for the provided coordinates.
            magnetic_field_intensity: float
                The total field intensity for the provided coordinates and
                time.
            declination: float
                The declination at the provided coordinates and time.
            dip: float
                The dip angle at the provided coordinates and time.
            date:
                The date used for determining the magnetic parameters.

        Examples
        --------
        In the following example, the parameters for Den Haag in The
        Netherlands are looked up with the reference map ED50 UTM Zone 31N.

        >>> import pprint
        >>> from welleng.survey import SurveyParameters
        >>> calculator = SurveyParameters('EPSG:23031')
        >>> survey_parameters = calculator.get_factors_from_x_y(
        ...     x=588319.02, y=5770571.03
        ... )
        >>> pprint(survey_parameters)
        {'convergence': 1.01664403471959,
        'date': '2023-12-16',
        'declination': 2.213,
        'dip': -67.199,
        'easting': 588319.02,
        'latitude': 52.077583926214494,
        'longitude': 4.288694821453205,
        'magnetic_field_intensity': 49381,
        'northing': 5770571.03,
        'scale_factor': 0.9996957469340414,
        'srs': 'EPSG:23031',
        'x': 588319.02,
        'y': 5770571.03}
        """
        longitude, latitude = self(x, y, inverse=True)
        result = self.get_factors(longitude, latitude)

        date = (
            datetime.today().strftime('%Y-%m-%d') if date is None
            else date
        )
        try:
            result_magnetic = lookup_field(
                latitude=latitude, longitude=longitude,
                altitude=0 if altitude is None else altitude,
                date=date
            )
        except GeomagLookupError as exc:
            warnings.warn(
                f"Magnetic-field lookup failed ({exc}); declination, dip and "
                "field intensity set to None (no connection to the BGS service?)."
            )
            result_magnetic = None

        data = dict(
            x=x,
            y=y,
            northing=y,
            easting=x,
            latitude=latitude,
            longitude=longitude,
            convergence=result.meridian_convergence,
            scale_factor=result.meridional_scale,
            magnetic_field_intensity=(
                None if result_magnetic is None
                else result_magnetic.get('field-value').get('total-intensity').get('value')
            ),
            declination=(
                None if result_magnetic is None
                else result_magnetic.get('field-value').get('declination').get('value')
            ),
            # dip positive-DOWN (ISCWSA/BGS convention; the service reports
            # 'deg (down)' units already, so the value passes straight through)
            dip=(
                None if result_magnetic is None
                else result_magnetic.get('field-value').get('inclination').get('value')
            ),
            date=date,
            srs=self.crs.srs
        )

        return data

    def transform_coordinates(
        self, coords: ArrayLike, to_projection: str,
        altitude: Optional[float] = None,
        area_of_interest: Optional[Any] = None,
        **kwargs: Any
    ) -> ArrayLike:
        """Transforms coordinates from instance's projection to another
        projection.

        Parameters
        ----------
        coords: arraylike
            A list of decimal coordinates to transform from the instance
            projection to the specified projection system. Can be 2D or 3D in
            (x, y, z) format, where x is East/West and y is North/South.
        to_projection: str
            The EPSG code of the desired coordinates.
        area_of_interest: pyproj AreaOfInterest, or (west, south, east, north)
            in degrees, optional
            Where the coordinates are, for choosing the operation. ``None``
            uses the extent of ``coords`` themselves.

        Returns
        -------
        result: ArrayLike
            An array of transformed coordinates in the desired projection.

        Raises
        ------
        ValueError
            If no operation of stated accuracy is valid where the coordinates
            are, directly or through WGS 84. PROJ's remaining fallback is a
            "ballpark" datum shift, which can leave the coordinates unchanged
            (ED50 to ETRS89, about 130 m in the Netherlands) while appearing
            to succeed.

        Notes
        -----
        Of the operations valid where the coordinates are, the most accurate
        with a stated accuracy is used; if none is valid directly, the route
        through WGS 84 is used, each leg chosen the same way. The operation --
        its name (both legs for a route), stated accuracy (m, summed over the
        legs), and whether every direct candidate was usable
        (``best_available`` is False when one needs a transformation grid
        that is not installed) -- is recorded on :attr:`last_operation`.

        Examples
        --------
        Convert the coordinates of Den Haag from ED50-UTM31 to WGS84-UTM31:

        >>> from welleng.survey import SurveyParameters
        >>> calculator = SurveyParameters('EPSG:23031')
        >>> result = calculator.transform_coordinates(
        ...     coords=[(588319.02, 5770571.03)], to_projection='EPSG:32631'
        ... )
        >>> print(result)  # doctest: +SKIP
        [[ 588226.55871189 5770360.93971979]]
        >>> calculator.last_operation["name"]  # doctest: +SKIP
        'Inverse of UTM zone 31N + ED50 to WGS 84 (18) + UTM zone 31N'

        The operation is the most accurate one (stated accuracy) whose area of
        use contains the coordinates.

        To place a well head given as geographic latitude/longitude -- e.g. an
        EDM ``geo_latitude`` / ``geo_longitude`` -- into a map's projection
        (say, the ED50 UTM31N frame a set of horizons use), start from the
        matching *geographic* CRS. **Coordinate order follows the source CRS's
        own axis order:** a geographic CRS such as ED50 (EPSG:4230) is
        ``(latitude, longitude)``, not ``(lon, lat)``:

        >>> geo = SurveyParameters('EPSG:4230')  # ED50 geographic
        >>> geo.transform_coordinates(
        ...     coords=[(58.4417, 1.8875)], to_projection='EPSG:23031'
        ... )  # doctest: +SKIP
        array([[ 435051.34, 6478573.19]])

        Use the coordinates' own datum as the source CRS (ED50 geographic here,
        not WGS84) so no spurious datum shift is introduced. Do NOT feed an
        EDM's ``geo_offset_east`` / ``geo_offset_north`` here when they are in a
        different map system than the target (as on Volve) -- go via the
        geographic lat/long instead.
        """
        _coords = np.array(coords)
        pts = (_coords if len(_coords.shape) > 1
               else _coords.reshape((1, -1)))[:, :2]
        # the points in the source datum's geographic lon/lat (a conversion,
        # exact), to keep only the operations valid where they are. The input
        # is in the source CRS's own axis order; always_xy wants east first.
        xy = pts.T.astype(float)
        if self.crs.axis_info and self.crs.axis_info[0].direction.lower() in (
                "north", "south"):
            xy = xy[::-1]
        lon, lat = Transformer.from_crs(
            self.crs, self.crs.geodetic_crs, always_xy=True
        ).transform(*xy)
        lon, lat = np.atleast_1d(lon), np.atleast_1d(lat)
        if area_of_interest is None:
            # the points' own extent: the candidates PROJ lists then include
            # the routes valid there (e.g. via WGS 84), not only direct ones
            area_of_interest = AreaOfInterest(
                float(lon.min()), float(lat.min()),
                float(lon.max()), float(lat.max()))
        elif not isinstance(area_of_interest, AreaOfInterest):
            area_of_interest = AreaOfInterest(*area_of_interest)
        def _covers(tr) -> bool:
            a = tr.area_of_use
            return a is None or bool(
                np.all((lon >= a.west) & (lon <= a.east)
                       & (lat >= a.south) & (lat <= a.north)))

        def _best(src, dst):
            """Of the operations src -> dst valid where the points are, the
            most accurate with a STATED accuracy (a pure conversion states 0;
            PROJ's "ballpark" datum shift states none, -1, and can leave the
            coordinates unchanged). ``(transformer or None, group)``."""
            group = TransformerGroup(src, dst,
                                     area_of_interest=area_of_interest)
            known = [tr for tr in group.transformers
                     if _covers(tr) and tr.accuracy is not None
                     and tr.accuracy >= 0]
            return (min(known, key=lambda tr: tr.accuracy) if known
                    else None), group

        target = CRS(to_projection)
        direct, group = _best(self.crs, target)
        steps = [direct] if direct is not None else None
        if steps is None:
            # no direct operation is valid there: try the route through
            # WGS 84, whose legs PROJ does not list as one candidate
            wgs84 = CRS("EPSG:4326")
            first, g1 = _best(self.crs, wgs84)
            second, g2 = _best(wgs84, target)
            if first is not None and second is not None:
                steps = [first, second]
            else:
                missing = [op.name for g in (group, g1, g2)
                           for op in g.unavailable_operations]
                raise ValueError(
                    f"no operation of stated accuracy from "
                    f"{self.crs.to_string()} to {to_projection} is valid "
                    "where these coordinates are, directly or through "
                    "WGS 84; PROJ's remaining fallback can return them "
                    "unchanged."
                    + (f" Operations needing transformation grids that are "
                       f"not installed: {'; '.join(dict.fromkeys(missing))}."
                       if missing else ""))
        self.last_operation = {
            "name": " + ".join(tr.description for tr in steps),
            "accuracy_m": float(sum(tr.accuracy for tr in steps)),
            "best_available": group.best_available,
        }
        result = (_coords.tolist() if len(_coords.shape) > 1
                  else _coords.reshape((1, -1)).tolist())
        for tr in steps:
            result = list(tr.itransform(
                result, direction=TransformDirection('FORWARD'), **kwargs))

        return np.array(result)


def _mag_model_label(result: dict, requested_model: str) -> str:
    """A human-readable provenance label for a geomagnetic lookup result.

    The offline model returns ``model_name`` + ``source`` (e.g. ``WMM2025`` +
    ``local-wmm``); the BGS payload carries neither cleanly, so fall back to the
    requested model name tagged ``bgs``.
    """
    name = result.get('model_name')
    source = result.get('source')
    if name and source:
        return f"{name} ({source})"
    return f"{requested_model} (bgs)"


class SurveyHeader:
    """Metadata for a well survey including location, magnetic field, and reference systems.

    Stores the geographic position, magnetic field parameters (total field,
    dip, declination), convergence, azimuth reference system, and unit
    conventions needed to interpret and process directional survey data.

    ``mag_source`` tracks the provenance of each geomagnetic reference value
    (``'user'`` / ``'lookup'`` / ``'default'``); magnetic error models refuse
    ``'default'`` (see ``ErrorModel``). Assigning ``b_total``, ``dip`` or
    ``declination`` — at construction or any time after — marks that field
    ``'user'``.

    ``mag_model`` records WHICH source a ``'lookup'`` came from (e.g.
    ``'WMM2025 (local-wmm)'`` for the bundled offline model, or the BGS model
    when the web service was used); ``None`` when no lookup happened.

    .. note::
       **A looked-up value is MODEL-derived, not a field measurement.** The WMM
       (whether evaluated offline from the bundled coefficients or via BGS — the
       two agree to < 0.001 nT, so ``'local-wmm'`` is *not* less accurate than
       the service) carries the model's physical uncertainty — of order ~0.5° in
       declination at typical latitudes. For survey work needing better than the
       standard geomagnetic-reference error, supply an in-field-referenced (IFR /
       BGGM / high-resolution) value directly (which marks the field ``'user'``);
       do not treat a WMM lookup as a measured reference. ``mag_model`` is there
       so a consumer can see the value's origin.
    """

    #: geomagnetic reference fields whose provenance is tracked
    _MAG_FIELDS = ('b_total', 'dip', 'declination')

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in self._MAG_FIELDS:
            # copy-on-write: shallow header copies share the dict; never
            # mutate it in place or the copy's provenance leaks to the source
            src = dict(self.__dict__.get('mag_source', {}))
            src[name] = 'default' if value is None else 'user'
            self.__dict__['mag_source'] = src

    def __init__(
        self,
        name: Optional[str] = None,
        longitude: Optional[float] = None,
        latitude: Optional[float] = None,
        altitude: Optional[float] = None,
        survey_date: Optional[str] = None,
        G: float = 9.80665,
        b_total: Optional[float] = None,
        earth_rate: float = 0.26251614,
        dip: Optional[float] = None,
        declination: Optional[float] = None,
        convergence: Optional[float] = None,
        azi_reference: str = "true",
        vertical_inc_limit: float = 0.0001,
        xcl_representation: str = "nev_direct",
        dp_basis: str = "balanced_tangent",
        tie_on: Optional[bool] = None,
        first_station_allowance: Optional[Union[bool, str]] = None,
        iscwsa_definition: str = "5.13",
        deg: bool = True,
        depth_unit: str = 'meters',
        surface_unit: str = 'meters',
        mag_defaults: dict = {
            'b_total': 50_000.,
            'dip': 70.,
            'declination': 0.,
        },
        vertical_section_azimuth: float = 0,
        grid_scale_factor: float = 1.0
        # **kwargs
    ) -> None:
        """A class for storing header information about a well.

        Parameters
        ----------
        name: string (default: None)
            The assigned name of the well bore.
        longitude: float (default: None)
            The longitude of the surface location of the well. If left
            default (None) then it will be assigned to Grenwich, the
            undisputed center of the universe.
        latitude: float (default: None)
            The latitude of the surface location of the well. If left
            default (None) then it will be assigned to Grenwich, the
            undisputed center of the universe.
        altitude: float (default: None)
            The altitude of the surface location in METRES above mean sea
            level (negative for below MSL, e.g. a subsea wellhead). If left
            default (None) then it will be assigned to 0. Converted to km at
            the BGS magnetic-lookup boundary.
        survey_date: YYYY-mm-dd (default: None)
            The date on which the survey data was recorded. If left
            default then the current date is assigned.
        G: float (default: 9.80665)
            The gravitational field strength in m/s^2.
        b_total: float (default: None)
            The total magnetic field strength in nT. If left default, the
            value is looked up from the BGS geomagnetic web service
            (``welleng.geomag``) using the longitude, latitude, altitude
            and survey_date properties — a real latitude/longitude must be
            provided for the result to count as a valid reference (see
            ``mag_source``).
        earth_rate: float (default: 0.26251614)
            The rate of rotation of the earth in radians per hour
            (7.292115e-5 rad/s, ISCWSA Error Model Definition Rev 5.13 s4.3).
        noise_reduction_factor: float (default: 1.0)
            A fiddle factor for random gyro noise.
        dip: float (default: None)
            The dip (inclination) of the magnetic field relative to the
            earth's horizontal. If left default, the value is looked up
            from the BGS geomagnetic web service (``welleng.geomag``). The
            unit (deg or rad) is determined by the deg property.
        declination: float (default: None)
            The angle between true north and magnetic north at the well
            location. If left default, the value is looked up from the
            BGS geomagnetic web service (``welleng.geomag``).
        convergence: float (default: 0)
            The angle of convergence between the projection meridian and
            the line from true north through the location of the well.
        azi_reference: string (default: 'true')
            The reference system the INPUT azimuths are given in -- "true",
            "magnetic" or "grid". This is the input frame, NOT the engine's
            internal geometry frame: positions are always computed in grid (the
            canonical frame), converting the input via convergence/declination.
            A magnetic MWD survey MUST set "magnetic" so declination is applied
            (and its magnetic error terms are framed correctly); the default
            "true" assumes true-north input. Note that survey
            calculations are performed in the "grid" reference and
            converted to and from the other systems.
        vertical_inc_limit: float (default 0.0001)
            For survey inclination angles less than the vertical_inc_limit
            (in degrees), calculations are approximated to avoid
            singularities and errors.
        tie_on: bool or None (default: None)
            Whether the first survey station is tied on to a prior surveyed
            section (its attitude/depth uncertainty carried in externally) as
            opposed to being the well's own root/slot (fresh uncertainty seeded
            there). Governs the ISCWSA surface tie-on (§4.7.1.1 slot-attitude
            allowance) and the station-0 depth-reference seed in the error
            model.

            ``None`` (default) infers the role from the measured depth --
            ``md[0] == 0`` is a surface root, ``md[0] != 0`` a tie-on. This
            default reproduces the conventional/tool-vendor covariances (a
            definitive survey that starts below the datum carries ~zero
            uncertainty at its first station), and is the recommended setting
            for reproducing a reference covariance.

            Set ``False`` to force a root at a non-zero first depth. The intent
            is a SUBSEA well, whose slot is the wellhead on the seabed at
            ``md != 0`` (the datum is the RKB/MSL at surface): the depth-inferred
            default would mis-classify that root as a tie-on and seed no
            first-station uncertainty. Setting ``tie_on=False`` re-engages the
            slot-attitude allowance and station-0 depth seed at the wellhead.

            NOTE -- PLACEHOLDER FOR FUTURE WORK. The ``False`` path is a
            first-order stand-in, not a validated subsea root-uncertainty model:
            it re-uses the surface-root seed (slot-attitude allowance +
            station-0 depth reference) at the first station. A proper subsea
            model (the wellhead position/attitude uncertainty and how it should
            propagate, validated against field/tool-vendor covariances) is not
            yet implemented -- treat ``tie_on=False`` as opt-in, deliberately
            more conservative than the reference default, pending that work.
            Leave it ``None`` to match a reference covariance exactly.
        first_station_allowance: bool, "uncorrelated" or None (default: None)
            How the first station's own measured attitude error is carried over
            the first leg. ``True``: the slot allowance (ISCWSA Error Model
            Definition §4.7.1.1) -- the first leg takes the whole of that error
            rather than half, coherently with the later stations of the same
            survey run. In vertical hole the vertical-hole weights give station
            1 the whole first leg (eq. 33 and 34); elsewhere the first station's
            inclination and azimuth weights are doubled (eq. 32).

            ``None`` applies each model's own rule: Rev 5 and later at a surface
            root, not Rev 4. This reproduces ISCWSA's own example calculators;
            for Rev 4 it matches the ISCWSA MWD Rev 4 example spreadsheet at
            every station of the wells of the ISCWSA standard set of well paths
            for evaluating clearance scenarios (r4, May 2017), to 1e-13 m on
            eleven of its twelve wells. ``True`` applies the allowance at the
            first station of any survey, including a tie-on; ``False`` never.

            The covariances listed in that clearance set were generated with
            the allowance applied to Rev 4 and the surface position exact:
            ``first_station_allowance=True`` with ``tie_on=True``, each
            well's grid convergence at its own slot (ED50 / UTM zone 31N, as
            the set states it), and azimuth 0 at the vertical stations in place
            of the azimuth the set states there, reproduces them within 0.15 mm on eleven of its
            twelve wells, and its separation factors within 0.002 wherever they
            are below 10.

            ``"uncorrelated"``: a tie-on station surveyed by another run, such
            as a sidetrack's kick-off on its parent. The first station's own
            attitude error over half a first leg, evaluated through each error
            source's weights at its attitude and without the depth terms, is
            added uncorrelated with the survey's errors at every later station
            (``ErrorModel.errors.cov_NEV_tie``; over the first half-leg the
            interior covariance takes it in proportion). This is ISCWSA common
            practice: the tie-on uncertainty "simply added to downhole survey
            uncertainty", its correlation "invariably uncorrelated" (Current
            Common Practice in Collision Avoidance Calculations, 2017, §2.8).
            With ``tie_on=True`` it reproduces the clearance set's sidetrack
            (offset 10) within 0.3 mm laterally and 1.5 mm along hole; high side
            differs by up to 3.9 mm in the build below the kick-off, under 0.2 mm
            on the hold; that difference is not yet attributed.
        iscwsa_definition: str (default: "5.13")
            The revision of the ISCWSA Error Model Definition whose formulas are
            applied: "5.13" (the current revision) or "5.03". Between them the
            only change in a formula is the misalignment damping term M of
            XYM3E/XYM4E (Definition s5.1.2 eq. 39): from Rev 5.12 it applies only
            where the station interval lies between 0.1 m and the tool model's
            minimum course length, and is 1 otherwise; in Rev 5.03 it applies at
            every interval. Corrections of misprints between the revisions are not
            reproduced. The error model records the revision it applied and
            whether it is superseded (``ErrorModel.iscwsa_definition``,
            ``ErrorModel.iscwsa_definition_superseded``).
        deg: bool (default: True)
            Indicates whether the survey angles are measured in degrees
            (True) or radians (False).
        depth_unit: string (default: "meters")
            The unit of depth for the survey data, either "meters" or
            "feet".
        surface_unit: string (default: "feet")
            The unit of distance for the survey data, either "meters" or
            "feet".
        vertical_section_azimuth: float (default: 0.0)
            The azimuth along which to determine the vertical section data
            for the well trajectory.
        grid_scale_factor: float (default: 1.0)
            Scale factor applied during when determining the grid coordinates
            from the provided survey data.
        """
        if latitude is not None:
            assert 90 >= latitude >= -90, "latitude out of bounds"
        if longitude is not None:
            assert 180 >= longitude >= -180, "longitude out of bounds"
        assert azi_reference in AZI_REF

        self._validate_date(survey_date)
        self.name = name
        # A geomag lookup at the fallback location is as fictitious as the
        # package default values — the provenance tracking below treats it so.
        self._location_defaulted = latitude is None or longitude is None
        self.latitude = latitude if latitude is not None else 51.4934
        self.longitude = longitude if longitude is not None else 0.0098
        self.altitude = altitude if altitude is not None else 0.
        self._get_date(survey_date)
        self.b_total = b_total
        self.earth_rate = earth_rate
        self.dip = dip
        # NOT 0.0-by-default. Grid convergence ROTATES EVERY AZIMUTH in the
        # survey, and zero is a real and common assumption -- which is exactly
        # why it must not be the silent one. `None` means NOT ESTABLISHED;
        # `convergence_assumed` records which it was, so a consumer can tell a
        # well surveyed on the central meridian from one where nobody looked.
        # SurveyParameters.get_factors_from_x_y already returns the true value
        # for a projection and coordinates.
        self.convergence_assumed = convergence is None
        self.convergence = 0.0 if convergence is None else convergence
        self.declination = declination
        self.vertical_inc_limit = vertical_inc_limit
        self.xcl_representation = xcl_representation
        self.dp_basis = dp_basis
        self.tie_on = tie_on
        if first_station_allowance not in (None, True, False, "uncorrelated"):
            raise ValueError(
                "first_station_allowance is None, True, False or 'uncorrelated'"
            )
        self.first_station_allowance = first_station_allowance
        from .errors.tool_errors import ISCWSA_DEFINITIONS
        if iscwsa_definition not in ISCWSA_DEFINITIONS:
            raise ValueError(
                "iscwsa_definition is one of "
                + ", ".join(repr(r) for r in ISCWSA_DEFINITIONS)
            )
        self.iscwsa_definition = iscwsa_definition
        self.grid_scale_factor = grid_scale_factor
        # Global datum (georeferencing truth lives on the header). Survey resolves
        # these from its data/args and writes them here; the position transform
        # reads them. Default is the origin.
        self.start_nev = np.array([0.0, 0.0, 0.0])
        self.start_xyz = np.array([0.0, 0.0, 0.0])

        self.depth_unit = get_unit(depth_unit)
        self.surface_unit = get_unit(surface_unit)
        self.G = G
        self.azi_reference = azi_reference
        self.vertical_section_azimuth = vertical_section_azimuth

        self.mag_defaults = mag_defaults
        self.mag_model: Optional[str] = None
        self._get_mag_data(deg)

    def osdu_azi_reference(self) -> Optional[str]:
        """``azi_reference`` as an OSDU ``AzimuthReferenceType`` code.

        ``"true"`` / ``"grid"`` / ``"magnetic"`` map to ``TrueNorth`` /
        ``GridNorth`` / ``MagneticNorth``.

        Note the published list carries a **provenance axis welleng does not
        model**: ``AssumedGridNorth`` and ``InferredMagneticNorth`` say the
        reference was not stated in the source, and ``CompassNorth`` is a raw
        needle reading rather than a corrected azimuth. A header that was
        assumed rather than read cannot be expressed here, and should carry the
        assumed/inferred code explicitly instead.
        """
        from .osdu_ref import resolve            # lazy: keeps import light
        return resolve("AzimuthReferenceType", self.azi_reference)

    def osdu_magnetic_model(self) -> Optional[str]:
        """``mag_model`` as an OSDU ``GeoMagneticModel`` code, or ``None``.

        The stored label is a provenance string (``"WMM2025 (local-wmm)"``),
        not a code, so this strips the source tag and looks up what is left.
        ``None`` for WMM2025 today: the published list stops at ``WMM2020`` /
        ``IGRF2020`` / ``HDGM2024`` and has no entry for the current model.
        """
        from .osdu_ref import resolve
        if not self.mag_model:
            return None
        return resolve("GeoMagneticModel", str(self.mag_model).split(" (")[0])

    def _get_mag_data(self, deg: bool) -> None:
        """
        Initiates b_total if provided, else calculates a value.

        Records the provenance of each geomagnetic reference value in
        ``self.mag_source`` (``'user'``, ``'lookup'`` or ``'default'``).
        Magnetic error models require every value to be ``'user'`` or
        ``'lookup'`` — a package default (or a lookup at the defaulted
        location) is not a valid geomagnetic reference for error modelling
        and ``ErrorModel`` raises on it. Assigning ``b_total``/``dip``/
        ``declination`` on the header at any time marks that field ``'user'``
        (see ``__setattr__``).
        """
        lookup_ok = False
        result = {
            'field-value': {
                'total-intensity': {
                    'value': self.mag_defaults.get('b_total')
                },
                'inclination': {
                    'value': self.mag_defaults.get('dip')
                },
                'declination': {
                    'value': self.mag_defaults.get('declination')
                }
            }
        }

        # Look up only when something is missing AND the location is real:
        # user-supplied values make the result unused, and a lookup at the
        # defaulted location is as fictitious as the package defaults — no
        # point paying a network round-trip for either.
        need_lookup = (
            (self.b_total is None or self.dip is None
             or self.declination is None)
            and not self._location_defaulted
        )
        if need_lookup:
            try:
                result = lookup_field(
                    latitude=self.latitude,
                    longitude=self.longitude,
                    altitude=self.altitude,
                    date=self.survey_date
                )
                lookup_ok = True
                self.mag_model = _mag_model_label(result, 'wmm')
            except GeomagLookupError:
                # The default model (WMM) only covers a ~10-year window around
                # the present; historic survey dates 400 on it. IGRF covers
                # historic epochs, so retry there with the SAME date rather
                # than silently substituting today's field.
                try:
                    result = lookup_field(
                        latitude=self.latitude,
                        longitude=self.longitude,
                        altitude=self.altitude,
                        date=self.survey_date,
                        model='igrf'
                    )
                    lookup_ok = True
                    self.mag_model = _mag_model_label(result, 'igrf')
                except GeomagLookupError as exc:
                    warnings.warn(
                        f"Magnetic-field lookup failed for survey_date "
                        f"{self.survey_date} ({exc}); using the header's "
                        "default magnetic parameters (no connection to the "
                        "BGS service, or a date outside the models' range?)."
                    )

        looked_up = 'lookup' if lookup_ok else 'default'
        filled = []

        if self.b_total is None:
            self.b_total = result['field-value']['total-intensity']['value']
            filled.append('b_total')
            # if not deg:
            #     self.b_total = math.radians(self.b_total)
        if self.dip is None:
            # BGS 'inclination' is the magnetic dip, positive DOWN — the same
            # convention the ISCWSA weighting functions (tan(dip), cos(dip))
            # and COMPASS use. It was historically negated here, silently
            # sign-flipping tan(dip) in every axial-interference term for
            # lookup users; proven against the operator-stored covariances
            # in the public Volve dataset (positive-down reproduces them,
            # negated degrades machine-precision matches by orders of
            # magnitude).
            self.dip = result['field-value']['inclination']['value']
            filled.append('dip')
            if not deg:
                self.dip = math.radians(self.dip)
        if self.declination is None:
            self.declination = result['field-value']['declination']['value']
            filled.append('declination')
            if not deg:
                self.declination = math.radians(self.declination)  # type: ignore[arg-type]

        if deg:
            self.dip = math.radians(self.dip)
            self.declination = math.radians(self.declination)  # type: ignore[arg-type]
            self.convergence = math.radians(self.convergence)
            self.vertical_inc_limit = math.radians(
                self.vertical_inc_limit
            )
            self.vertical_section_azimuth = math.radians(
                self.vertical_section_azimuth
            )

        # Stamp provenance LAST — the unit conversions above re-assign the
        # fields, which __setattr__ marks 'user'; lookup-filled fields must
        # end up marked with the lookup's own provenance.
        for field in filled:
            self.mag_source[field] = looked_up

    def _get_date(self, date: Optional[str]) -> None:
        if date is None:
            date = datetime.today().strftime('%Y-%m-%d')
        self.survey_date = date

    def _validate_date(self, date: Optional[str]) -> None:
        if date is None:
            return
        try:
            datetime.strptime(date, '%Y-%m-%d')
        except ValueError:
            raise ValueError("incorrect data format, should be YYYY-MM-DD")


class Survey(MinCurve):
    """Directional well survey with positions, vectors, errors, and trajectory properties.

    Computes wellbore positions via minimum curvature, converts between azimuth
    reference systems (true/magnetic/grid), calculates dogleg severity, toolface,
    build/turn rates, and optionally propagates ISCWSA error model covariances.

    ⚠️ IF ALL YOU WANT IS THE WELLPATH, USE ``welleng.MinCurve`` INSTEAD
    -------------------------------------------------------------------
    ``Survey`` SUBCLASSES :class:`~welleng.utils.MinCurve`: the geometry is the
    base class, and what ``Survey`` adds is a 26-field header. Positions,
    dogleg, TVD, attitude at a depth and arc interpolation are all available
    from ``MinCurve`` alone, with 16 attributes instead of 77.

    ⛔ **The header is not free, and the cost is not speed** (construction is
    only ~1.4x). **Every header field left unset takes a DEFAULT, and several
    of those defaults are ASSERTIONS about the well, not neutral values:**

    ======================  ==========  ====================================
    field                   default     what it asserts
    ======================  ==========  ====================================
    ``latitude``            51.4934     the well is at Greenwich
    ``longitude``           0.0098      "
    ``altitude``            0.0         at sea level
    ``b_total`` / ``dip``   50000 / 70  a geomagnetic field
    ``declination``         0.0         true north == magnetic north
    ``convergence``         0.0         grid north == true north
    ``survey_date``         today       surveyed today
    ======================  ==========  ====================================

    🔴 These are load-bearing, not cosmetic: ``header.latitude`` feeds the gyro
    earth-rate terms (``welleng.errors.tool_errors``) and the ISCWSA
    conformance inputs. A ``Survey`` built for geometry and later handed an
    error model computes its gyro terms at Greenwich, silently, for any well
    that is not in south-east London. ``mag_source`` records provenance for the
    magnetic values; ``latitude``, ``longitude``, ``altitude`` and
    ``survey_date`` carry no such marker.

    ⇒ Reach for ``Survey`` when the header data EXISTS and something needs it:
    error models and uncertainty, azimuth referencing, units, survey
    composition, export. Reach for ``MinCurve`` for a wellpath. Promote with
    :meth:`Survey.from_min_curve` when the extra data turns up -- it handles
    the radians/degrees difference between the two, which silently flattens a
    well if done by hand.

    Attributes
    ----------
    header : SurveyHeader
        Survey metadata including location, datum, and reference information.
    md : ndarray of shape (n,)
        Measured depths along the wellbore.
    inc_deg : ndarray of shape (n,)
        Inclination angles in degrees.
    inc_rad : ndarray of shape (n,)
        Inclination angles in radians.
    azi_grid_deg : ndarray of shape (n,)
        Grid azimuth angles in degrees. A vertical station keeps the azimuth
        stated for it, which its position uncertainty depends on.
    azi_grid_rad : ndarray of shape (n,)
        Grid azimuth angles in radians.
    azi_true_deg : ndarray of shape (n,)
        True north azimuth angles in degrees.
    azi_true_rad : ndarray of shape (n,)
        True north azimuth angles in radians.
    azi_mag_deg : ndarray of shape (n,)
        Magnetic north azimuth angles in degrees.
    azi_mag_rad : ndarray of shape (n,)
        Magnetic north azimuth angles in radians.
    pos_nev : ndarray of shape (n, 3)
        Station positions in North-East-Vertical coordinates.
    pos_xyz : ndarray of shape (n, 3)
        Station positions in X-Y-Z coordinates.
    vec_nev : ndarray of shape (n, 3)
        Unit direction vectors in North-East-Vertical coordinates.
    vec_xyz : ndarray of shape (n, 3)
        Unit direction vectors in X-Y-Z coordinates.
    n : ndarray of shape (n,)
        Northing coordinates of each survey station.
    e : ndarray of shape (n,)
        Easting coordinates of each survey station.
    tvd : ndarray of shape (n,)
        True vertical depth of each survey station.
    x : ndarray of shape (n,)
        X coordinates of each survey station.
    y : ndarray of shape (n,)
        Y coordinates of each survey station.
    z : ndarray of shape (n,)
        Z coordinates (depth) of each survey station.
    dogleg : ndarray of shape (n,)
        Dogleg angles between successive stations in radians.
    dls : ndarray of shape (n,)
        Dogleg severity per 30 m (or 100 ft) interval.
    delta_md : ndarray of shape (n,)
        Measured depth intervals between successive stations.
    rf : ndarray of shape (n,)
        Ratio factors from minimum curvature calculation.
    toolface : ndarray of shape (n,)
        Toolface angles in radians at each station; from grid north where the
        station is vertical, as it has no high side.
    build_rate : ndarray of shape (n,)
        Size of the build rate (inclination change), degrees per 30 m or
        100 ft, at the end of the leg into each station.
    turn_rate : ndarray of shape (n,)
        Size of the turn rate (azimuth change), in the same terms; ``nan``
        where the station is vertical.
    curve_radius : ndarray of shape (n,)
        Radius of curvature at each station.
    radius : ndarray of shape (n,)
        Wellbore radius at each station.
    cov_nev : ndarray of shape (n, 3, 3) or None
        Covariance matrices in North-East-Vertical coordinates, in the axes
        of the positions (``n``, ``e``): north is grid north, turned from
        true north by the header's grid convergence.
    cov_hla : ndarray of shape (n, 3, 3) or None
        Covariance matrices in High-Lateral-Along-hole coordinates.
    err : ErrorModel or None
        Error model results when an error model is applied.
    survey_deg : ndarray of shape (n, 3)
        Survey data as [md, inc_deg, azi_grid_deg] columns.
    survey_rad : ndarray of shape (n, 3)
        Survey data as [md, inc_rad, azi_grid_rad] columns.
    vertical_section : ndarray of shape (n,) or None
        Vertical section lateral displacement if a VS azimuth is defined.

    Methods
    -------
    interpolate_survey(step=30)
        Interpolate survey at regular MD intervals.
    interpolate_md(md)
        Interpolate survey data at a specific measured depth.
    interpolate_tvd(tvd)
        Interpolate survey data at a specific true vertical depth.
    interpolate_survey_tvd(step=30)
        Interpolate survey at regular TVD intervals.
    get_error(error_model)
        Apply an ISCWSA/OWSG error model to the survey.
    get_nev_arr()
        Return station positions as (n, 3) NEV array.
    get_vertical_section(azimuth)
        Compute vertical section along a given azimuth.
    set_vertical_section(azimuth)
        Set the vertical section azimuth on the survey.
    project_to_bit(delta_md)
        Project the survey ahead by a given MD.
    project_to_target(target, dls_design)
        Plan a trajectory to a target location.
    figure()
        Create a plotly 3D figure of the survey.
    save(filename)
        Export survey data to file.
    maximum_curvature(dls_noise=1.0)
        Compute survey using the maximum curvature method.
    tortuosity_index()
        Calculate the tortuosity index.
    modified_tortuosity_index()
        Calculate the modified tortuosity index.
    directional_difficulty_index()
        Calculate the directional difficulty index.
    """

    header: SurveyHeader
    md: np.ndarray
    inc_deg: np.ndarray
    inc_rad: np.ndarray
    azi_grid_deg: np.ndarray
    azi_grid_rad: np.ndarray
    azi_true_deg: np.ndarray
    azi_true_rad: np.ndarray
    azi_mag_deg: np.ndarray
    azi_mag_rad: np.ndarray
    pos_nev: np.ndarray
    pos_xyz: np.ndarray
    vec_nev: np.ndarray
    vec_xyz: np.ndarray
    vec_radius_nev: np.ndarray
    n: np.ndarray
    e: np.ndarray
    tvd: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    dogleg: np.ndarray
    dls: np.ndarray
    delta_md: np.ndarray
    rf: np.ndarray
    toolface: np.ndarray
    build_rate: np.ndarray
    turn_rate: np.ndarray
    curve_radius: np.ndarray
    radius: np.ndarray
    normals: np.ndarray
    survey_deg: np.ndarray
    survey_rad: np.ndarray
    cov_nev: Optional[np.ndarray]
    cov_hla: Optional[np.ndarray]
    err: Optional[ErrorModel]
    error_model: Optional[str]
    steering: Optional[np.ndarray]
    unit: str
    deg: bool

    def __init__(
        self,
        md: ArrayLike,
        inc: ArrayLike,
        azi: ArrayLike,
        n: Optional[ArrayLike] = None,
        e: Optional[ArrayLike] = None,
        tvd: Optional[ArrayLike] = None,
        x: Optional[ArrayLike] = None,
        y: Optional[ArrayLike] = None,
        z: Optional[ArrayLike] = None,
        vec: Optional[ArrayLike] = None,
        nev: bool = True,
        header: Optional[SurveyHeader] = None,
        radius: Optional[ArrayLike] = None,
        cov_nev: Optional[np.ndarray] = None,
        cov_hla: Optional[np.ndarray] = None,
        error_model: Optional[str] = None,
        start_xyz: ArrayLike = [0., 0., 0.],
        start_nev: ArrayLike = [0., 0., 0.],
        start_cov_nev: Optional[ArrayLike] = None,
        deg: bool = True,
        unit: str = "meters",
        steering: Optional[Union[str, ArrayLike]] = None,
        **kwargs: Any
    ) -> None:
        """Initialize a `welleng.Survey` object.

        Geometry is computed INTERNALLY in the grid-azimuth domain (the canonical
        engine frame); the header's ``azi_reference`` names the INPUT azimuth frame
        and is converted to grid on construction. The input-reference default is
        ``"true"`` (see ``SurveyHeader``), not grid -- the "grid" here is the
        internal calculation domain, not the expected input.

        Parameters
        ----------
        md: (,n) list or array of floats
            List or array of well bore measured depths.
        inc: (,n) list or array of floats
            List or array of well bore survey inclinations
        azi: (,n) list or array of floats
            List or array of well bore survey azimuths. State the azimuth of
            a vertical station too, that of the build below it if none was
            measured: the uncertainty of some error models depends on it. With
            ``BLIND``, in a well vertical to 1,500 m that builds to 60 degrees
            at 3,000 m, a filler 0 above a build to 90 degrees gives a largest
            sigma 21 % too small, and the opposite azimuth 52 %.
        n: (,n) list or array of floats (default: None)
            List or array of well bore northings
        e: (,n) list or array of floats (default: None)
            List or array of well bore eastings
        tvd: (,n) list or array of floats (default: None)
            List or array of local well bore z coordinates, i.e. depth
            and usually relative to surface or mean sea level.
            When ``n``, ``e`` and ``tvd`` are given they ARE the station
            positions (``pos_nev`` and every position field), kept as given
            -- a survey may be a set of points rather than a path, so they are
            not recomputed. Their first station is the anchor.
            :attr:`supplied_residual` reports the largest difference from the
            minimum-curvature path through the same stations.
        x: (,n) list or array of floats (default: None)
            List or array of local well bore x coordinates, which is
            usually aligned to the east direction.
        y: (,n) list or array of floats (default: None)
            List or array of local well bore y coordinates, which is
            usually aligned to the north direction.
        z: (,n) list or array of floats (default: None)
            List or array of well bore true vertical depths relative
            to the well surface datum (usually the drill floor
            elevation DFE, so not always identical to tvd).
            ``x``, ``y``, ``z`` are the same positions as ``e``, ``n``,
            ``tvd``; given both, they must agree or ``ValueError`` is raised.
        vec: (n,3) list or array of (,3) floats (default: None)
            List or array of well bore unit vectors that describe the
            inclination and azimuth of the well relative to (x,y,z)
            coordinates.
        header: SurveyHeader object (default: None)
            A SurveyHeader object with information about the well location
            and survey data. If left default then a SurveyHeader will be
            generated with the default properties assigned, but these may
            not be relevant and may result in incorrect data. The survey
            keeps a copy: the header passed in is not modified.
        radius: float or (,n) list or array of floats (default: None)
            If a single float is specified, this value will be
            assigned to the entire well bore. If a list or array of
            floats is provided, these are the radii of the well bore.
            If None, a well bore radius of 12" (0.3048 m, 1 ft) is
            applied, expressed in the survey's ``unit``.
        cov_nev: (n,3,3) list or array of floats (default: None)
            List or array of covariance matrices in the (n,e,v)
            coordinate system.
        cov_hla: (n,3,3) list or array of floats (default: None)
            List or array of covariance matrices in the (h,l,a)
            well bore coordinate system (high side, lateral, along
            hole).
        error_model: str (default: None)
            Name of the survey-tool error model used to compute the position
            covariance. Leave as None for no uncertainty calculation. The
            recommended/standard model is ``"ISCWSA MWD Rev5.11"`` (the validated
            ISCWSA standard); ``"ISCWSA MWD Rev4"`` is the legacy model. The OWSG
            toolcode library (``"MWD+SRGM"``, ``+SAG``, ``+AX``, ``+IFR``, gyro
            stacks ``"GYRO-NS"`` / ``"GYRO-NS-CT"`` / ``"GYRO-MWD"``, ...) is also
            selectable. List every available name with
            ``welleng.error.get_error_models()``; switch by passing a different
            name. Raises if the name is unrecognised.
        start_xyz: (,3) list or array of floats (default: [0,0,0])
            The start position of the well bore in (x,y,z) coordinates.
        start_nev: (,3) list or array of floats (default: [0,0,0])
            The start position of the well bore in (n,e,v) coordinates.
            ``start_xyz`` and ``start_nev`` are ONE point, the survey's anchor,
            written in two frames: give either. Given both (non-zero), they
            must be the same point or ``ValueError`` is raised; they are never
            added. When station positions are supplied, the first of them is
            the anchor and these are not used.
        start_cov_nev: (,3,3) list or array of floats (default: None)
            The covariance matrix for the start position of the well
            bore in (n,e,v) coordinates.
        deg: boolean (default: True)
            Indicates whether the provided angles are in degrees
            (True), else radians (False).
        unit: str (default: 'meters')
            Indicates whether the provided lengths and distances are
            in 'meters' or 'feet', which impacts the calculation of
            the dls (dog leg severity).

        Returns
        -------
        A welleng.survey.Survey object.
        """
        if header is None:
            self.header = SurveyHeader()
        else:
            assert isinstance(header, SurveyHeader)
            # a COPY: this survey writes its datum into its header below, and a
            # header shared with the survey it came from would carry that write
            # back into the other survey
            self.header = copy.deepcopy(header)
        assert unit == self.header.depth_unit, (
            "inconsistent units with header"
        )

        self.azi_ref_lookup = {
            'true': "true", 'magnetic': "mag", 'grid': "grid"
        }

        self.unit = unit
        self.deg = deg
        self.start_xyz = start_xyz
        self.start_nev = start_nev
        self.md = np.array(md).astype('float64')
        self.start_cov_nev = start_cov_nev

        # Per-station steering mode ('slide' | 'rotary'), one entry per station
        # (the mode of the leg arriving at that station; station 0 is ignored).
        # Governs whether the maximum-curvature deflection is treated as a
        # directional (slide, bent-motor) bias or is randomised (rotary/RSS,
        # where the toolface averages out). None -> unspecified.
        self.steering = None if steering is None else np.asarray(steering)

        # Normalise any negative inclination to the equivalent positive-inc /
        # opposite-azimuth direction. A negative inclination is geometrically
        # identical to |inc| at azi + 180 deg (the same unit tangent), so this
        # is loss-free; it also keeps inc in [0, 180] where the error model's
        # sin(inc)-weighted terms are defined (a negative inc otherwise NaNs
        # the covariance and poisons the systematic running sum).
        inc = np.array(inc, dtype="float64")
        azi = np.array(azi, dtype="float64")
        _neg = inc < 0.0
        if _neg.any():
            _half, _full = (180.0, 360.0) if deg else (np.pi, 2.0 * np.pi)
            azi = np.where(_neg, (azi + _half) % _full, azi)
            inc = np.abs(inc)

        self._process_azi_ref(inc, azi, deg)

        self._get_radius(radius)

        self.survey_deg = np.column_stack([self.md, self.inc_deg, self.azi_grid_deg])
        self.survey_rad = np.column_stack([self.md, self.inc_rad, self.azi_grid_rad])

        # n/e/tvd/x/y/z/vec_* may be None here, but are always populated as
        # ndarrays by _min_curve()/_get_nev() below; the class-level
        # annotations describe the finished object, so ignore the transient
        # None assignments during construction.
        self.n = np.array(n) if n is not None else n  # type: ignore[assignment]
        self.e = np.array(e) if e is not None else e  # type: ignore[assignment]
        self.tvd = np.array(tvd) if tvd is not None else tvd  # type: ignore[assignment]

        self._resolve_anchor(start_xyz, start_nev, x, y, z)

        # Georeferencing truth lives on the header: mirror the resolved global
        # datum there (the position transform reads it from the header).
        self.header.start_nev = self.start_nev
        self.header.start_xyz = np.asarray(self.start_xyz, dtype=float)

        if vec is not None:
            if nev:
                self.vec_nev = vec  # type: ignore[assignment]
                self.vec_xyz = get_xyz(vec)
            else:
                self.vec_xyz = vec  # type: ignore[assignment]
                self.vec_nev = get_nev(vec)
        else:
            self.vec_nev, self.vec_xyz = vec, vec  # type: ignore[assignment]

        self._min_curve(vec)
        # toolface/build-turn rates are ~half of construction and often unused --
        # deferred (lazy) via __getattr__; computed on first access.

        # initialize errors (ERROR_MODELS is derived from errors/tool_index.yaml)
        error_models = ERROR_MODELS
        if error_model is not None and not isinstance(error_model, dict):
            assert error_model in error_models, "Unrecognized error model"
        self.error_model = error_model

        self.cov_hla = cov_hla
        self.cov_nev = cov_nev
        self.cov_nev_random = None
        self.cov_nev_systematic = None
        self.cov_nev_global = None
        self.cov_nev_well = None
        self.cov_nev_within_pad = None

        self._get_errors()

        self.interpolated = (
            np.full_like(self.md, False)
            if kwargs.get('interpolated') is None
            else kwargs.get('interpolated')
        )
        # Kept eager: it is cheap (~4%) and uses only n/e -- it does NOT touch
        # the deferred toolface/rates.
        self._get_vertical_section()

    # Lazily-derived toolface/build-turn rates: computed on first access, not
    # eagerly in __init__ (the method-model perf lever -- ~45% of construction and
    # frequently unused; side-effect-free on the survey azimuths).
    _TOOLFACE_ATTRS = frozenset(
        {"toolface", "turn_rate", "build_rate", "normals", "vec_radius_nev"}
    )

    def __getattr__(self, name: str) -> Any:
        # __getattr__ runs ONLY when normal lookup fails (attr not yet computed).
        # Trigger the toolface/rates computation once; it populates self.__dict__,
        # so subsequent accesses hit the stored value directly. The `dls` guard
        # avoids firing before geometry is built (construction / unpickling):
        # everything it depends on is present once _min_curve has run.
        if name in Survey._TOOLFACE_ATTRS:
            if "dls" not in self.__dict__:
                raise AttributeError(name)
            self._get_toolface_and_rates()
            return self.__dict__[name]
        raise AttributeError(name)

    @classmethod
    def from_min_curve(cls, min_curve, **kwargs) -> "Survey":
        """Promote a :class:`~welleng.utils.MinCurve` to a full ``Survey``.

        ``Survey`` IS a ``MinCurve`` -- the geometry is the base class and the
        header is what a ``Survey`` adds. Reach for ``MinCurve`` when all that
        is wanted is a wellpath; promote here when the extra data actually
        exists and something needs it (error models, azimuth referencing,
        units, export).

        ⚠️ ``MinCurve`` holds inc and azi in RADIANS; ``Survey`` takes DEGREES
        unless told otherwise. This passes ``deg=False`` for you. Doing the
        promotion by hand and forgetting it reads each radian value as a
        degree, which FLATTENS the well rather than raising an error: a 60
        degree hold becomes 1.05 degrees, i.e. near-vertical. Measured on a
        900 m build-hold. Every value stays in range, the survey is still
        monotonic and well formed, and nothing downstream objects.

        ⚠️ Every header field left unset takes a DEFAULT, and several of those
        are assertions rather than neutral values -- ``latitude`` defaults to
        51.4934 (Greenwich) and feeds the gyro earth-rate terms. Supply what
        is known; do not promote to get a Survey-shaped object you do not need.

        Parameters
        ----------
        min_curve: welleng.utils.MinCurve
            The geometry to promote.
        **kwargs
            Passed to ``Survey``: ``header``, ``error_model``, ``start_nev``
            and the rest. ``deg`` is set to ``False`` unless given.

        Returns
        -------
        Survey

        Examples
        --------
        >>> import numpy as np
        >>> from welleng.utils import MinCurve
        >>> from welleng.survey import Survey
        >>> mc = MinCurve(
        ...     np.array([0., 30.]), np.radians([0., 3.]), np.radians([0., 45.])
        ... )
        >>> survey = Survey.from_min_curve(mc)
        >>> bool(np.allclose(survey.inc_rad, mc.inc))
        True
        """
        kwargs.setdefault("deg", False)
        return cls(
            md=min_curve.md, inc=min_curve.inc, azi=min_curve.azi, **kwargs
        )

    def _process_azi_ref(
        self, inc: ArrayLike, azi: ArrayLike, deg: bool
    ) -> None:
        if self.header.azi_reference == 'grid':
            # Say it HERE, not at header construction: this is the only path
            # where an unestablished convergence changes an answer, and a
            # warning on every header would be noise a reader learns to ignore.
            if getattr(self.header, "convergence_assumed", False):
                warnings.warn(
                    "azimuths are GRID-referenced and grid convergence was "
                    "never established, so zero is being assumed -- i.e. grid "
                    "north is being treated as true north. That is a real "
                    "assumption, not a neutral one: convergence reaches a "
                    "degree or more away from a projection's central meridian, "
                    "and one degree is ~52 m of lateral position at 3 km of "
                    "departure. SurveyParameters.get_factors_from_x_y returns "
                    "the true value for a projection and coordinates.",
                    stacklevel=2,
                )
            self._make_angles(inc, azi, deg)
            self.azi_true_deg = (
                self.azi_grid_deg + math.degrees(self.header.convergence)
            )
            self.azi_mag_deg = (
                self.azi_true_deg - math.degrees(self.header.declination)  # type: ignore[arg-type]
            )
            self._get_azi_mag_and_true_rad()
        elif self.header.azi_reference == 'true':
            if deg:
                self.azi_true_deg = np.array(azi).astype('float64')
                self.azi_mag_deg = (
                    self.azi_true_deg - math.degrees(self.header.declination)  # type: ignore[arg-type]
                )
                self._get_azi_mag_and_true_rad()
                azi_temp = self._get_azi_temp(deg)
            else:
                self.azi_true_rad = np.array(azi).astype('float64')
                self.azi_mag_rad = (
                    self.azi_true_rad - self.header.declination
                )
                self._get_azi_mag_and_true_deg()
                azi_temp = self._get_azi_temp(deg)
            self._make_angles(inc, azi_temp, deg)
        else:  # azi_reference is "magnetic"
            if deg:
                self.azi_mag_deg = np.array(azi).astype('float64')
                self.azi_true_deg = (
                    self.azi_mag_deg + math.degrees(self.header.declination)  # type: ignore[arg-type]
                )
                self._get_azi_mag_and_true_rad()
                azi_temp = self._get_azi_temp(deg)
            else:
                self.azi_mag_rad = np.array(azi).astype('float64')
                self.azi_true_rad = (
                    self.azi_mag_rad + self.header.declination
                )
                self._get_azi_mag_and_true_deg()
                azi_temp = self._get_azi_temp(deg)
            self._make_angles(inc, azi_temp, deg)

    def _get_azi_temp(self, deg: bool) -> np.ndarray:
        if deg:
            azi_temp = self.azi_true_deg - math.degrees(
                self.header.convergence
            )
        else:
            azi_temp = self.azi_true_rad - self.header.convergence

        return azi_temp

    def _get_azi_mag_and_true_rad(self) -> None:
        self.azi_true_rad, self.azi_mag_rad = (
            np.radians(np.array([
                self.azi_true_deg, self.azi_mag_deg
            ]))
        )

    def _get_azi_mag_and_true_deg(self) -> None:
        self.azi_true_deg, self.azi_mag_deg = (
            np.degrees(np.array([
                self.azi_true_rad, self.azi_mag_rad
            ]))
        )

    def _get_radius(self, radius: Optional[ArrayLike] = None) -> None:
        if radius is None:
            # 12 in, in the survey's own length unit
            self.radius = np.full_like(
                self.md.astype(float), units.to(0.3048, "meter", self.unit))
        elif np.array([radius]).shape[-1] == 1:
            self.radius = np.full_like(self.md.astype(float), radius)
        else:
            assert len(radius) == len(self.md), "Check radius"  # type: ignore[arg-type]
            self.radius = np.array(radius)

    def _min_curve(self, vec: Optional[ArrayLike]) -> None:
        """
        Get the (x,y,z), (n,e,v), doglegs, rfs, delta_mds, dlss and
        vectors for the well bore if they were not provided, using the
        minimum curvature method.
        """
        # Survey IS a MinCurve: initialise the (local, azi-ref-agnostic) geometry
        # base on self -> populates self.dogleg/rf/delta_md/curve_radius/poss/etc.
        # Survey owns the datum/units context and layers it on below.
        MinCurve.__init__(self, self.md, self.inc_rad, self.azi_grid_rad)
        # MinCurve is units-agnostic and exposes only the convention-free curvature
        # radius; Survey is units-aware and owns the DLS convention -> deg per
        # coeff md-units (deg/30m metric, deg/100ft imperial).
        coeff = 30 if self.unit == "meters" else 100
        with np.errstate(divide='ignore'):   # inf where curve_radius==0 (degenerate)
            self.dls = np.degrees(coeff / self.curve_radius)
        # Explicit georeferencing transform (built from the header + datum): local
        # MinCurve positions -> global NEV. `A` = the XYZ->NEV axis swap scaled by
        # the grid scale factor; `b` = the datum move. `pos_nev = poss @ A.T + b` is
        # bit-identical to the prior `get_nev(pos_xyz) * scale + start_nev`, as one
        # move+rotate+scale transform (the header owns the georef state).
        sc = self.header.grid_scale_factor
        _A = np.array([[0.0, sc, 0.0], [sc, 0.0, 0.0], [0.0, 0.0, 1.0]])
        self._local_to_nev = _A
        # ONE anchor (start_nev), ONE transform: every position field below is
        # a view of pos_nev, so they cannot disagree.
        _b = np.asarray(self.header.start_nev, dtype=float)
        self._computed_nev = self.poss @ _A.T + _b
        # Supplied positions ARE the positions: a Survey may be a set of points
        # (e.g. the closest points on an offset well), not a path to recompute.
        self.pos_nev = (
            self._computed_nev if self.supplied_nev is None
            else self.supplied_nev.copy()
        )
        self.pos_xyz = self.pos_nev[:, [1, 0, 2]]
        self.n, self.e, self.tvd = self.pos_nev.T
        self.x, self.y, self.z = self.pos_xyz.T
        if vec is None:
            self.vec_xyz = get_vec(self.inc_rad, self.azi_grid_rad, deg=False)
            self.vec_nev = get_vec(
                self.inc_rad, self.azi_grid_rad, deg=False, nev=True
            )

    def _resolve_anchor(self, start_xyz, start_nev, x=None, y=None, z=None) -> None:
        """Resolve the survey's ONE anchor: the first station's position.

        ``start_xyz`` (east, north, tvd) and ``start_nev`` (north, east, tvd)
        are the same point written in two frames. Either may be given; if both
        are given (non-zero) they must be that same point, or this refuses --
        they are never added. Supplied station positions (``n``, ``e``,
        ``tvd``) set the anchor from their first station and are kept, as
        given, in :attr:`supplied_nev`, and they ARE the survey's positions --
        a survey may be a set of points rather than a path, so they are never
        recomputed. Every position field is a view of one array, so they
        cannot disagree. :attr:`supplied_residual` reports the largest
        difference between the supplied positions and the minimum-curvature
        path through the same stations.
        """
        sx = np.asarray(start_xyz, dtype=float).reshape(3)
        sn = np.asarray(start_nev, dtype=float).reshape(3)
        nev_given = all(v is not None for v in (self.n, self.e, self.tvd))
        xyz_given = all(v is not None for v in (x, y, z))
        from_nev = (np.column_stack([self.n, self.e, self.tvd]).astype(float)
                    if nev_given else None)
        from_xyz = (np.column_stack([y, x, z]).astype(float)   # (E,N,V) -> (N,E,V)
                    if xyz_given else None)
        if from_nev is not None and from_xyz is not None and not np.allclose(
                from_nev, from_xyz, rtol=0, atol=1e-9):
            raise ValueError(
                "n/e/tvd and x/y/z are the same positions in two frames but "
                "disagree; pass one of them.")
        self.supplied_nev = from_nev if from_nev is not None else from_xyz
        if self.supplied_nev is not None:
            anchor = self.supplied_nev[0]
        elif sx.any() and sn.any():
            if not np.allclose(sx[[1, 0, 2]], sn, rtol=0, atol=1e-9):
                raise ValueError(
                    "start_xyz and start_nev describe the SAME point in two frames "
                    f"(E,N,TVD vs N,E,TVD) but disagree: start_xyz={sx.tolist()}, "
                    f"start_nev={sn.tolist()}. Pass one of them."
                )
            anchor = sn
        elif sx.any():
            anchor = sx[[1, 0, 2]]
        else:
            anchor = sn
        self.start_nev = anchor
        self.start_xyz = anchor[[1, 0, 2]]

    @property
    def supplied_residual(self) -> Optional[float]:
        """Largest |supplied - minimum-curvature| station position, or ``None``
        if no positions were supplied. Meaningful only when the stations form a
        path; for a set of points it measures nothing useful."""
        if self.supplied_nev is None:
            return None
        return float(np.max(np.abs(self.supplied_nev - self._computed_nev)))

    def _get_nev(self) -> None:
        self.n, self.e, self.tvd = get_nev(
            np.array([
                self.x,
                self.y,
                self.z
            ]).T,
            start_xyz=self.start_xyz,
            start_nev=self.start_nev
        ).reshape(-1, 3).T

    def _make_angles(
        self, inc: ArrayLike, azi: ArrayLike, deg: bool = True
    ) -> None:
        """
        Calculate angles in radians if they were provided in degrees or
        vice versa.
        """
        if deg:
            self.inc_rad = np.radians(inc)
            self.azi_grid_rad = np.radians(azi)
            self.inc_deg = np.array(inc)
            self.azi_grid_deg = np.array(azi)
        else:
            self.inc_rad = np.array(inc)
            self.azi_grid_rad = np.array(azi)
            self.inc_deg = np.degrees(inc)
            self.azi_grid_deg = np.degrees(azi)

        # A vertical station keeps the azimuth stated for it, on every north.
        # It does not affect the position, but the error model's derivatives
        # contain it (``drk_dInc`` N/E are ½·Δmd·cos(inc)·{cos,sin}(azi)), as
        # the ISCWSA clearance calculator's do.

    def get_error(
        self, error_model: str, return_error: bool = False
    ) -> Union[ErrorModel, "Survey"]:
        """Apply an error model and compute covariance matrices.

        Parameters
        ----------
        error_model : str
            Name of the error model (e.g. ``"ISCWSA_MWD"``).
        return_error : bool
            If True, return the ErrorModel object; otherwise
            return the Survey with updated covariances.

        Returns
        -------
        ErrorModel or Survey
            The ErrorModel object if ``return_error`` is True, otherwise
            the Survey instance with updated covariance attributes.

        Raises
        ------
        AssertionError
            If ``error_model`` is not a recognized model name.
        """
        if not isinstance(error_model, dict):
            assert error_model in ERROR_MODELS, "Undefined error model"

        self.error_model = error_model
        self._get_errors()

        if return_error:
            # error_model was just applied above, so self.err is set (not None)
            return self.err  # type: ignore[return-value]
        else:
            return self

    def _get_errors(self) -> None:
        """
        Initiate a welleng.error.ErrorModel object and calculate the
        covariance matrices with the specified error model.
        """
        if self.error_model:
            # if self.error_model == "iscwsa_mwd_rev4":
            self.err = ErrorModel(
                self,
                error_model=self.error_model
            )
            self.cov_hla = self.err.errors.cov_HLAs
            self.cov_nev = self.err.errors.cov_NEVs
            self.cov_nev_random = self.err.errors.cov_NEVs_random
            self.cov_nev_systematic = self.err.errors.cov_NEVs_systematic
            self.cov_nev_global = self.err.errors.cov_NEVs_global
            self.cov_nev_well = self.err.errors.cov_NEVs_well
            self.cov_nev_within_pad = self.err.errors.cov_NEVs_within_pad
        else:
            if self.cov_nev is not None and self.cov_hla is None:
                self.cov_hla = NEV_to_HLA(self.survey_rad, self.cov_nev)
            elif self.cov_nev is None and self.cov_hla is not None:
                self.cov_nev = HLA_to_NEV(self.survey_rad, self.cov_hla)
            else:
                pass

        if (
            self.start_cov_nev is not None
            and self.cov_nev is not None
        ):
            self.cov_nev += self.start_cov_nev
            self.cov_hla = NEV_to_HLA(self.survey_rad, self.cov_nev)

    def _curvature_to_rate(self, curvature: np.ndarray) -> np.ndarray:
        with np.errstate(divide='ignore', invalid='ignore'):
            radius = 1 / curvature
        circumference = 2 * np.pi * radius
        if self.unit == 'meters':
            x = 30
        else:
            x = 100
        rate = np.absolute(np.degrees(2 * np.pi / circumference) * x)

        return rate

    def _get_toolface_and_rates(self) -> None:
        """
        Reference SPE-84246.
        theta is inc, phi is azi
        """
        # split the survey
        s = SplitSurvey(self)
        # a vertical station has no high side: its toolface is from grid north
        azi1 = np.where(s.inc1 == 0.0, 0.0, s.azi1)
        azi2 = np.where(s.inc2 == 0.0, 0.0, s.azi2)
        delta_azi = azi2 - azi1

        if self.unit == 'meters':
            x = 30
        else:
            x = 100

        # this is lazy I know, but I'm using this mostly for flags
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = np.arctan2(
                np.sin(s.inc2) * np.sin(delta_azi),
                (
                    np.sin(s.inc2) * np.cos(s.inc1) * np.cos(delta_azi)
                    - np.sin(s.inc1) * np.cos(s.inc2)
                )
            )
            t1 = np.nan_to_num(
                t1,
                # np.where(t1 < 0, t1 + 2 * np.pi, t1),
                nan=np.nan
            )
            t2 = np.arctan2(
                np.sin(s.inc1) * np.sin(delta_azi),
                (
                    np.sin(s.inc2) * np.cos(s.inc1)
                    - np.sin(s.inc1) * np.cos(s.inc2) * np.cos(delta_azi)
                )
            )
            t2 = np.nan_to_num(
                np.where(t2 < 0, t2 + 2 * np.pi, t2),
                nan=np.nan
            )
            self.curve_radius = (360 / self.dls * x) / (2 * np.pi)

            curvature_dls = 1 / self.curve_radius

            self.toolface = np.concatenate((t1, np.array([t2[-1]])))

            # the dogleg severity at a station is that of the leg into it, so
            # it is split by the toolface at the end of that leg, not by the
            # one the next leg leaves with
            arriving = np.concatenate((t1[:1], t2))

            curvature_turn = np.where(      # vertical hole has no turn rate
                self.inc_rad == 0.0, np.nan,
                curvature_dls * np.sin(arriving) / np.sin(self.inc_rad))
            self.turn_rate = self._curvature_to_rate(curvature_turn)

            # a leg that ends vertical arrives with all of it as inclination
            curvature_build = curvature_dls * np.where(
                self.inc_rad == 0.0, 1.0, np.cos(arriving))
            self.build_rate = self._curvature_to_rate(curvature_build)

        # calculate plane normals
        # TODO: update so its the same length as the survey - need to cascade
        n12 = np.cross(s.vec1_nev, s.vec2_nev)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.normals = n12 / np.linalg.norm(n12, axis=1).reshape(-1, 1)

        # get radius vectors
        with np.errstate(divide='ignore', invalid='ignore'):
            self.vec_radius_nev = np.cross(
                np.vstack((self.normals[0], self.normals)),  # temp fix
                self.vec_nev
            )

    def _get_sections(
        self, rtol: float = 0.1, atol: float = 0.1, dls_cont: bool = True
    ) -> list:
        sections = get_sections(self, rtol, atol, dls_cont)

        return sections

    def get_nev_arr(self) -> np.ndarray:
        """Return survey positions as an (n, 3) array of [N, E, TVD].

        Returns
        -------
        ndarray
            Array of shape (n, 3) with northing, easting, and TVD columns.
        """
        return np.array([
            self.n,
            self.e,
            self.tvd
        ]).T.reshape(-1, 3)

    def highside_vec_nev(self) -> np.ndarray:
        """Unit high-side vector at each station, as an (n, 3) [N, E, V] array.

        The high side is perpendicular to the wellbore axis, in the vertical
        plane containing it, pointing to the high side of the hole (up-dip). It
        is the high-side (H) basis vector of the NEV->HLA transform, expressed in
        NEV, using the grid azimuth (consistent with :meth:`get_nev_arr`). For a
        horizontal well it points straight up ([0, 0, -1]); for a vertical well
        the high side is undefined and this returns the azimuth direction.

        Returns
        -------
        ndarray
            Array of shape (n, 3) of unit high-side vectors in [N, E, V].
        """
        ci, si = np.cos(self.inc_rad), np.sin(self.inc_rad)
        ca, sa = np.cos(self.azi_grid_rad), np.sin(self.azi_grid_rad)
        return np.stack([ci * ca, ci * sa, -si], axis=-1)

    def save(self, filename: str) -> None:
        """
        Saves a minimal (control points) survey listing as a .csv file,
        including the survey header information.

        Parameters
        ----------
        filename: str
            The path and filename for saving the text file.
        """
        export_csv(self, filename)

    def interpolate_mds(self, md: ArrayLike) -> "Survey":
        """
        Insert stations at the measured depths ``md`` and return the merged
        survey: EVERY original station plus the new ones, sorted by MD, as a
        new `welleng.Survey` (this survey is not modified). It does not return
        only the requested points -- row 0 is still the first survey station.

        A requested depth that is already a station, or repeated, adds no row.
        To take just the requested points, select them by depth, e.g.
        ``r.md[np.isin(r.md, md)]``; for one point, :meth:`interpolate_md`
        returns it directly.

        Parameters
        ----------
        md: (,n) list or array of floats
            The measured depths to insert.

        Returns
        -------
        A welleng.survey.Survey object with an `interpolated` property
        indicating whether each station was interpolated (True) or is an
        original survey station (False).

        Examples
        --------
        >>> import welleng as we
        >>> import numpy as np
        >>> survey = we.survey.Survey(
        ...       md=[0, 500, 1000, 2000, 3000],
        ...       inc=[0, 0, 30, 90, 90],
        ...       azi=[0, 0, 45, 135, 180],
        ...    )
        >>> survey_interp = survey.interpolate_mds(np.arange(0, 3000, 30))
        """
        return interpolate_mds(self, md)

    def interpolate_md(self, md: float) -> Optional[Node]:
        """
        Method to interpolate a position based on measured depth and return
        a node.

        Parameters
        ----------
        md: float
            The measured depth of the point of interest.

        Returns
        -------
        node: we.node.Node object or None
            A node with attributes describing the point at the provided
            measured depth, or ``None`` if ``md`` is above the first station
            or beyond the last -- the survey is never extrapolated.

        Examples
        --------
        >>> import welleng as we
        >>> survey = we.connector.interpolate_survey(
        ...    survey=we.survey.Survey(
        ...       md=[0, 500, 1000, 2000, 3000],
        ...       inc=[0, 0, 30, 90, 90],
        ...       azi=[0, 0, 45, 135, 180],
        ...    ),
        ...    step=30
        ... )
        >>> node = survey.interpolate_md(1234)
        >>> node.properties()
        {
            'vec_nev': [0.07584209568113438, 0.5840332282889957, 0.8081789187902809],
            'vec_xyz': [0.5840332282889957, 0.07584209568113438, 0.8081789187902809],
            'inc_rad': 0.6297429542197106,
            'azi_rad': 1.4416597719915565,
            'inc_deg': 36.081613454889634,
            'azi_deg': 82.60102042890875,
            'pos_nev': [141.27728744087796, 201.41424652428694, 1175.5823295305202],
            'pos_xyz': [201.41424652428694, 141.27728744087796, 1175.5823295305202],
            'md': 1234.0,
            'unit': 'meters',
            'interpolated': True
        }
        """
        if md < self.md[0]:
            return None  # above the first station: nothing was surveyed there
        idx = int(np.searchsorted(self.md, md, side="left")) - 1
        if idx >= len(self.md) - 1:
            return None  # beyond the last station
        if idx < 0:
            return _interpolate_node(self, 0.0, 0)
        return _interpolate_node(self, md - self.md[idx], idx)

    def interpolate_tvd(self, tvd: float) -> list:
        """Interpolate the survey at a target true vertical depth.

        Reversal-robust (Sawaryn & Thorogood 2005, SPE-84246-PA): returns
        *every* crossing of ``tvd``, so a target hit twice by a TVD reversal
        yields two Nodes.

        Parameters
        ----------
        tvd : float
            The true vertical depth at which to interpolate.

        Returns
        -------
        list of Node
            Every crossing of ``tvd``, sorted by measured depth (normally a
            single element; empty if ``tvd`` is outside the well's TVD range).
            A ``tvd`` equal to a turning point's TVD is touched once, not
            crossed, and returns ONE Node at the turning point.

        Notes
        -----
        ``tvd`` is in this survey's own depth frame (the frame of
        :attr:`tvd`), so the survey's start depth is accounted for here.
        :meth:`MinCurve.interpolate_tvd` takes the LOCAL frame instead.

        Breaking change (welleng 0.15.0): returns a ``list`` of Nodes instead
        of a single Node. Use ``interpolate_tvd(tvd)[0]`` on a monotonic well
        for the previous behaviour.
        """
        return interpolate_tvd(self, tvd=tvd)

    def tvd_turning_points(self) -> np.ndarray:
        """The measured depths at which the well passes through horizontal.

        TVD is monotonic in measured depth between consecutive turning points,
        so these are the cuts a TVD-domain treatment needs to stay
        single-valued (Sawaryn & Thorogood 2005, SPE-84246-PA, Eq. 31).

        Returns
        -------
        (,n) ndarray of float
            Turning-point measured depths, ascending; empty if TVD is
            monotonic throughout.
        """
        return MinCurve.tvd_turning_points(self)

    def interpolate_survey_tvd(
        self, start: Optional[float] = None, stop: Optional[float] = None,
        step: float = 10
    ) -> "Survey":
        """
        Convenience method for interpolating a Survey object's TVD.
        """
        survey_interpolated = interpolate_survey_tvd(
            self, start=start, stop=stop, step=step
        )
        return survey_interpolated

    def interpolate_survey(
        self, step: float = 30, dls: float = 1e-8
    ) -> "Survey":
        """
        Convenience method for interpolating a Survey object's MD.
        """
        survey_interpolated = interpolate_survey(self, step=step, dls=dls)
        return survey_interpolated

    def figure(self, type: str = 'scatter3d', **kwargs: Any) -> Any:
        """Generate a plotly figure of the survey trajectory.

        Parameters
        ----------
        type : str
            Plot type passed to ``welleng.visual.figure``.
        **kwargs
            Additional keyword arguments forwarded to the plotting
            function.

        Returns
        -------
        object
            A plotly figure object.
        """
        # Imported HERE, not at module scope. This module is arithmetic; the
        # visualisation stack is not, and a top-level import made `from
        # welleng.survey import MinCurve` cost 1.7 s and drag in VTK, trimesh
        # and plotly. A consumer that wants minimum curvature should not pay
        # for a renderer -- that cost is a standing invitation to fork the
        # kernel instead of importing it.
        from .visual import figure
        fig = figure(self, type, **kwargs)
        return fig

    def project_to_bit(
        self, delta_md: float, dls: Optional[float] = None,
        toolface: Optional[float] = None
    ) -> Node:
        """
        Convenience method to project the survey ahead to the bit.

        Parameters
        ----------
        delta_md: float
            The along hole distance from the surveying tool to the bit in
            meters.
        dls: float
            The desired dog leg severity (deg / 30m) between the surveying
            tool and the bit. Default is to project the DLS of the last
            survey section.
        toolface: float
            The desired toolface to project from at the last survey point, in
            RADIANS, relative to the high side -- not the same unit as ``dls``
            above, which is in degrees per 30 meters. The default is to
            project the current toolface from the last survey station.

        Returns
        -------
        node: welleng.node.Node object
        """
        if dls is None:
            dls = self.dls[-1]
        if toolface is None:
            toolface = self.toolface[-1]

        node = project_ahead(
            pos=np.array([self.n, self.e, self.tvd]).T[-1],
            vec=self.vec_nev[-1],
            delta_md=delta_md,
            dls=dls,
            toolface=toolface,
            md=self.md[-1],
            azi=self.azi_grid_rad[-1]
        )

        return node

    def project_to_target(
        self,
        node_target: Node,
        dls_design: float = 3.0,
        delta_md: Optional[float] = None,
        dls: Optional[float] = None, toolface: Optional[float] = None,
        step: float = 30
    ) -> "Survey":
        """Project a wellpath from the end of this survey to a target node.

        Parameters
        ----------
        node_target : Node
            The target Node to connect to.
        dls_design : float
            Design dogleg severity (deg/30m) for the connection.
        delta_md : float or None
            Along-hole distance from survey tool to bit. If None,
            projection starts at the last survey station.
        dls : float or None
            DLS for the projection to the bit. Defaults to last survey DLS.
        toolface : float or None
            Toolface for the projection to the bit. Defaults to last
            survey toolface.
        step : float
            Survey interval (m) for the projected wellpath.

        Returns
        -------
        Survey
            A Survey object representing the projected path to the target.
        """
        survey = project_to_target(
            self,
            node_target,
            dls_design,
            delta_md,
            dls, toolface,
            step
        )
        return survey

    def _get_vertical_section(self, *args: Any, **kwargs: Any) -> None:
        """
        Internal function to initiate the vertical section by calculating
        the magnitude of the lateral displacement and, if a vertical section
        azimuth is defined, calculating the vertical section lateral
        component along the given vertical section azimuth (relative to the
        defined reference azimuth).
        """
        self.hypot = np.hypot(
            self.n[1:] - self.n[:-1],
            self.e[1:] - self.e[:-1]
        )

        if self.header.vertical_section_azimuth is not None:
            self.vertical_section = self.get_vertical_section(
                self.header.vertical_section_azimuth, deg=False
            )
        else:
            self.vertical_section = None

    def get_vertical_section(
        self, vertical_section_azimuth: float, deg: bool = True,
        origin: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        """
        Vertical section: each station's horizontal displacement from
        ``origin``, projected onto ``vertical_section_azimuth``.

        Computed from the station positions (``n``, ``e``), so it is exact
        at the stations, needs no azimuth averaging and is correct for a
        path through north. The survey is not modified.

        Parameters
        ----------
        vertical_section_azimuth: float
            The azimuth (relative to the reference azimuth defined in the
            survey header) along which to calculate the vertical section
            lateral displacement.
        deg: boolean (default: True)
            Indicates whether the vertical section azimuth parameter is in
            degrees or radians (True or False respectively).
        origin: (2,) array of floats or None (default: None)
            ``(n, e)`` of the vertical-section origin, in the survey's
            position frame (e.g. the slot). ``None`` uses the first station.

        Returns
        -------
        result: (n,) ndarray
            Vertical section at each station, in the survey's length unit.
        """
        az = (vertical_section_azimuth if not deg
              else math.radians(vertical_section_azimuth))
        # positions are grid-north referenced; turn the azimuth from the
        # header's reference to grid: true = grid + convergence, magnetic =
        # true - declination
        ref = self.header.azi_reference
        if ref == "true":
            az -= self.header.convergence
        elif ref == "magnetic":
            az -= self.header.convergence - self.header.declination
        n0, e0 = ((self.n[0], self.e[0]) if origin is None
                  else np.asarray(origin, dtype=float)[:2])
        return (np.asarray(self.n) - n0) * math.cos(az) \
            + (np.asarray(self.e) - e0) * math.sin(az)

    def set_vertical_section(
        self, vertical_section_azimuth: float, deg: bool = True
    ) -> None:
        """
        Sets the vertical_section_azimuth property in the survey header and
        the vertical section data with the data calculated for the input
        azimuth.

        Parameters
        ----------
        vertical_section_azimuth: float
            The azimuth (relative to the reference azimuth defined in the
            survey header) along which to calculate the vertical section
            lateral displacement.
        deg: boolean (default: True)
            Indicates whether the vertical section azimuth parameter is in
            degrees or radians (True or False respectively).
        """
        # the header holds radians
        self.header.vertical_section_azimuth = (
            math.radians(vertical_section_azimuth) if deg
            else vertical_section_azimuth)
        self.vertical_section = self.get_vertical_section(
            vertical_section_azimuth, deg
        )

    def modified_tortuosity_index(
        self, rtol: float = 1.0, dls_tol: Optional[float] = 1e-3,
        step: Optional[float] = 1.0, dls_noise: Optional[float] = 1.0,
        data: bool = False,
        **kwargs: Any
    ) -> Union[np.ndarray, dict]:
        """
        Convenience method for the Modified Tortuosity Index (MTI): a native-3D,
        *dimensionless* variant of the Tortuosity Index (TI) of Ashok et al.
        ([IADD presentation](https://www.iadd-intl.org/media/files/files/47d68cb4/iadd-luncheon-february-22-2018-v2.pdf))
        and D'Angelo et al. (SPE/IADC-194099-MS).

        Compared with :func:`tortuosity_index`, the MTI divides each curve
        turn's ``(L_cs / L_xs - 1)`` term by its arc length ``L_cs`` and uses
        ``L_c`` (rather than ``1 / L_c``) as the normalizing factor, which makes
        the result independent of the survey's unit of length (a survey in feet
        and the same survey in metres give the same MTI). See
        [the method post](https://jonnymaserati.github.io/2022/05/26/a-modified-tortuosity-index.html).

        .. warning::
            "MTI" here means *Modified* Tortuosity Index. In SPE/IADC-194099-MS
            "MTI" denotes the unrelated *Mapped* Tortuosity Index (planned curve
            turns mapped onto the as-drilled path); do not conflate the two.

        By default the survey is pre-processed with the maximum-curvature method
        (interpolated to ``step`` then ``dls_noise`` deg/30m added) so that the
        MTI is robust to survey-station frequency; set ``dls_noise=None`` to use
        the raw minimum-curvature survey instead.

        Parameters
        ----------
        rtol: float
            Relative tolerance when testing normal-vector continuity (passed to
            ``numpy.isclose`` as both ``rtol`` and ``atol``).
        dls_tol: float or None
            If not None, additionally require dogleg-severity continuity within
            this tolerance when sectionizing.
        step: float or None
            Step length (metres) for interpolating the survey before applying
            the maximum-curvature method. Ignored if ``dls_noise`` is None.
        dls_noise: float or None
            Incremental Dog Leg Severity (deg/30m) added by the maximum-curvature
            method. If None, no pre-processing is done and minimum curvature is
            assumed. When applied, every leg is treated as a **slide**
            (``steering='slide'``) - the maximum, worst-case tortuosity the method
            is defined to give; the slide/rotary distinction of
            :meth:`maximum_curvature` is deliberately not exposed here, since the
            MTI is a conservative geometric quality metric rather than an
            error-propagation calculation.
        data: bool
            If True, return a dict of intermediate properties instead of the
            array.

        Returns
        -------
        mti: (n,) ndarray or dict
            Per-station modified tortuosity index, or a dict of intermediate
            results (``starts``, ``mds``, ``locs``, ``l_cs``, ``l_xs``,
            ``mti``, ``survey`` ...) if ``data`` is True.

        References
        ----------
        Further details on the maximum-curvature method and survey-frequency
        robustness are
        [here](https://jonnymaserati.github.io/2022/06/19/modified-tortuosity-index-survey-frequency.html).
        """
        # Check whether to pre-process the survey to apply maximum curvature.
        if bool(dls_noise):
            survey = self.interpolate_survey(step=step)  # type: ignore[arg-type]
            # The MTI's max-curvature is the worst-case (all-slide) tortuosity by
            # definition; pass steering explicitly so maximum_curvature does not
            # demand a per-leg mode the MTI intentionally does not model.
            survey = survey.maximum_curvature(
                dls_noise=dls_noise, steering='slide'  # type: ignore[arg-type]
            )

        else:
            survey = self

        return modified_tortuosity_index(
            survey, rtol=rtol, dls_tol=dls_tol, data=data, **kwargs
        )

    def tortuosity_index(
        self, rtol: float = 0.01, dls_tol: Optional[float] = None,
        data: bool = False, **kwargs: Any
    ) -> Union[np.ndarray, dict]:
        """
        Convenience method for the Tortuosity Index (TI), a native-3D variant
        of the method presented in the [IADD presentation](https://www.iadd-intl.org/media/files/files/47d68cb4/iadd-luncheon-february-22-2018-v2.pdf)
        by Pradeep Ashok et al. and in SPE/IADC-194099-MS by D'Angelo et al.
        (itself adapted from the retinal-vessel tortuosity work of Grisan et
        al.).

        The published method computes a tortuosity index separately in the
        inclination and azimuth domains and combines them as the root of the
        sum of squares. However, the arc-length and chord-length terms used in
        each domain are the full 3D quantities (only the curve-turn *detection*
        differs between the domains), so the two components are not independent
        and the 3D curvature is effectively double-counted. This method avoids
        that by sectionizing the trajectory directly in 3D: a curve turn is
        considered continuous while its normal vector (``vec_i x vec_j``)
        remains constant, which inherently accounts for torsion. See
        :func:`tortuosity_index` for the implementation and
        :func:`modified_tortuosity_index` for the dimensionless variant.

        Note that TI is *not* dimensionless (the result scales with the unit of
        length, since the ``1 / L_c`` normalization carries length units); per
        SPE/IADC-194099-MS a scale factor of ``1e7`` is applied so values fall
        in a convenient range. Compute ``L_c`` in feet to compare with the
        published reference ranges.

        Parameters
        ----------
        rtol: float
            Relative tolerance when testing normal-vector continuity (passed to
            ``numpy.isclose`` as both ``rtol`` and ``atol``).
        dls_tol: float or None
            If not None, additionally require dogleg-severity continuity within
            this tolerance when sectionizing.
        data: bool
            If True, return a dict of intermediate properties instead of the
            array.
        **kwargs
            ``coeff`` (length unit conversion, default 0.3048 -> feet) and
            ``kappa`` (scale factor, default 1e7) may be overridden.

        Returns
        -------
        ti : ndarray or dict
            Per-station tortuosity index, or a dict of results if ``data``.
        """

        return tortuosity_index(
            self, rtol=rtol, dls_tol=dls_tol, data=data, **kwargs
        )

    def tortuosity_views(
        self, modified: bool = True, target_md: Optional[float] = None,
        **kwargs: Any
    ) -> dict:
        """Total, remaining and local readings of the tortuosity profile.

        The tortuosity index is evaluated at every station, so it is a profile;
        these are the three engineering reads of it (see the MTI paper):

        - **total**: the value at the end (the whole-well KPI scalar);
        - **remaining**: the increment still to accumulate from each station to
          the end (or to ``target_md``) — what is left to drill;
        - **local**: the along-hole gradient of the index — flags a single
          tortuous interval that the total would hide.

        Parameters
        ----------
        modified: bool
            If True (default) use the dimensionless
            :meth:`modified_tortuosity_index`; otherwise use
            :meth:`tortuosity_index`.
        target_md: float or None
            Reference depth for ``remaining``; defaults to total depth.
        **kwargs
            Passed through to the underlying index method.

        Returns
        -------
        dict
            ``{'md', 'total', 'remaining', 'local'}`` where ``md`` is the depth
            grid the profile is evaluated on (the maximum-curvature pre-processed
            grid when ``modified`` pre-processing is active).
        """
        if modified:
            d = self.modified_tortuosity_index(data=True, **kwargs)
            profile, md = d['mti'], d['survey'].md  # type: ignore[union-attr]
        else:
            d = self.tortuosity_index(data=True, **kwargs)
            profile, md = d['ti'], self.md
        views = tortuosity_views(profile, md, target_md=target_md)
        views['md'] = md
        return views

    def directional_difficulty_index(
        self, data: bool = False, depth_units: str = "meters", **kwargs: Any
    ) -> Union[float, np.ndarray]:
        """Directional Difficulty Index (DDI), IADC/SPE 59196 (Oag & Williams).

        ``DDI = log10(MD * AHD * cumulative-dogleg / TVD)``, computed in feet.
        See :func:`directional_difficulty_index` for the definition, units and
        validation notes.

        Parameters
        ----------
        data : bool
            False (default) -> the well DDI at TD (float); True -> the
            per-station DDI ``(n,)`` array.
        depth_units : str
            The length unit of the survey's md/n/e/tvd (default "meters").
        """
        return directional_difficulty_index(
            self, data=data, depth_units=depth_units, **kwargs
        )

    def maximum_curvature(
        self, dls_noise: float = 1.0,
        steering: Optional[Union[str, ArrayLike]] = None
    ) -> "Survey":
        """
        Create a well trajectory using the Maximum Curvature method.

        Parameters
        ----------
        survey: welleng.survey.Survey object
        dls_noise: float
            The additional Dog Leg Severity (DLS) in deg/30m used to calculate
            the curvature for the initial section of the survey interval.
        steering: {'slide', 'rotary'}, or (,n) array-like of those / bool
            The slide/rotary mode of each leg - a physical drilling property that
            is *not* inferable from the survey (inclination, azimuth, measured
            depth); it is either a single value applied to every leg, or one entry
            per survey station (the mode of the leg arriving at that station):

            - ``'slide'`` - the leg was steered by sliding a bent motor at an
              oriented toolface. The extra ``dls_noise`` curvature is applied in
              the surveyed toolface, giving a **directional** deflection (the
              survey-interval error has a consistent sign - the well lands
              shallower).
            - ``'rotary'`` - the leg was drilled rotating (RSS or rotary hold).
              The toolface averages out over rotation, so no directional
              deflection is applied (the leg keeps its minimum-curvature path);
              the survey-interval error there is *random*, not directional.

            A boolean array is read as ``True == slide``. **Defaults to**
            ``'slide'`` - the conservative choice, since folding a directional
            bias into a symmetric (rotary) treatment would under-state the error;
            **rotary is therefore opt-in** and must be positively declared. Falls
            back to ``Survey.steering`` when the argument is left as ``None``.

        Returns
        -------
        survey_new: welleng.Survey.survey object
            A revised survey object calculated using the Minimum Curvature
            method with updated survey positions and additional mid-point
            stations.

        Raises
        ------
        ValueError
            If an array is given whose length does not match the number of survey
            stations.
        """
        # slide/rotary mode per leg. Default 'slide' (conservative - the
        # directional bias is included); rotary is opt-in and must be declared,
        # because randomising a directional bias under-states the error.
        mode = steering if steering is not None else self.steering
        if mode is None:
            mode = 'slide'
        if isinstance(mode, str):
            mode = np.full(len(self.md), mode)
        mode = np.asarray(mode)
        if mode.shape[0] != len(self.md):
            raise ValueError(
                "steering must have one entry per survey station "
                f"({len(self.md)}); got {mode.shape[0]}."
            )
        if mode.dtype.kind in ('U', 'S', 'O'):
            is_slide = np.array([str(m).lower() != 'rotary' for m in mode])
        else:
            is_slide = mode.astype(bool)

        # Apply the DLS increment only on slide legs; rotary legs stay at the
        # surveyed DLS (i.e. minimum curvature - no directional deflection).
        dls_noise_arr = np.where(is_slide, dls_noise, 0.0)

        dls_effective = self.dls + dls_noise_arr
        # dls_effective == 0 on a rotary hold (no surveyed curvature, no added
        # noise) -> infinite radius / straight leg; the divide is expected.
        with np.errstate(divide='ignore'):
            radius_effective = radius_from_dls(dls_effective)

        dogleg1 = (
            (self.delta_md / radius_effective) / 2
        )

        radius_effective = np.where(
            dogleg1 > np.pi,
            self.delta_md * 4 / (2 * np.pi),
            radius_effective
        )

        # Each leg's mid-station is the end of an arc of swept angle dogleg1,
        # transformed by the leg toolface and the start-station orientation.
        # Only the arc end-vector and arc length (dogleg * radius) are needed
        # (the new Survey recomputes positions by minimum curvature), so this is
        # vectorised over all legs rather than calling get_arc per station.
        dl = dogleg1[1:]
        # arc end-vector in the local arc frame: [sin(dogleg), 0, cos(dogleg)]
        local_vec = np.column_stack((np.sin(dl), np.zeros_like(dl), np.cos(dl)))
        inc_azi = get_angles(self.vec_nev[:-1], nev=True)
        euler = np.column_stack((self.toolface[:-1], inc_azi[:, 0], inc_azi[:, 1]))
        vec_new = R.from_euler('zyz', euler, degrees=False).apply(local_vec)
        inc_azi_new = np.degrees(get_angles(vec_new, nev=True))
        # a mid-station in vertical hole keeps the azimuth stated above it
        inc_azi_new[:, 1] = np.where(
            np.hypot(vec_new[:, 0], vec_new[:, 1]) < VERTICAL_TOL,
            self.azi_grid_deg[:-1], inc_azi_new[:, 1])

        _survey_new = np.column_stack((
            # mid-station MD = leg start + half the leg (arc length dogleg*radius
            # == delta_md/2 analytically; computed directly to stay finite when a
            # rotary hold leg has an infinite radius).
            self.md[:-1] + self.delta_md[1:] / 2,
            inc_azi_new[:, 0],
            inc_azi_new[:, 1],
        ))

        survey_new = np.zeros(shape=(len(_survey_new) * 2 + 1, 3))
        survey_new[:-1] = np.stack(
            (self.survey_deg[:-1].T, _survey_new.T),
            axis=1
        ).T.reshape(-1, 3)
        survey_new[-1] = self.survey_deg[-1]

        sh = grid_header(self.header)

        # Create a new Survey instance
        survey = Survey(
            md=survey_new[:, 0],
            inc=survey_new[:, 1],
            azi=survey_new[:, 2],
            header=sh,
            start_xyz=self.start_xyz,
            start_nev=self.start_nev
        )

        # Update the interpolated property to keep track of the original survey
        # stations.
        survey.interpolated = np.full_like(survey.md, True)
        survey.interpolated[::2] = self.interpolated

        return survey

    def torsion(self) -> np.ndarray:
        """Geometric torsion ``τ`` per station (radians per unit length).

        The helical rate of the wellpath — the rate at which the osculating-plane
        normal (``self.normals``, i.e. the Serret-Frenet binormal direction) rotates
        along the trajectory. **Zero on a planar (2D) trajectory**; nonzero only where
        the well turns out of plane. This is a geometric property of the path and is
        distinct from mechanical drillstring twist.

        Discrete form (Mitchell & Samuel 2009, SPE-105068-PA, Eq. 17):

            τ_j = arccos(b_{j-1} · b_j) / Δs_j

        with ``b`` the unit osculating-plane normal and ``Δs_j`` the central
        measured-depth spacing about station ``j``. This is the same normal-vector
        continuity the (modified) tortuosity index uses — a section of constant normal
        is planar and has zero torsion.

        Returns
        -------
        torsion : ndarray of shape (n,)
            Per-station geometric torsion (rad/unit length), aligned to ``self.md``.
            The two end stations (undefined) and any straight-hold sections (undefined
            osculating plane) are set to 0.

        Notes
        -----
        Consumers (e.g. the stiff-string T&D 3D contact terms, SPE-105068-PA Eq. 20)
        should prefer a smooth (spline) trajectory: a minimum-curvature survey gives a
        bending-moment discontinuity at stations (App. F), so torsion evaluated on raw
        min-curve stations is a station-spaced approximation.
        """
        b = self.normals                                    # (n-1, 3) unit osculating normals
        dot = np.clip(np.sum(b[:-1] * b[1:], axis=1), -1.0, 1.0)   # (n-2,)
        ang = np.arccos(dot)
        with np.errstate(divide='ignore', invalid='ignore'):
            ds = (self.md[2:] - self.md[:-2]) / 2.0         # central spacing at stations 1..n-2
            tau_interior = ang / ds
        torsion = np.zeros(len(self.md), dtype=float)
        torsion[1:-1] = np.nan_to_num(tau_interior, nan=0.0, posinf=0.0, neginf=0.0)
        return torsion

    def curvature_rate(self) -> np.ndarray:
        """Rate of change of curvature ``dκ/ds`` per station (rad per unit length²).

        The along-hole derivative of curvature ``κ = dogleg / Δmd``. With the torsion
        term it completes the 3D stiff-string contact force (SPE-105068-PA, Eq. 20:
        the ``EI·τ·dκ/ds`` binormal term). Zero on a constant-curvature (constant-DLS)
        section.

        Discrete form (SPE-105068-PA, Eq. 18): ``(κ_{j+1} − κ_j) / (s_{j+1} − s_j)``.

        Returns
        -------
        dkappa_ds : ndarray of shape (n,)
            Per-station ``dκ/ds`` aligned to ``self.md``; the final station (undefined
            forward difference) is 0.
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            kappa = np.where(self.delta_md > 0, self.dogleg / self.delta_md, 0.0)
            dk = np.diff(kappa)
            ds = np.diff(self.md)
            rate = np.where(ds > 0, dk / ds, 0.0)
        dkappa_ds = np.zeros(len(self.md), dtype=float)
        dkappa_ds[:-1] = np.nan_to_num(rate, nan=0.0, posinf=0.0, neginf=0.0)
        return dkappa_ds


def modified_tortuosity_index(
    survey: "Survey", rtol: float = 1.0, dls_tol: Optional[float] = 1e-3,
    data: bool = False, **kwargs: Any
) -> Union[np.ndarray, dict]:
    """
    Calculate the Modified Tortuosity Index (MTI): a native-3D, dimensionless
    variant of the Tortuosity Index (TI) of Ashok et al. ([IADD presentation](https://www.iadd-intl.org/media/files/files/47d68cb4/iadd-luncheon-february-22-2018-v2.pdf))
    and D'Angelo et al. (SPE/IADC-194099-MS).

    The trajectory is split into curve-turn / hold sections in 3D via
    normal-vector continuity (see :func:`_get_ti_data`). Each section's
    ``(L_cs / L_xs - 1)`` term is divided by its arc length ``L_cs`` and the
    running sum is scaled by ``n / (n + 1)`` and the curve length ``L_c``,
    making the result independent of the unit of length. ``L_cs`` is the
    along-hole (arc) distance from the section start to each station and
    ``L_xs`` the corresponding straight-line (chord) distance.

    Note: "MTI" here is the *Modified* Tortuosity Index; in SPE/IADC-194099-MS
    "MTI" is the unrelated *Mapped* Tortuosity Index.

    Parameters
    ----------
    survey : welleng.survey.Survey
    rtol : float
        Relative tolerance for normal-vector continuity (also used as atol).
    dls_tol : float or None
        If not None, also require dogleg-severity continuity within this
        tolerance.
    data : bool
        If True, return a dict of intermediate properties.
    **kwargs
        ``coeff`` (unit conversion, default 1.0) and ``kappa`` (scale factor,
        default 1) may be overridden.

    Returns
    -------
    mti : ndarray or dict
    """
    # set default params
    coeff = kwargs.get('coeff', 1.0)  # length-unit conversion (1.0 -> as-is)
    # honour the correctly-spelled 'kappa'; fall back to the legacy 'kapa' typo
    kappa = kwargs.get('kappa', kwargs.get('kapa', 1))

    continuous, starts, mds, locs, n_sections, n_sections_arr = _get_ti_data(
        survey, rtol, dls_tol
    )

    l_cs = (
        survey.md[1:] - mds[n_sections_arr - 1]
    ) / coeff
    l_xs = np.linalg.norm(
        survey.pos_nev[1:]
        - np.array(locs)[n_sections_arr - 1],
        axis=1
    ) / coeff
    b = (
        (l_cs / l_xs) - 1
    ) / l_cs

    a = _accumulate_sections(b, n_sections_arr)

    mti = np.hstack((
        np.array([0.0]),
        (
            # 1
            (n_sections_arr / (n_sections_arr + 1))
            * (kappa * ((survey.md[1:] - survey.md[0]) / coeff))
            # * (kappa / (np.cumsum(survey.dogleg)[1:] + 1))
            * a
        )
    ))

    if data:
        return {
            'continuous': continuous, 'starts': starts, 'mds': mds,
            'locs': locs, 'n_sections': n_sections,
            'n_sections_arr': n_sections_arr, 'l_cs': l_cs, 'l_xs': l_xs,
            'mti': mti, 'survey': survey
        }

    return mti


def tortuosity_index(
    survey: "Survey", rtol: float = 0.01, dls_tol: Optional[float] = None,
    data: bool = False, **kwargs: Any
) -> Union[np.ndarray, dict]:
    """
    Calculate the Tortuosity Index (TI), a native-3D variant of the method of
    Ashok et al. ([IADD presentation](https://www.iadd-intl.org/media/files/files/47d68cb4/iadd-luncheon-february-22-2018-v2.pdf))
    and D'Angelo et al. (SPE/IADC-194099-MS).

    The trajectory is split into curve-turn / hold sections in 3D via
    normal-vector continuity (see :func:`_get_ti_data`); each section's
    ``(L_cs / L_xs - 1)`` term is accumulated, scaled by ``n / (n + 1)`` and
    normalized by ``1 / L_c``, then by ``kappa`` (1e7 per SPE/IADC-194099-MS).
    ``L_cs`` is the along-hole (arc) distance from the section start to each
    station and ``L_xs`` the corresponding straight-line (chord) distance.

    TI is *not* dimensionless: the result scales with the unit of length, so
    ``coeff`` defaults to 0.3048 to express ``L_c`` in feet and match the
    published reference ranges. See :func:`modified_tortuosity_index` for the
    dimensionless variant.

    Parameters
    ----------
    survey : welleng.survey.Survey
    rtol : float
        Relative tolerance for normal-vector continuity (also used as atol).
    dls_tol : float or None
        If not None, also require dogleg-severity continuity within this
        tolerance.
    data : bool
        If True, return a dict of intermediate properties.
    **kwargs
        ``coeff`` (unit conversion, default 0.3048 -> feet) and ``kappa``
        (scale factor, default 1e7) may be overridden.

    Returns
    -------
    ti : ndarray or dict
    """
    # set default params
    coeff = kwargs.get('coeff', 0.3048)  # length-unit conversion (-> feet)
    # honour the correctly-spelled 'kappa'; fall back to the legacy 'kapa' typo
    kappa = kwargs.get('kappa', kwargs.get('kapa', 1e7))

    continuous, starts, mds, locs, n_sections, n_sections_arr = _get_ti_data(
        survey, rtol, dls_tol
    )

    l_cs = (survey.md[1:] - mds[n_sections_arr - 1]) / coeff
    l_xs = np.linalg.norm(
        survey.pos_nev[1:]
        - np.array(locs)[n_sections_arr - 1],
        axis=1
    ) / coeff
    b = (
        (l_cs / l_xs) - 1
    )

    a = _accumulate_sections(b, n_sections_arr)

    ti = np.hstack((
        np.array([0.0]),
        (
            (n_sections_arr / (n_sections_arr + 1))
            * (kappa / ((survey.md[1:] - survey.md[0]) / coeff))
            * a
        )
    ))

    if data:
        return {
            'continuous': continuous, 'starts': starts, 'mds': mds,
            'locs': locs, 'n_sections': n_sections,
            'n_sections_arr': n_sections_arr, 'l_cs': l_cs, 'l_xs': l_xs,
            'ti': ti
        }

    return ti


def tortuosity_views(
    profile: ArrayLike, md: ArrayLike, target_md: Optional[float] = None
) -> dict:
    """Derive total, remaining and local readings from a tortuosity profile.

    Parameters
    ----------
    profile: array_like
        A per-station tortuosity index profile (TI or MTI), monotonic
        non-decreasing.
    md: array_like
        Measured depth at each station, same length as ``profile``.
    target_md: float or None
        Reference depth for the ``remaining`` calculation; defaults to the last
        station (total depth).

    Returns
    -------
    dict
        ``total`` (float, the profile value at ``target_md`` / end),
        ``remaining`` (ndarray, ``total`` minus the profile — what is left to
        accumulate from each station), ``local`` (ndarray, the along-hole
        gradient ``d(profile)/d(md)`` — the rate of tortuosity accumulation).
    """
    profile = np.asarray(profile, dtype=float)
    md = np.asarray(md, dtype=float)
    end = (
        float(profile[-1]) if target_md is None
        else float(np.interp(target_md, md, profile))
    )
    return {
        'total': end,
        'remaining': end - profile,
        'local': np.gradient(profile, md),
    }


def directional_difficulty_index(
    survey: "Survey", data: bool = False, depth_units: str = "meters",
    **kwargs: Any
) -> Union[float, np.ndarray]:
    """Directional Difficulty Index (DDI).

    IADC/SPE 59196 "The Directional Difficulty Index - A New Approach to
    Performance Benchmarking", Oag & Williams (2000):

        DDI = log10( MD * AHD * Tortuosity / TVD )

    where ``AHD`` is the along-hole displacement (horizontal departure,
    ``sqrt(N**2 + E**2)`` at the station) and ``Tortuosity`` is the cumulative
    absolute dogleg angle (total curvature imposed on the wellbore) in degrees.

    Units: DDI is **not** dimensionless -- ``MD * AHD / TVD`` carries a length
    unit -- so it is conventionally computed in FEET (the paper's basis, target
    range ~5-8). Declare the survey's length unit via ``depth_units`` (welleng's
    ``Survey.unit`` is not a reliable length label) and DDI converts to feet, so
    the same well in metres or feet gives the same DDI.

    Validation: SPE-59196 gives its results graphically (Figs 7-12: DDI vs
    MD/inclination/AHD for designer J- and S-wells; Fig 13 field wells with DDI
    6.31-6.84; Fig 14 bands <6 / 6.0-6.4 / 6.4-6.8 / >6.8). A build-and-hold
    J-well family reproduces the published RANGE (~5-7.6) and the increasing
    trend with departure/inclination, and realistic ERD wells fall in the field
    band. Exact per-well numbers need the designer wells' precise geometry
    (given only as plots) and the paper's tortuosity is under-specified, so this
    uses the standard cumulative-dogleg reading -- a DIFFERENT tortuosity from
    :func:`tortuosity_index` (a normalized 3D index).

    Parameters
    ----------
    survey : welleng.survey.Survey
    data : bool
        If False (default) return the well DDI at TD (a float). If True return
        the DDI at every survey station (an ``(n,)`` array).
    depth_units : str
        The length unit the survey's md/n/e/tvd are in (default "meters").

    Returns
    -------
    float or (n,) numpy.ndarray
        The DDI at TD, or the per-station DDI array when ``data=True``.
    """
    # length conversion factor: survey unit -> feet (MD*AHD/TVD is a length)
    to_ft = (1.0 * ureg(depth_units)).to("ft").m
    ahd = np.linalg.norm((survey.n, survey.e), axis=0)
    tortuosity = np.cumsum(np.abs(np.degrees(survey.dogleg)))
    with np.errstate(divide='ignore', invalid='ignore'):
        ddi = np.nan_to_num(
            np.log10(survey.md * ahd * tortuosity / survey.tvd * to_ft),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
    return ddi if data else float(ddi[-1])


def _accumulate_sections(
    b: ArrayLike, n_sections_arr: np.ndarray
) -> np.ndarray:
    """Per-section cumulative sum used by the tortuosity indices.

    Returns ``a`` where ``a[k] = b[k] + (sum of each prior section's final b)``,
    i.e. each station's section contribution plus the running total of every
    completed section. This is the vectorized (O(n)) equivalent of the
    per-section carry loop (which was O(sections * n) because it masked the full
    array once per section).

    ``n_sections_arr`` is the per-station section index and must be
    non-decreasing (stations in measured-depth order, as produced by
    :func:`_get_ti_data`).
    """
    b = np.asarray(b, dtype=float)
    if b.size == 0:
        return b.copy()
    # last index of each contiguous section run
    run_last = np.concatenate((
        np.where(np.diff(n_sections_arr) != 0)[0],
        [b.size - 1]
    ))
    # carry into each run = cumulative sum of the previous runs' final b
    carry_per_run = np.concatenate(([0.0], np.cumsum(b[run_last])[:-1]))
    run_sizes = np.diff(np.concatenate(([-1], run_last)))
    return b + np.repeat(carry_per_run, run_sizes)


def _get_ti_data(
    survey: "Survey", rtol: float, dls_tol: Optional[float] = None
) -> tuple:
    """Sectionize a survey into curve-turn / hold sections for the TI/MTI.

    A section is continuous while successive stations share the same normal
    vector (``vec_i x vec_j``, NaN for straight holds) within ``rtol`` and,
    optionally, the same dogleg severity within ``dls_tol``. Hold (straight)
    sections are treated as discrete sections with arc length == chord length.

    Parameters
    ----------
    survey : welleng.survey.Survey
    rtol : float
        Relative (and absolute) tolerance for normal-vector continuity.
    dls_tol : float or None
        If not None, also require dogleg-severity continuity within this
        tolerance.

    Returns
    -------
    continuous : ndarray of bool
        Per-station continuity flags.
    starts : ndarray of int
        Station indices at which each section starts (always includes 0).
    mds : ndarray of float
        Measured depth at each section start.
    locs : ndarray
        NEV position at each section start.
    n_sections : ndarray of int
        1-based section numbers.
    n_sections_arr : ndarray of int
        Section number for each station (from ``survey.md[1:]``).
    """
    if dls_tol is None:
        dls_continuity = np.full(len(survey.dls) - 2, True)
    else:
        dls_continuity = np.isclose(
            survey.dls[1:-1],
            survey.dls[2:],
            equal_nan=True,
            rtol=dls_tol,
            atol=rtol
        )
    continuous = np.all((
        np.all(
            np.isclose(
                survey.normals[:-1],
                survey.normals[1:],
                equal_nan=True,
                rtol=rtol, atol=rtol
            ), axis=-1
        ),
        dls_continuity
    ), axis=0)

    starts = np.concatenate((
        np.array([0]),
        np.where(continuous == False)[0] + 1,
    ))

    mds = survey.md[starts]
    locs = survey.pos_nev[starts]
    n_sections = np.arange(1, len(starts) + 1, 1)  # grid-lint: ok section counter
    n_sections_arr = np.searchsorted(mds, survey.md[1:])

    return (
        continuous, starts, mds, locs, n_sections, n_sections_arr
    )


class TurnPoint:
    """A control point in a well plan, representing a hold or curve section.

    Used when discretizing a survey into sections for export to planning
    software (e.g. Landmark COMPASS .wbp format).
    """

    def __init__(
        self,
        md: Optional[float] = None,
        inc: Optional[float] = None,
        azi: Optional[float] = None,
        build_rate: Optional[float] = None,
        turn_rate: Optional[float] = None,
        dls: Optional[float] = None,
        toolface: Optional[float] = None,
        method: Optional[str] = None,
        target: Optional[Any] = None,
        tie_on: bool = False,
        location: Optional[list] = None
    ) -> None:
        """Initialize a TurnPoint.

        Parameters
        ----------
        md : float or None
            Measured depth.
        inc : float or None
            Inclination in degrees.
        azi : float or None
            Azimuth in degrees.
        build_rate : float or None
            Build rate in deg per unit length.
        turn_rate : float or None
            Turn rate in deg per unit length.
        dls : float or None
            Dogleg severity.
        toolface : float or None
            Toolface angle in degrees.
        method : str or None
            Planning method code (e.g. ``"920"`` for minimum curvature).
        target : object or None
            Associated target, if any.
        tie_on : bool
            Whether this is the tie-on point.
        location : list or None
            Position as ``[x, y, z]``.
        """
        self.md = md
        self.inc = inc
        self.azi = azi
        self.build_rate = build_rate
        self.turn_rate = turn_rate
        self.dls = dls
        self.toolface = toolface
        self.method = method
        self.target = target
        self.tie_on = tie_on
        self.location = location


def derived_header(header: "SurveyHeader", **fields: Any) -> "SurveyHeader":
    """A copy of ``header`` with ``fields`` set; the original is not modified.

    For building a survey from another one with some header values changed.
    Setting them on the original header instead would change the survey it
    belongs to.
    """
    h = copy.deepcopy(header)
    for name, value in fields.items():
        setattr(h, name, value)
    return h


def grid_header(header: "SurveyHeader") -> "SurveyHeader":
    """A copy of ``header`` whose azimuths are grid-referenced.

    For a survey DERIVED from another whose angles are already on grid
    (``azi_grid_rad``): building it on the original header would apply the
    grid convergence a second time. The ``vertical_section_azimuth`` is turned
    to grid with it, so the vertical section keeps its direction. The original
    header is not modified.
    """
    section = header.vertical_section_azimuth
    if section is not None:
        if header.azi_reference == "true":
            section = section - header.convergence
        elif header.azi_reference == "magnetic":
            section = section - header.convergence + header.declination  # type: ignore[operator]
    return derived_header(
        header, azi_reference="grid", vertical_section_azimuth=section
    )


def _azi_from_grid(azi_grid_rad: ArrayLike, header: "SurveyHeader") -> np.ndarray:
    """Grid azimuths (radians) on the north that ``header`` references.

    For a survey DERIVED from another that keeps its header: the header's
    ``azi_reference`` and ``vertical_section_azimuth`` stay as they were given.
    """
    azi = np.asarray(azi_grid_rad, dtype=float)
    if header.azi_reference == "grid":
        return azi
    azi = azi + header.convergence
    if header.azi_reference == "magnetic":
        azi = azi - header.declination  # type: ignore[operator]
    return azi


def _azi_on_reference(survey: "Survey", azi_reference: str) -> np.ndarray:
    """A survey's azimuths (radians) on "grid", "true" or "magnetic" north."""
    return {
        "grid": survey.azi_grid_rad,
        "true": survey.azi_true_rad,
        "magnetic": survey.azi_mag_rad,
    }[azi_reference]


def get_node(
    survey: "Survey", idx: int, interpolated: bool = False
) -> Node:
    """Extract a Node from a survey at a given index.

    Parameters
    ----------
    survey : Survey
        A Survey object.
    idx : int
        Index of the survey station.
    interpolated : bool
        Whether this station was interpolated.

    Returns
    -------
    Node
        A Node with position, vector, and MD from the survey station.
    """
    node = Node(
        pos=[survey.n[idx], survey.e[idx], survey.tvd[idx]],
        vec=survey.vec_nev[idx].tolist(),
        azi=survey.azi_grid_rad[idx],
        degrees=False,
        md=survey.md[idx],
        unit=survey.unit,
        nev=True,
        interpolated=interpolated
    )
    return node


def interpolate_mds(survey: "Survey", md: ArrayLike) -> "Survey":
    """
    Interpolates a survey at an array of measured depths, returning a new
    `welleng.survey.Survey` object that includes the original survey stations
    plus the requested (interpolated) measured depths.

    This is a vectorized equivalent of looping the scalar `interpolate_md`.
    Any requested depth that coincides with an existing survey station is
    dropped (the station is already present in the output).

    Parameters
    ----------
        survey: welleng.survey.Survey
            A survey object with at least two survey stations.
        md: (,n) list or array of floats
            The measured depths of the points of interest.

    Returns
    -------
        survey_interpolated: welleng.survey.Survey object
    """
    md = np.array(md)
    # drop requested depths that coincide with existing stations
    # (np.setdiff1d returns a sorted, unique array)
    md = np.setdiff1d(md, survey.md)

    if md.size == 0:
        # Every requested depth is already a survey station, so there is
        # nothing to interpolate and the survey itself is the answer. This is
        # a routine input, not a degenerate one -- asking for the stations of
        # a regular survey hits it exactly.
        survey_interpolated = copy.deepcopy(survey)
        survey_interpolated.interpolated = np.zeros(len(survey.md), dtype=bool)
        return survey_interpolated

    assert md[0] >= survey.md[0], "The shortest md is not within the survey"
    assert md[-1] <= survey.md[-1], "The largest md is beyond the survey"

    return _interpolate_surveys(survey, md)


def interpolate_md(survey: "Survey", md: float) -> Optional["Survey"]:
    """
    Interpolates a survey at a given measured depth.

    Returns ``None`` when ``md`` lies outside the survey -- above the first
    station or beyond the last. There is no extrapolation at either end.
    """
    if md < survey.md[0]:
        return None  # above the first station: nothing was surveyed there

    # get the closest survey stations
    idx = np.searchsorted(survey.md, md, side="left") - 1

    if idx >= len(survey.md) - 1:
        return None  # md is at or beyond the end of the survey

    if idx < 0:
        idx = 0  # type: ignore[assignment]
        x = 0

    else:
        x = md - survey.md[idx]

    return _interpolate_survey(survey, x=x, index=idx)  # type: ignore[arg-type]


def _interpolate_survey(
    survey: "Survey", x: float = 0, index: int = 0
) -> "Survey":
    """
    Interpolates a point distance x between two survey stations
    using minimum curvature.

    Parameters
    ----------
        survey: welleng.Survey
            A survey object with at least two survey stations.
        x: float
            Length along well path from indexed survey station to
            perform the interpolate at. Must be less than length
            to the next survey station.
        index: int
            The index of the survey station from which to interpolate
            from.

    Returns
    -------
        survey: welleng.Survey
            A survey object consisting of the two survey stations
            between which the interpolation has been made (index 0 and
            2), with the interpolated station between them (index 1)

    """
    index = _ensure_int_or_float(index, int)  # type: ignore[assignment]
    x = _ensure_int_or_float(x, float)

    assert index < len(survey.md) - 1, "Index is out of range"

    # Interpolated inc/azi via the inherited MinCurve arc interpolation -- Survey
    # IS a MinCurve, so this is the single source of the arc tangent (no
    # duplicated tangent maths here). azi is grid-referenced (MinCurve was built
    # on azi_grid_rad).
    _, inc, azi = survey.interpolate(survey.md[index] + x, angles=True)

    mult = x / (survey.delta_md[index + 1])

    cov_nev = None if survey.cov_nev is None else (
        survey.cov_nev[index]
        + (
            np.full(shape=(1, 3, 3), fill_value=mult)
            * (survey.cov_nev[index+1] - survey.cov_nev[index])
        )
    ).reshape(3, 3)

    sh = grid_header(survey.header)

    s = Survey(
        md=np.array(
            [survey.md[index], survey.md[index] + x],
            dtype='float64'
        ),
        inc=np.array([survey.inc_rad[index], inc]),
        azi=np.array([survey.azi_grid_rad[index], azi]),
        cov_nev=(
            None if cov_nev is None
            else np.array([survey.cov_nev[index], cov_nev])  # type: ignore[index]
        ),
        start_xyz=np.array([survey.x, survey.y, survey.z]).T[index],
        start_nev=np.array([survey.n, survey.e, survey.tvd]).T[index],
        header=sh,
        deg=False,
        unit=sh.depth_unit,  # type: ignore[arg-type]
    )

    interpolated = False if any((
        x == 0,
        x == survey.md[index + 1] - survey.md[index]
     )) else True
    s.interpolated = [False, interpolated]

    return s


def _interpolate_node(survey: "Survey", x: float = 0, index: int = 0) -> Node:
    """The Node at distance ``x`` past station ``index``.

    Position and angles both come from :meth:`MinCurve.interpolate` -- the arc
    displacement from station ``index`` is added to that station's stored
    ``n, e, tvd`` -- so no intermediate two-station Survey is built. Agrees
    with the previous two-station route: directions bit-identical, positions
    within 2.4 ulp on the ISCWSA 11-well set and synthetic builds. Near a pi
    dogleg the half-angle position loses precision as ~``1/cos(theta/2)**2``
    (see :meth:`MinCurve.interpolate`); at 177 deg it is ~1e-12 m, about twice
    the previous route's error.
    """
    index = _ensure_int_or_float(index, int)  # type: ignore[assignment]
    x = _ensure_int_or_float(x, float)

    assert index < len(survey.md) - 1, "Index is out of range"

    md = survey.md[index] + x
    pos, inc, azi = survey.interpolate(md, angles=True)
    vec_nev = get_vec(inc, azi, deg=False, nev=True)

    interpolated = not (x == 0 or x == survey.md[index + 1] - survey.md[index])

    return Node(
        pos=_anchored_nev(survey, pos, index, x).tolist(),
        vec=np.asarray(vec_nev).reshape(-1)[:3].tolist(),
        azi=azi,
        degrees=False,
        md=float(md),
        unit=survey.header.depth_unit,
        nev=True,
        interpolated=interpolated,
    )


def _interpolate_surveys(survey: "Survey", md: np.ndarray) -> "Survey":
    """
    Interpolate the survey at several measured depths and return a new Survey
    of the original stations plus the interpolated ones. Vectorized equivalent
    of `_interpolate_survey`.

    Parameters
    ----------
        survey: welleng.Survey
            A survey object with at least two survey stations.
        md: (,n) array of floats
            The measured depths of the points of interest, inside the survey.
            Assumes that no value in md is already in survey.md.

    Returns
    -------
        survey_interpolated: welleng.survey.Survey object
            Note that an `interpolated` property is added indicating if the
            survey station is interpolated (True) or not (False).
    """
    # inc/azi from the one arc kernel (MinCurve.interpolate, Rodrigues tangent);
    # azi is grid-referenced because MinCurve was built on azi_grid_rad
    pos, inc, azi = survey.interpolate(md, angles=True)

    # Positions: the survey's own at its stations; between them, the arc
    # displacement from the bracketing station added to that station's position
    # -- the same rule as interpolate_md, so the two entry points agree.
    idx = np.clip(np.searchsorted(survey.md, md, side="left") - 1,
                  0, len(survey.md) - 2)
    nev_new = _anchored_nev(survey, np.atleast_2d(pos), idx, md - survey.md[idx])

    # merge the interpolated stations with the original stations and sort on md
    len_svy = len(survey.md)
    len_md = len(md)
    sorted_arr = np.zeros((6, len_svy + len_md))
    sorted_arr[0, 0:len_svy] = survey.md
    sorted_arr[0, len_svy:] = md
    sorted_arr[1, 0:len_svy] = survey.inc_rad
    sorted_arr[1, len_svy:] = inc
    sorted_arr[2, 0:len_svy] = survey.azi_grid_rad
    sorted_arr[2, len_svy:] = azi
    sorted_arr[3:, 0:len_svy] = survey.pos_nev.T
    sorted_arr[3:, len_svy:] = nev_new.T

    sorted_arr = sorted_arr[:, np.argsort(sorted_arr[0, :])]

    sh = grid_header(survey.header)

    survey_interpolated = Survey(
        md=sorted_arr[0, :],
        inc=sorted_arr[1, :],
        azi=sorted_arr[2, :],
        # positions are carried only if the source's were supplied; otherwise
        # the merged survey computes them (identical, from the same stations)
        n=sorted_arr[3] if survey.supplied_nev is not None else None,
        e=sorted_arr[4] if survey.supplied_nev is not None else None,
        tvd=sorted_arr[5] if survey.supplied_nev is not None else None,
        start_xyz=survey.start_xyz,
        start_nev=survey.start_nev,
        header=sh,
        deg=False,
        unit=sh.depth_unit,  # type: ignore[arg-type]
        error_model=None
    )

    was = getattr(survey, "interpolated", None)
    was = (np.zeros(len(survey.md), bool) if was is None
           else np.asarray(was, dtype=bool))
    survey_interpolated.interpolated = ~np.isin(survey_interpolated.md, survey.md)
    # a station of the source that was itself interpolated stays flagged
    survey_interpolated.interpolated[
        np.isin(survey_interpolated.md, survey.md[was])] = True

    # carry the wellbore radius from the preceding station; covariance at an
    # interpolated md from the single interior-covariance rule
    k = np.clip(np.searchsorted(survey.md, survey_interpolated.md, side="right") - 1,
                0, len(survey.md) - 1)
    survey_interpolated.radius = np.asarray(survey.radius)[k]
    if survey.cov_nev is not None:
        cov_nev = np.asarray(survey.cov_nev)[k].copy()         # stations: their own
        new = np.where(survey.md[k] != survey_interpolated.md)[0]
        for j in new:                  # cov_nev_at is one md in, one (3, 3) out
            cov_nev[j] = _interior_cov_nev(
                survey, int(k[j]), survey_interpolated.md[j] - survey.md[k[j]])
        survey_interpolated.cov_nev = cov_nev
        survey_interpolated.cov_hla = NEV_to_HLA(
            survey_interpolated.survey_rad,
            survey_interpolated.cov_nev
        )

    return survey_interpolated


def _interpolate_pos_nev(
    survey: "Survey", x: float, index: int
) -> np.ndarray:
    """
    Lightweight position-only interpolation: returns the NEV [N, E, TVD]
    position at distance ``x`` from ``survey[index]`` without constructing
    a Survey object.  Used as the inner cost function for closest-point
    optimisations in clearance calculations.

    The arc displacement comes from :meth:`MinCurve.interpolate` (the one arc
    kernel) and is added to station ``index``'s stored ``n, e, tvd``.
    """
    return _anchored_nev(survey, survey.interpolate(survey.md[index] + x), index, x)


def _interior_cov_nev(survey: "Survey", index: int, x: float) -> np.ndarray:
    """Covariance (3, 3) at distance ``x`` past station ``index``.

    The analytical ``ErrorModel.cov_nev_at`` when the survey carries an error
    model, or the covariance function a clearance attached to a sidetrack
    reference (``_cov_nev_at``, the model's re-zeroed at the KOP); otherwise
    linear interpolation of the station covariances by arc fraction. The ONE
    place this is decided: interpolate_mds and clearance both call it.
    """
    at = getattr(survey, "_cov_nev_at", None)
    if at is not None:
        return np.asarray(at(survey.md[index] + x)).reshape(3, 3)
    err = getattr(survey, "err", None)
    if err is not None:
        return err.cov_nev_at(survey.md[index] + x).reshape(3, 3)
    cov = survey.cov_nev
    dmd = survey.md[index + 1] - survey.md[index]
    mult = x / dmd if dmd else 0.0
    return (cov[index] + mult * (cov[index + 1] - cov[index])).reshape(3, 3)


def _anchored_nev(survey: "Survey", pos, index, x) -> np.ndarray:
    """N, E, TVD of a point a distance ``x`` past station ``index``, from its
    local (east, north, tvd) arc position ``pos``: station ``index``'s own
    position plus the arc displacement from it, through the survey's own
    georeferencing transform (grid scale factor included).

    Each leg is anchored on its OWN station. Where positions were supplied
    and differ from the minimum-curvature path (e.g. published values rounded
    to the centimetre), a leg's end therefore lands up to that difference
    away from the next station -- this is the anchoring the ISCWSA clearance
    validation data follow, and distributing the closure along the leg
    instead moved station separation factors three times further from the
    published values. ``x`` is accepted for a uniform signature.
    Scalar ``index`` with ``pos`` (3,), or arrays with ``pos`` (n, 3).
    """
    index = np.asarray(index)
    disp = (np.asarray(pos, dtype=float) - survey.poss[index]) @ survey._local_to_nev.T
    return survey.pos_nev[index] + disp


def tvd_turning_points(survey: "Survey") -> np.ndarray:
    """The measured depths at which the well's TVD turns (passes horizontal).

    Dimensionless geometry -- delegates to :meth:`MinCurve.tvd_turning_points`
    (Sawaryn & Thorogood 2005, SPE-84246-PA, Eq. 31). Kept as a module function
    for back-compatibility.
    """
    return MinCurve.tvd_turning_points(survey)


def _subarc_from_node_origin(
    survey: "Survey", node_origin: Node
) -> "Survey":
    """Two-station survey from ``node_origin`` to the survey station just
    ahead of it, so a TVD interpolation can be referenced to a previously
    interpolated point rather than to a survey station."""
    j = int(np.searchsorted(survey.md, node_origin.md, side="right"))  # type: ignore[call-overload]
    j = min(max(j, 1), len(survey.md) - 1)
    return Survey(
        md=[node_origin.md, survey.md[j]],
        inc=[node_origin.inc_rad, survey.inc_rad[j]],
        azi=[node_origin.azi_rad, survey.azi_grid_rad[j]],
        deg=False,
        start_nev=node_origin.pos_nev,  # type: ignore[arg-type]
    )


def interpolate_tvd(survey: "Survey", tvd: float, **kwargs: Any) -> list:
    """Interpolate a survey at a target true vertical depth.

    Reversal-robust: does *not* assume monotonic TVD. The survey is walked
    segment by segment; each minimum-curvature arc is split at its TVD turning
    point (where the well goes horizontal) into monotonic spans, and every
    crossing of the target TVD is solved for in closed form. **All** crossings
    are returned, sorted by measured depth.

    Method: Sawaryn & Thorogood (2005), "A Compendium of Directional
    Calculations Based on the Minimum Curvature Method" (SPE-84246-PA),
    *Interpolation at a Plane* (Eqs. 25-27 and Eq. 1) with the target plane
    horizontal, plus the *Turning Point* construction (Eq. 31) to segment each
    arc into monotonic-TVD spans. See also :func:`_arc_tvd_crossings` and
    :func:`_horizontal_tangent_delta`.

    Parameters
    ----------
    survey : Survey
        A Survey object.
    tvd : float
        The target true vertical depth.
    **kwargs
        node_origin : Node, optional
            Interpolate on the sub-arc that starts at this node (rather than a
            survey station), spanning to the next survey station. Used to
            reference the interpolation to a previously interpolated point.

    Returns
    -------
    list of Node
        Every crossing of ``tvd``, sorted by measured depth (normally a single
        element; an empty list if ``tvd`` is outside the well's TVD range).

    Notes
    -----
    Breaking change (welleng 0.15.0): this returns a ``list`` of Nodes instead
    of a single Node. On a monotonic well, ``interpolate_tvd(tvd)[0]`` recovers
    the previous single-crossing behaviour.
    """
    node_origin = kwargs.get('node_origin')
    if node_origin is not None:
        survey = _subarc_from_node_origin(survey, node_origin)

    # The crossing MDs are dimensionless geometry -> delegate to MinCurve.
    # Survey's absolute TVD = local poss TVD + start, so shift the target into
    # the local frame; then build the Nodes here (Survey owns datum/covariance).
    tol_md = 1e-6
    offset = survey.tvd[0] - survey.poss[0, 2]
    nodes, last_md = [], None
    for md in MinCurve.interpolate_tvd(survey, tvd - offset):
        if last_md is not None and abs(md - last_md) <= tol_md:
            continue
        idx = int(np.clip(
            np.searchsorted(survey.md, md, side="right") - 1,
            0, len(survey.md) - 2))
        x = md - survey.md[idx]
        interp = not (x <= tol_md or abs(x - survey.delta_md[idx + 1]) <= tol_md)
        node = _interpolate_node(survey, x=x, index=idx)
        node.interpolated = interp
        nodes.append(node)
        last_md = md

    return nodes


def slice_survey(
    survey: "Survey", start: int, stop: Optional[int] = None
) -> "Survey":
    """
    Take a slice from a welleng.survey.Survey object.

    Parameters
    ----------
    survey: welleng.survey.Survey object
    start: int
        The start index of the desired slice.
    stop: int (default: None)
        The stop index of the desired slice, else the remainder of
        the well bore TD is the default.

    Returns
    -------
    s: welleng.survey.Survey object
        A survey object of the desired slice is returned.
    """
    # Removing this start + 2 code - define this explicitly when making call
    # if stop is None:
    #     stop = start + 2
    md, inc, azi = survey.survey_rad[start:stop].T
    nevs = np.array([survey.n, survey.e, survey.tvd]).T[start:stop]
    n, e, tvd = nevs.T
    # vec = survey.vec[start:stop]

    # Handle `None` values:
    cov_hla = None if survey.cov_hla is None else survey.cov_hla[start:stop]
    cov_nev = None if survey.cov_nev is None else survey.cov_nev[start:stop]

    s = Survey(
        md=md,
        inc=inc,
        azi=_azi_from_grid(azi, survey.header),
        n=n,
        e=e,
        tvd=tvd,
        header=survey.header,
        radius=survey.radius[start:stop],
        cov_hla=cov_hla,
        cov_nev=cov_nev,
        start_nev=[n[0], e[0], tvd[0]],
        deg=False,
        unit=survey.unit,
    )

    s.error_model = survey.error_model

    return s


def _ensure_int_or_float(val: Any, required_type: type) -> int | float:
    if isinstance(val, np.ndarray):
        val = val[0]

    return required_type(val)


class SplitSurvey:
    """Split a survey into upper and lower station pairs for interval calculations.

    Provides paired arrays of inclinations, azimuths, vectors, and doglegs
    for consecutive survey stations.
    """

    def __init__(
        self,
        survey: "Survey",
    ) -> None:
        self.md1, self.inc1, self.azi1 = survey.survey_rad[:-1].T
        self.md2, self.inc2, self.azi2 = survey.survey_rad[1:].T
        self.delta_azi = self.azi2 - self.azi1
        self.delta_inc = self.inc2 - self.inc1

        self.vec1_xyz = survey.vec_xyz[:-1]
        self.vec1_nev = get_nev(self.vec1_xyz)
        self.vec2_xyz = survey.vec_xyz[1:]
        self.vec2_nev = get_nev(self.vec2_xyz)
        self.dogleg = survey.dogleg[1:]


def get_circle_radius(survey: "Survey", **targets: Any) -> tuple:
    """Compute curvature circle centers and endpoints for each survey interval.

    Parameters
    ----------
    survey : Survey
        A Survey object.
    **targets
        Reserved for future target data support.

    Returns
    -------
    tuple of ndarray
        Tuple of (starts, ends) arrays representing circle center positions
        and their corresponding survey station positions.
    """
    # TODO: add target data to sections
    ss = SplitSurvey(survey)

    b1 = np.cross(ss.vec1_nev, survey.normals)
    b2 = np.cross(ss.vec2_nev, survey.normals)
    nev = np.column_stack([survey.n, survey.e, survey.tvd])

    cc1 = (
        nev[:-1] - b1
        / np.linalg.norm(b1, axis=1).reshape(-1, 1)
        * survey.curve_radius[:-1].reshape(-1, 1)
    )
    cc2 = (
        nev[1:] - b2
        / np.linalg.norm(b2, axis=1).reshape(-1, 1)
        * survey.curve_radius[1:].reshape(-1, 1)
    )

    starts = np.vstack((cc1, cc2))
    ends = np.vstack((nev[:-1], nev[1:]))

    # n = 1

    return (starts, ends)


def get_sections(
    survey: "Survey", rtol: float = 1e-1, atol: float = 1e-1,
    dls_cont: bool = False, **targets: Any
) -> list:
    """
    Tries to discretize a survey file into hold or curve sections. These
    sections can then be used to generate a WellPlan object to generate a
    .wbp format file for import into Landmark COMPASS, thus converting a
    survey file to an editable well trajectory.

    Note that this is in development and only tested on output from planning
    software. In its current form it likely won't be too successful on
    "as drilled" surveys (but optimizing the tolerances may help).

    Parameters
    ----------
    survey: welleng.survey.Survey object
    rtol: float (default: 1e-1)
        The relative tolerance when comparing the normals using the
        numpy.isclose() function.
    atol: float (default: 1e-2)
        The absolute tolerance when comparing the normals using the
        numpy.isclose() function.
    dls_cont: bool
        Whether to explicitly check for dls continuity. May results in a
        larger number of control points but a trajectory that is a closer
        fit to the survey.
    **targets: list of Target objects
        Not supported yet...

    Returns
    -------
    sections : list of TurnPoint
        List of TurnPoint objects representing control points.
    """
    # it turns out that since the well is being split into "holds" and "turns"
    # that the method can always be "920", since even a hold can be expressed
    # as an [md, inc, azi]. This simplifies things greatly!

    METHOD = "920"  # the COMPASS method for minimum curvature

    # TODO: add target data to sections
    # ss = SplitSurvey(survey)

    # check for DLS continuity
    if not dls_cont:
        # dls_cont = [True] * (len(survey.dls) - 2)
        dls_cont = np.full(len(survey.dls) - 2, True)  # type: ignore[assignment]
    else:
        upper = np.around(survey.dls[1:-1], decimals=2)
        lower = np.around(survey.dls[2:], decimals=2)
        # dls_cont = [
        #     True if u == l else False
        #     for u, l in zip(upper, lower)
        # ]
        dls_cont = np.equal(upper, lower)  # type: ignore[assignment]

    continuous = np.all((  # type: ignore[arg-type]
        np.all(
            np.isclose(
                survey.normals[:-1],
                survey.normals[1:],
                rtol=rtol, atol=atol,
                equal_nan=True
            ), axis=-1
        ),
        dls_cont
    ), axis=0)

    starts = np.concatenate((
        np.array([0]),
        np.where(continuous == False)[0] + 1,
        np.array([len(survey.md) - 1])
    ))

    actions = ["hold"]
    actions.extend([
        "hold" if d == 0.0 else "curve"
        for d in survey.dogleg[starts[:-1] + 1]
    ])

    sections: list = []
    tie_on = True
    # for i, (s, e, a) in enumerate(zip(starts, ends, actions)):
    for i, (s, a) in enumerate(zip(starts, actions)):
        md = survey.md[s]
        inc = survey.inc_deg[s]
        azi = survey.azi_grid_deg[s]
        x = survey.e[s]
        y = survey.n[s]
        z = -survey.tvd[s]
        location = [x, y, z]

        # target = ""
        if survey.unit == 'meters':
            denominator = 30
        else:
            denominator = 100

        if a == "hold" or tie_on or i == 0:
            dls = 0.0
            toolface = 0.0
            build_rate = 0.0
            turn_rate = 0.0
            method = METHOD
        else:
            # COMPASS appears to look back, i.e. at a design point in the
            # well plan it looks back to what the dls and toolface was
            # required to get to that point, so need to give it the data from
            # the previous start point.
            lb = starts[i - 1]
            method = METHOD
            dls = survey.dls[s]
            toolface = abs(np.degrees(survey.toolface[starts[i - 1]]))

            azi_p = sections[-1].azi
            if azi - azi_p < -180:
                coeff = 1
            elif azi - azi_p > 180:
                coeff = -1
            else:
                with np.errstate(all='ignore'):
                    coeff = (azi - azi_p) / abs(azi - azi_p)
            if np.isnan(coeff):
                coeff = 1

            if survey.inc_rad[lb] == 0.0:
                # from vertical the toolface is a direction: its own sign
                toolface = np.degrees(survey.toolface[lb])
            else:
                toolface *= coeff

            # looks like the toolface is in range -180 to 180 in the .wbp file
            # toolface = toolface - 360 if toolface > 180 else toolface
            delta_md = md - survey.md[lb]

            # TODO: should sum this line by line to avoid issues with long
            # sections
            build_rate = abs(
                (survey.inc_deg[s] - survey.inc_deg[lb])
                / delta_md * denominator
            )

            # TODO: should sum this line by line to avoid issues with long
            # sections need to be careful with azimuth straddling north
            delta_azi_1 = survey.azi_grid_deg[s] - survey.azi_grid_deg[lb]
            if delta_azi_1 < -180:
                delta_azi_1 += 360
            if delta_azi_1 > 180:
                delta_azi_1 -= 360

            delta_azi_2 = 360 - delta_azi_1
            delta_azi = min(delta_azi_1, delta_azi_2)

            delta_azi = delta_azi_1
            turn_rate = delta_azi / delta_md * denominator

        section = TurnPoint(
            md=md,
            inc=inc,
            azi=azi,
            build_rate=build_rate,
            turn_rate=turn_rate,
            dls=dls,
            toolface=toolface,
            method=method,
            target=None,
            tie_on=tie_on,
            location=location
        )

        sections.append(section)

        # Repeat the first section so that creating .wbp works
        if tie_on:
            section.method = '2'
            sections.append(section)
            sections[-1].tie_on = False

        tie_on = False

    return sections


def get_unit(unit: str) -> Optional[str]:
    """Normalize a unit string to ``'meters'`` or ``'feet'``.

    Parameters
    ----------
    unit : str
        Input unit string (e.g. ``'m'``, ``'meters'``, ``'ft'``, ``'feet'``).

    Returns
    -------
    str or None
        ``'meters'``, ``'feet'``, or None if unrecognized.
    """
    if unit in ['m', 'meters']:
        return 'meters'
    elif unit in ['ft', 'feet']:
        return 'feet'
    else:
        return None


def make_survey_header(data: dict) -> SurveyHeader:
    """
    Takes a dictionary of survey header data with the same keys as the
    SurveyHeader class properties and returns a SurveyHeader object.
    """
    sh = SurveyHeader()

    for k, v in data.items():
        setattr(sh, k, v)

    return sh


# def save(survey, filename):
#     """
#     Saves the survey header and survey to a text file.
#     """
#     export_csv(survey, filename)


def survey_to_df(survey: Survey) -> "pd.DataFrame":
    """Convert a Survey object to a pandas DataFrame.

    Parameters
    ----------
    survey : Survey
        A Survey object.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns for MD, inclination, azimuths, positions,
        DLS, toolface, build rate, and turn rate.
    """
    data = {
        'MD (m)': survey.md,
        'INC (deg)': survey.inc_deg,
        'AZI_GN (deg)': survey.azi_grid_deg,
        'AZI_TN (deg)': survey.azi_true_deg,
        'NORTHING (m)': survey.pos_nev[:, 0],
        'EASTING (m)': survey.pos_nev[:, 1],
        'TVDSS (m)': survey.pos_nev[:, 2],
        'X (m)': survey.pos_xyz[:, 0],
        'Y (m)': survey.pos_xyz[:, 1],
        'Z (m)': survey.pos_xyz[:, 2],
        'DLS (deg/30m)': survey.dls,
        'TOOLFACE (deg)': np.degrees(survey.toolface + 2 * np.pi) % 360,
        'BUILD RATE (deg)': np.nan_to_num(survey.build_rate, nan=0.0),
        'TURN RATE (deg)': np.nan_to_num(survey.turn_rate, nan=0.0)
    }

    import pandas as pd  # optional dependency -- see the TYPE_CHECKING note above

    df = pd.DataFrame(data)

    return df


def export_csv(  # type: ignore[return]  # untyped pandas -> Optional[Any] false-positives the missing-return check
    survey: "Survey", filename: Optional[str], tolerance: float = 0.1,
    dls_cont: bool = False, decimals: int = 3, **kwargs: Any
) -> Optional["pd.DataFrame"]:
    """
    Function to export a minimalist (only the control points - i.e. the
    begining and end points of hold and/or turn sections) survey to input into
    third party trajectory planning software.

    Parameters
    ----------
    survey: welleng.survey.Survey object
    filename: str
        The path and filename for saving the text file.
    tolerance: float (default: 0.1)
        How close the the final N, E, TVD position of the minimalist survey
        should be to the original survey point (e.g. within 1 meter)
    dls_cont: bool
        Whether to explicitly check for dls continuity. May result in a
        larger number of control points but a trajectory that is a closer
        fit to the survey.
    decimals: int (default: 3)
        Number of decimal places provided in the output file listing
    """

    # scipy.optimize imported here, not at module level: `minimize` is used on
    # this one line, in a CSV exporter, and nowhere in the trajectory maths.
    from scipy.optimize import minimize

    start_tol = 0

    res = minimize(
        func, start_tol, args=(survey, dls_cont, tolerance), method='SLSQP',
        bounds=[[0, 1.0]], options={'eps': 0.001}
    )

    data = get_data(
        res.x[0], survey, dls_cont
    )

    headers = ','.join([
        'MD',
        'INC (deg)',
        'AZI (deg)',
        'NORTHING (m)',
        'EASTING (m)',
        'TVDSS (m)',
        'DLS',
        'TOOLFACE',
        'BUILD RATE',
        'TURN RATE'
    ])

    if filename is None:
        try:
            import pandas as pd
        except ImportError as exc:
            # Refuse, rather than fall through. `filename is None` means the
            # caller asked for a DataFrame; without pandas there is no answer
            # to give. Falling through left `filename` None and reached
            # np.savetxt, which failed with "fname must be a string or file
            # handle" -- an error about the wrong thing entirely.
            raise ImportError(
                "export_csv(filename=None) returns a pandas DataFrame, and "
                "pandas is not installed. Install it, or pass a filename to "
                "write a CSV instead."
            ) from exc

        return pd.DataFrame(data, columns=headers.split(','))

    author = kwargs.get('author', 'Jonny Corcutt')
    comments = [
        f"welleng, version: {__version__}\n"
        f"author, {author}\n"
    ]
    comments.extend([
        f"{k}, {v}\n" for k, v in vars(survey.header).items()
    ])
    comments += "\n"
    comments_str = ''.join(comments)

    np.savetxt(
        filename,  # type: ignore[arg-type]  # filename is not None on this path (the None case returns a DataFrame above)
        data,
        delimiter=',',
        fmt=f"%.{decimals}f",
        header=headers,
        comments=comments_str
    )


def get_data(tol: float, survey: "Survey", dls_cont: bool) -> np.ndarray:
    """Extract control-point data from a survey at a given tolerance.

    Parameters
    ----------
    tol : float
        Tolerance for section boundary detection (used as rtol and atol).
    survey : Survey
        A Survey object.
    dls_cont : bool
        Whether to check DLS continuity between sections.

    Returns
    -------
    ndarray
        Array of shape (n, 10) with MD, inc, azi, N, E, TVD, DLS,
        toolface, build rate, and turn rate for each control point.
    """
    rtol = atol = tol

    sections = survey._get_sections(rtol=rtol, atol=atol, dls_cont=dls_cont)

    rows = [[
        tp.md,
        tp.inc,
        tp.azi,
        tp.location[1],
        tp.location[0],
        tp.location[2],
        tp.dls,
        tp.toolface,
        tp.build_rate,
        tp.turn_rate,
    ] for tp in sections]

    data = np.vstack(rows[1:])

    return data


def func(
    x0: float, survey: "Survey", dls_cont: bool, tolerance: float
) -> float:
    """Objective function for optimizing control-point tolerance in export_csv.

    Parameters
    ----------
    x0 : float
        Current tolerance value being optimized.
    survey : Survey
        The original Survey object.
    dls_cont : bool
        Whether to check DLS continuity.
    tolerance : float
        Target positional tolerance for the endpoint.

    Returns
    -------
    float
        Absolute difference between the target tolerance and the maximum
        endpoint position error.
    """
    data = get_data(x0, survey, dls_cont)

    md, inc, azi, n, e, tvd, dls, tf, br, tr = data.T
    nev = np.column_stack([survey.n, survey.e, survey.tvd])

    s = Survey(
        md=md,
        inc=inc,
        azi=azi,
        start_nev=nev[0],
        header=grid_header(survey.header)
    )

    s_nev = np.column_stack([s.n, s.e, s.tvd])

    diff = abs(
        tolerance - np.amax(np.absolute(s_nev[-1] - nev[-1]))
    )

    return diff


def _remove_duplicates(
    md: ArrayLike, inc: ArrayLike, azi: ArrayLike, decimals: int = 4
) -> np.ndarray:
    arr = np.column_stack([md, inc, azi])
    upper = arr[:-1]
    lower = arr[1:]

    temp = np.vstack((
        upper[0],
        lower[lower[:, 0].round(decimals) != upper[:, 0].round(decimals)]
    ))

    return temp.T


def from_connections(
    section_data: Any, step: Optional[float] = None,
    survey_header: Optional[SurveyHeader] = None,
    start_nev: ArrayLike = [0., 0., 0.],
    start_xyz: ArrayLike = [0., 0., 0.],
    start_cov_nev: Optional[ArrayLike] = None,
    radius: float = 10, deg: bool = False, error_model: Optional[str] = None,
    depth_unit: str = 'meters', surface_unit: str = 'meters',
    decimals: int | None = None
) -> "Survey":
    """
    Constructs a well survey from a list of sections of control points.

    Parameters
    ----------
    section_data: list of dicts with section data
    survey_header: welleng.survey.SurveyHeader (default: None)
        Its ``azi_reference`` must name the north that the azimuths of the
        connections are on: "grid" where they come from positions or NEV
        vectors, as in the header made when None is given.
    start_nev: (3) array of floats (default: [0,0,0])
        The starting position in NEV coordinates.
    radius: float (default: 10)
        The radius is passed to the `welleng.survey.Survey` object
        and represents the radius of the wellbore. It is also used
        when visualizing the results, so can be used to make the
        wellbore *thicker* in the plot.
    decimals: int (default=6)
        Round the md decimal when checking for duplicate surveys.

    Returns
    -------
    survey : Survey
        A Survey object constructed from the connections.

    Raises
    ------
    ValueError
        If the connections have no length.
    """
    from .connector import interpolate_well

    decimals = 6 if decimals is None else decimals
    assert isinstance(decimals, int), "decimals must be an int"

    if type(section_data) is not list:
        section_data = [section_data]

    # get reference mds
    mds_ref = []
    for s in section_data:
        mds_ref.extend([s.md1, s.md_target])

    if not any(s.md_target - s.md1 > 1e-9 for s in section_data):
        raise ValueError("the connections have no length to make a survey of")

    section_data_interp = interpolate_well(section_data, step)  # type: ignore[arg-type]
    # generate lists for survey
    md, inc, azi = np.vstack([np.array(list(zip(
            s['md'].tolist(),
            s['inc'].tolist(),
            s['azi'].tolist(),
        )))
        for s in section_data_interp
    ]).T

    # remove duplicates
    md, inc, azi = _remove_duplicates(md, inc, azi)

    if survey_header is None:
        survey_header = SurveyHeader(
            depth_unit=depth_unit,
            surface_unit=surface_unit,
            azi_reference="grid"  # since connections are typcially derived from pos
        )

    interpolated = np.array([False if m in mds_ref else True for m in md])

    survey = Survey(
        md=md,
        inc=inc,
        azi=azi,
        start_nev=section_data[0].pos1 + start_nev,
        start_xyz=start_xyz,
        start_cov_nev=start_cov_nev,
        deg=deg,
        radius=radius,
        header=survey_header,
        error_model=error_model,
        unit=depth_unit,
        interpolated=interpolated
    )

    return survey


def interpolate_survey(
    survey: "Survey", step: float = 30, dls: float = 1e-8
) -> "Survey":
    '''
    Interpolate a sparse survey with the desired md step.

    Parameters
    ----------
    survey: welleng.survey.Survey object
    step: float (default=30)
        The desired delta md between stations.
    dls: float (default=0.01)
        The design DLS used to calculate the minimum curvature. This will be
        the minimum DLS used to fit a curve between stations so should be set
        to a small value to ensure a continuous curve is fit without any
        tangent sections.

    Returns
    -------
    survey_interpolated: welleng.survey.Survey object
        Note that a `interpolated` property is added indicating if the survey
        stations is interpolated (True) or not (False).
    '''
    from .connector import Connector

    if survey.header.azi_reference == 'true':
        azi = survey.azi_true_rad
    elif survey.header.azi_reference == 'grid':
        azi = survey.azi_grid_rad
    else:
        azi = survey.azi_mag_rad

    s = np.column_stack([survey.md, survey.inc_rad, azi])

    s_upper = s[:-1]
    s_lower = s[1:]
    well: list = []

    for i, (u, l) in enumerate(zip(s_upper, s_lower)):
        if i == 0:
            node1 = Node(
                pos=survey.start_nev,
                md=u[0],
                inc=u[1],
                azi=u[2],
                degrees=False,
                unit=survey.unit
            )
        else:
            node1 = well[-1].node_end
        node2 = Node(
            md=l[0],
            inc=l[1],
            azi=l[2],
            degrees=False,
            unit=survey.unit
        )
        c = Connector(
            node1=node1,
            node2=node2,
            dls_design=dls,
            degrees=False,
            force_min_curve=True,
            unit=survey.unit
        )
        well.append(c)

    survey_interpolated = from_connections(
        well,
        step=step,
        start_xyz=survey.start_xyz,
        survey_header=survey.header,
        error_model=None
    )

    # the connectors carry directions, which hold no azimuth in vertical hole:
    # there the survey's own stands
    vertical = np.sin(survey_interpolated.inc_rad) < VERTICAL_TOL
    if vertical.any():
        _, _, azi = survey.interpolate(
            np.clip(survey_interpolated.md, survey.md[0], survey.md[-1]),
            angles=True)
        survey_interpolated = Survey(
            md=survey_interpolated.md,
            inc=survey_interpolated.inc_rad,
            azi=np.where(
                vertical, _azi_from_grid(azi, survey.header),
                _azi_on_reference(
                    survey_interpolated, survey.header.azi_reference)),
            start_nev=survey_interpolated.start_nev,
            start_xyz=survey_interpolated.start_xyz,
            radius=survey_interpolated.radius,
            header=survey.header,
            deg=False,
            unit=survey_interpolated.unit,
        )

    survey_interpolated.interpolated = [
        False if md in survey.md else True
        for md in survey_interpolated.md
    ]

    i = -1
    radii = []
    cov_nev = []
    for (md, boolean) in zip(
        survey_interpolated.md,
        survey_interpolated.interpolated
    ):
        if not boolean:
            i += 1
            if survey.error_model is not None:
                # interpolate covariance error between survey stations
                j = 1 if i < len(survey.md) - 1 else 0
                delta_md = survey.md[i + j] - survey.md[i]
                delta_cov_nev = (
                    survey.cov_nev[i + j] - survey.cov_nev[i]  # type: ignore[index]
                )
                unit_cov_nev = (
                    delta_cov_nev / delta_md
                    if j == 1
                    else 0
                )
        radii.append(survey.radius[i])
        if survey.error_model is not None:
            cov_nev.append(
                survey.cov_nev[i]  # type: ignore[index]
                + (
                    (md - survey.md[i]) * unit_cov_nev
                )
            )
    survey_interpolated.radius = np.array(radii)
    if bool(cov_nev):
        survey_interpolated.cov_nev = cov_nev
        survey_interpolated.cov_hla = NEV_to_HLA(
            survey_interpolated.survey_rad,
            survey_interpolated.cov_nev
        )

    return survey_interpolated


def get_node_tvd(
    survey: "Survey", node1: Node, node2: Node, tvd: float, node_origin: Node
) -> Optional[Node]:
    """Connect two nodes and interpolate to a target TVD.

    Parameters
    ----------
    survey : Survey
        The parent Survey object.
    node1 : Node
        Start node.
    node2 : Node
        End node (position is cleared and recomputed via Connector).
    tvd : float
        Target true vertical depth.
    node_origin : Node
        Origin node for the interpolation reference.

    Returns
    -------
    Node
        A Node at the target TVD between the two input nodes.
    """
    from .connector import Connector

    node2.pos_nev, node2.pos_xyz = None, None
    c = Connector(node1=node1, node2=node2, dls_design=1e-8)
    s = from_connections(c, step=None)
    # ``node1``/``node2`` bracket ``tvd`` (the caller checks this), so the
    # sub-arc has exactly one crossing; take it. ``interpolate_tvd`` now
    # returns a list (welleng 0.15.0).
    nodes = interpolate_tvd(s, tvd, node_origin=node_origin)

    return nodes[0] if nodes else None


def interpolate_survey_tvd(
    survey: "Survey", start: Optional[float] = None,
    stop: Optional[float] = None, step: float = 10
) -> "Survey":
    """Interpolate a survey at regular TVD intervals.

    Reversal-robust (welleng 0.15.0): builds regular TVD levels spanning the
    well's full TVD range and inserts a station at *every* crossing of each
    level (so a level revisited by a TVD reversal is represented at each pass),
    interleaved with the original survey stations. Crossings are found with the
    closed-form, turning-point-segmented :func:`interpolate_tvd` (Sawaryn &
    Thorogood 2005, SPE-84246-PA).

    Parameters
    ----------
    survey : Survey
        A Survey object.
    start : float or None
        TVD level anchor. Levels are placed at ``start + k * step``. Defaults
        to the first survey station's TVD.
    stop : float or None
        Upper TVD bound for the levels. Defaults to the well's maximum TVD.
    step : float
        TVD interval between interpolated levels.

    Returns
    -------
    Survey
        A Survey object with stations at regular TVD levels plus the original
        survey stations, ordered by measured depth.
    """
    anchor = survey.tvd[0] if start is None else start
    tvd_lo = min(float(np.min(survey.tvd)), anchor)
    tvd_hi = float(np.max(survey.tvd)) if stop is None else stop

    # regular TVD levels at anchor + k * step, within the well's TVD range
    k_lo = int(np.ceil((tvd_lo - anchor) / step))
    k_hi = int(np.floor((tvd_hi - anchor) / step))
    levels = [anchor + k * step for k in range(k_lo, k_hi + 1)]

    # collect nodes keyed by MD: original stations first, then level crossings
    nodes_by_md = {}
    for i in range(len(survey.md)):
        node = get_node(survey, i)
        nodes_by_md[round(float(node.md), 6)] = node  # type: ignore[arg-type]
    for level in levels:
        for node in interpolate_tvd(survey, level):
            nodes_by_md.setdefault(round(float(node.md), 6), node)

    ordered = [nodes_by_md[key] for key in sorted(nodes_by_md)]

    md, inc, azi, interpolated = np.array([
        [n.md, n.inc_rad, n.azi_rad, n.interpolated]
        for n in ordered
    ]).T

    s_interp = Survey(
        md=md,
        inc=inc,
        azi=_azi_from_grid(azi, survey.header),
        interpolated=interpolated,
        deg=False,
        header=survey.header
    )

    return s_interp


def project_ahead(
    pos: np.ndarray, vec: np.ndarray, delta_md: float, dls: float,
    toolface: float, md: float = 0.0, azi: Optional[float] = None
) -> Node:
    """
    Apply a simple arc or hold from a current position and vector.

    Parameters
    ----------
    pos: (3) array of floats
        Current position in n, e, tvd coordinates.
    vec: (3) array of floats
        Current vector in n, e, tvd coordinates.
    delta_md: float
        The desired along hole projection length, in meters.
    dls: float
        The desired dogleg severity of the projection, in DEGREES per 30
        meters. Entering 0.0 will result in a hold section.
    toolface: float
        The desired toolface for the projection, in RADIANS, relative to the
        high side. Note that this is NOT the same unit as ``dls`` above --
        the two angles in this signature are in different units. Degrees
        passed here do not fail loudly, they wrap modulo 2*pi and return a
        plausible different well: from inc 30 deg / azi 45 deg at
        dls 3 deg/30m, ``toolface=pi/2`` turns right as intended
        (inc 30.1, azi 51.0), while ``toolface=90`` -- the same angle in
        degrees -- drops the well instead (inc 28.8, azi 50.6).
    md: float (optional)
        The current md if applicable, in meters.
    azi: float (optional)
        The azimuth stated for the current position, in RADIANS on grid north.
        A projection that ends vertical keeps it, as its vector holds none.

    Returns
    -------
    node: welleng.node.Node object
    """
    if dls > 0:
        radius = radius_from_dls(dls)
        dogleg = np.radians(delta_md / 30 * dls)

        pos_temp = np.array([
            np.cos(dogleg),
            0.,
            np.sin(dogleg)
        ]) * radius
        pos_temp[0] = radius - pos_temp[0]

        vec_temp = np.array([
            np.sin(dogleg),
            0.,
            np.cos(dogleg)
        ])

        angles = [
            toolface,
            *get_angles(vec, nev=True).reshape(2)
        ]

        r = R.from_euler('zyz', angles, degrees=False)

        pos_new, vec_new = r.apply(np.vstack((pos_temp, vec_temp)))
        pos_new += pos

    else:
        # if dls is 0 then it's a hold
        pos_new = pos + vec * delta_md
        vec_new = vec

    node = Node(
        pos=pos_new,
        vec=vec_new,
        azi=azi, degrees=False,
        md=md + delta_md,
    )

    return node


def project_to_target(
    survey: "Survey",
    node_target: Node,
    dls_design: float = 3.0,
    delta_md: Optional[float] = None,
    dls: Optional[float] = None, toolface: Optional[float] = None,
    step: float = 30,
) -> "Survey":
    """
    Project a wellpath from the end of a current survey to a target, taking
    account of the location of the bit relative to the surveying tool if the
    `delta_md` property is not `None`.

    Parameters
    ----------
    survey: welleng.survey.Survey obj
    node_target: welleng.node.Node obj
    dls_design: float
        The dls from which to construct the projected wellpath.
    delta_md: float
        The along hole length from the surveying sensor to the bit, in meters.
    dls: float
        The desired dogleg severity for the projection from the survey tool
        to the bit, in DEGREES per 30 meters. Entering 0.0 will result in a
        hold section.
    toolface: float
        The desired toolface for the projection from the survey tool to the
        bit, in RADIANS, relative to the high side -- not the same unit as
        ``dls`` above.
    step: float
        The desired survey interval for the projected wellpath to the target,
        in meters.

    Returns
    -------
    node: welleng.survey.Survey obj
    """
    from .connector import Connector

    connectors = []
    node_start = Node(
            pos=survey.pos_nev[-1], vec=survey.vec_nev[-1],
            azi=survey.azi_grid_rad[-1], degrees=False, md=survey.md[-1]
        )
    if dls is None:
        dls = survey.dls[-1]
    if toolface is None:
        toolface = survey.toolface[-1]
    if survey.cov_nev is not None:
        cov_nev = survey.cov_nev[-1]
    else:
        cov_nev = None

    # first project to bit if delta_md is defined
    if delta_md is not None:
        node_bit = project_ahead(
            survey.pos_nev[-1],
            survey.vec_nev[-1],
            delta_md,
            dls,
            toolface,
            survey.md[-1],
            survey.azi_grid_rad[-1]
        )
        node_bit.pos_nev, node_bit.pos_xyz = None, None
        connectors.append(
            Connector(node_start, node_bit, dls_design=dls_design)
        )
        node_bit = connectors[-1].node_end
    else:
        node_bit = node_start

    connectors.append(
        Connector(
            node_bit, node_target, dls_design
        )
    )
    # the connectors' azimuths are on grid; the path is returned on the
    # survey's own header
    path = from_connections(
        connectors,
        step=step,
        survey_header=grid_header(survey.header),
        radius=survey.radius[-1], deg=False,
        depth_unit=survey.header.depth_unit,  # type: ignore[arg-type]
        surface_unit=survey.header.surface_unit  # type: ignore[arg-type]
    )
    return Survey(
        md=path.md, inc=path.inc_rad,
        azi=_azi_from_grid(path.azi_grid_rad, survey.header),
        start_nev=path.start_nev, start_xyz=path.start_xyz,
        start_cov_nev=cov_nev, deg=False, radius=path.radius,
        header=survey.header, error_model=survey.error_model,
        unit=path.unit, interpolated=path.interpolated
    )


class SurveyData:
    """Lightweight container for combining survey data from multiple sections.

    Extracts the minimal data needed from Survey objects and provides methods
    to append additional sections and reconstruct a unified Survey.
    """

    def __init__(self, survey: "Survey") -> None:
        """
        A class for extracting the minimal amount of data from a `Survey`
        object, with methods for combining data from a list of surveys that
        describe an entire well path.

        Parameters
        ----------
        survey : `welleng.survey.Survey`
        """
        self.header = survey.header
        self.md = survey.md
        self.inc = survey.inc_rad
        self.azi = _azi_on_reference(survey, self.header.azi_reference)
        self.start_nev = survey.start_nev
        self.start_xyz = survey.start_xyz
        self.cov_nev = survey.cov_nev
        self.cov_hla = survey.cov_hla
        self.radius = survey.radius

    def append_survey(self, survey: "Survey") -> None:
        """
        Method to extract data from a survey and append it to
        the existing survey data existing in the instance.

        Parameters
        ----------
        survey : `welleng.survey.Survey`
        """
        self.md = np.hstack((self.md, survey.md[1:]))
        self.inc = np.hstack((self.inc, survey.inc_rad[1:]))
        self.azi = np.hstack(
            (
                self.azi,
                _azi_on_reference(survey, self.header.azi_reference)[1:]
            )
        )
        self.cov_nev = np.hstack(
            (
                self.cov_nev.reshape(-1),  # type: ignore[union-attr]
                survey.cov_nev[1:].reshape(-1)  # type: ignore[index]
            )
        ).reshape(-1, 3, 3)
        self.cov_hla = np.hstack(
            (
                self.cov_hla.reshape(-1),  # type: ignore[union-attr]
                survey.cov_hla[1:].reshape(-1)  # type: ignore[index]
            )
        ).reshape(-1, 3, 3)
        self.radius = np.hstack((self.radius, survey.radius[1:]))

    def get_survey(self) -> "Survey":
        """
        Method to create a `welleng.survey.Survey` object from the survey
        data existing in the instance.

        Returns
        -------
        survey : `welleng.survey.Survey`
        """
        survey = Survey(
            md=self.md,
            inc=self.inc,
            azi=self.azi,
            deg=False,
            start_nev=self.start_nev,
            start_xyz=self.start_xyz,
            cov_nev=self.cov_nev,
            cov_hla=self.cov_hla,
            radius= self.radius,
            header=self.header
        )
        return survey


def splice_surveys(surveys: list) -> "Survey":
    """
    Join together an ordered list of surveys for a well (for example, a list
    of surveys with a different error model for each survey).

    Parameters
    ----------
    surveys : list of `welleng.survey.Survey` objects
        The first survey in the list is assumed to be the shallowest and the
        survey `header` data is taken from this well. Subsequent surveys are
        assumed to be ordered by depth, with the first `md` of the next
        survey being equal to the last `md` of the previous survey.

    Returns
    -------
    spliced_survey : `welleng.survey.Survey` object
        A single survey consisting of the input surveys placed together.

    Notes
    -----
    The returned survey will include the covariance data describing the well
    bore uncertainty, but will not include the error models since these may
    be different for each well section.
    """
    assert type(surveys) is list, "Expected a list of surveys"
    assert type(surveys[0]) is Survey, "Expected a list of surveys"

    for i, s in enumerate(surveys):
        if i == 0:
            survey = SurveyData(s)
            continue
        survey.append_survey(s)

    return survey.get_survey()
