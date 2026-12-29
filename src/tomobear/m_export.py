"""A refined RELION 5 set for M: tilt series, CTF, particles and half maps.

M goes on from RELION's result, so everything here is read from RELION's own files
(the optimisation set a Refine3D, CtfRefine or Polish leaves), not from the registry:
after CtfRefine and Polish only RELION has the defoci and tilt geometry the poses
belong to.

The frame. RELION and Warp place a point of the volume on a tilt image as

    RELION  u = int(n/2) + shift/px + [Rz(zrot) Ry(ytilt) Rx(xtilt)]_xy (v - int(N/2))
    Warp    u = n'/2 + offset/px    + [Rz(axis) Ry(-angle) Rx(level_x)]_xy (v - N'/2)

(RELION 5.0 `Tomogram::setProjectionMatrix`; Warp `TiltSeries.GetPositionInAllTilts`,
commit 8fb08e9; `v` in pixels, 0-based). So Warp's volume is RELION's when

    axis = zrot,   angle = -ytilt,   level_x = xtilt,
    offset = shift + px [R]_xy (N/2 - int(N/2)),

and RELION's positions, angles, half maps and mask are then M's as they are: no
mirror anywhere between RELION and M. An image of odd size loses its last column or
row, and half the exported size is then int(n/2).

This is not the frame of tomobear.warp_export. That one gives Warp the .tlt angle as
it is, and Warp's volume is then the pipeline's canonical tomogram, RELION's reversed
in z. It serves shifts for miss-alignment; a map refined in it would be the mirror
image of RELION's. The minus sign here is the one WarpTools' ts_import puts on an
mdoc's angles unless --dont_invert is given.

The z shift. tilt's -SHIFT 0,z is inside RELION's shifts already
(tomobear.relion_export, C), and goes over with them; it is not applied again. What
can still move particles in z is the volume: M takes one volume size for a whole data
source (the .settings file's), not each series' own, and measures particles from its
centre. RELION's rlnCenteredCoordinate*Angst are from the centre of the series' own
tomogram, so they are written from the centre of the source's volume, the largest of
the series' on each axis. Taken from each series' corner, a tomogram thinner than that
would have its particles off by half the difference.

The CTF. RELION's defocus of a particle is the view's plus hand x depth
(`Tomogram::getCtf`), depth along the third row of the rotation from the tomogram's
centre. Warp's is the view's plus depth, or minus depth when AreAnglesInverted. The
rotations being the same here,

    rlnTomoHand -1  <->  AreAnglesInverted True ("flip")
    rlnTomoHand +1  <->  AreAnglesInverted False ("no flip").

In warp_export's mirrored frame the depth changes sign, and so would the pairing.
Warp's own RELION export (RelionParticleSeriesExport.GetRelionHand) pairs them the
other way round, writing its matrix as it is; by the two formulas above that is not
what RELION's getCtf computes, so it is not followed. The hand itself is RELION's
convention until measured: m_commands.sh has Warp measure it on the tilt images and
stops if it disagrees.

Defocus U, V (A) become their mean and difference (um), the astigmatism angle stays
(Warp's own RELION export writes it unchanged), a phase shift is in units of pi, and
the pre-exposure is Warp's dose.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mrcfile  # type: ignore[import-untyped]
import numpy as np

from tomobear.particles import read_star_blocks
from tomobear.relion_export import rotation_x, rotation_y, rotation_z, star_text
from tomobear.rotations import matrix_to_relion_euler, relion_euler_to_matrix

TILTS = "tilts"
TOMOSTAR = "tomostar"
PROCESSING = "warp_tiltseries"
XTILT_NOTE_PX = 0.1
"""What one x tilt per series may move a volume corner before the export says so."""

VIEW_LABELS = (
    "rlnMicrographName",
    "rlnMicrographPreExposure",
    "rlnDefocusU",
    "rlnDefocusV",
    "rlnDefocusAngle",
    "rlnTomoXTilt",
    "rlnTomoYTilt",
    "rlnTomoZRot",
    "rlnTomoXShiftAngst",
    "rlnTomoYShiftAngst",
)
SERIES_LABELS = (
    "rlnTomoName",
    "rlnTomoTiltSeriesStarFile",
    "rlnVoltage",
    "rlnSphericalAberration",
    "rlnAmplitudeContrast",
    "rlnTomoHand",
    "rlnTomoTiltSeriesPixelSize",
    "rlnTomoSizeX",
    "rlnTomoSizeY",
    "rlnTomoSizeZ",
)
PARTICLE_LABELS = (
    "rlnTomoName",
    "rlnCenteredCoordinateXAngst",
    "rlnCenteredCoordinateYAngst",
    "rlnCenteredCoordinateZAngst",
    "rlnAngleRot",
    "rlnAngleTilt",
    "rlnAnglePsi",
    "rlnRandomSubset",
)
# What RELION refines that this export does not carry; M refines its own.
DROPPED_OPTICS = ("rlnBeamTiltX", "rlnBeamTiltY", "rlnOddZernike", "rlnEvenZernike", "rlnMagMat00")


@dataclass(frozen=True)
class TiltView:
    """One row of a RELION tilt series table. `section` counts from 1 in a stack and
    is None for an image in a file of its own."""

    image: Path
    section: int | None
    pre_exposure: float
    defocus_u_angstrom: float
    defocus_v_angstrom: float
    defocus_angle_deg: float
    phase_shift_deg: float
    xtilt_deg: float
    ytilt_deg: float
    zrot_deg: float
    xshift_angstrom: float
    yshift_angstrom: float
    scale: float = 1.0

    def rotation(self) -> np.ndarray:
        turned = rotation_z(self.zrot_deg) @ rotation_y(self.ytilt_deg)
        return np.asarray(turned @ rotation_x(self.xtilt_deg))


@dataclass(frozen=True)
class TiltSeriesSet:
    """One tomogram of RELION's tomograms.star, sizes in its tilt series pixels."""

    name: str
    size_xyz: tuple[int, int, int]
    pixel_angstrom: float
    hand: int
    voltage_kv: float
    spherical_aberration_mm: float
    amplitude_contrast: float
    views: tuple[TiltView, ...]


@dataclass(frozen=True)
class WarpTilt:
    """One tilt in Warp's terms."""

    angle_deg: float
    axis_angle_deg: float
    offset_x_angstrom: float
    offset_y_angstrom: float
    defocus_um: float
    defocus_delta_um: float
    defocus_angle_deg: float
    phase_shift_pi: float
    dose: float
    movie: str


@dataclass(frozen=True)
class RelionParticle:
    """A particle where RELION has it: centred position (A), rotation, half (1 or 2)."""

    tomogram: str
    centred_angstrom: tuple[float, float, float]
    angles_deg: tuple[float, float, float]
    half: int


# Reading RELION ----------------------------------------------------------------


def _table(path: Path, block: str | None, required: Sequence[str]) -> list[dict[str, str]]:
    blocks = read_star_blocks(path)
    if block is None:
        if len(blocks) != 1:
            raise ValueError(f"{path}: expected one table, found {', '.join(blocks) or 'none'}")
        block = next(iter(blocks))
    if block not in blocks:
        raise ValueError(f"{path}: no data_{block} table")
    columns, rows = blocks[block]
    missing = [label for label in required if label not in columns]
    if missing:
        raise ValueError(f"{path}: no column {', '.join(missing)}")
    if not rows:
        raise ValueError(f"{path}: data_{block} is empty")
    return [dict(zip(columns, row, strict=True)) for row in rows]


def _whole(text: str, what: str) -> int:
    value = float(text)
    if value != int(value):
        raise ValueError(f"{what} is {text}, not a whole number")
    return int(value)


def read_tomograms(path: Path, root: Path) -> dict[str, TiltSeriesSet]:
    """RELION's tomograms.star and its tilt series tables; `root` is the RELION
    project folder, which their paths are relative to."""

    found = {}
    for row in _table(path, "global", SERIES_LABELS):
        name = row["rlnTomoName"]
        slope = float(row.get("rlnTomoDefocusSlope", 1.0))
        if slope != 1.0:
            raise ValueError(f"{name}: rlnTomoDefocusSlope is {slope:g}; Warp's model has none")
        hand = float(row["rlnTomoHand"])
        if hand not in (1.0, -1.0):
            raise ValueError(f"{name}: rlnTomoHand is {hand:g}, not +1 or -1")
        views = []
        for view in _table(root / row["rlnTomoTiltSeriesStarFile"], None, VIEW_LABELS):
            section, at, file = view["rlnMicrographName"].rpartition("@")
            views.append(
                TiltView(
                    image=root / file,
                    section=int(section) if at else None,
                    pre_exposure=float(view["rlnMicrographPreExposure"]),
                    defocus_u_angstrom=float(view["rlnDefocusU"]),
                    defocus_v_angstrom=float(view["rlnDefocusV"]),
                    defocus_angle_deg=float(view["rlnDefocusAngle"]),
                    phase_shift_deg=float(view.get("rlnPhaseShift", 0.0)),
                    xtilt_deg=float(view["rlnTomoXTilt"]),
                    ytilt_deg=float(view["rlnTomoYTilt"]),
                    zrot_deg=float(view["rlnTomoZRot"]),
                    xshift_angstrom=float(view["rlnTomoXShiftAngst"]),
                    yshift_angstrom=float(view["rlnTomoYShiftAngst"]),
                    scale=float(view.get("rlnCtfScalefactor", 1.0)),
                )
            )
        if len(views) < 2:
            raise ValueError(f"{name}: Warp needs at least two tilts, found {len(views)}")
        x, y, z = (_whole(row[f"rlnTomoSize{a}"], f"{name}: rlnTomoSize{a}") for a in "XYZ")
        found[name] = TiltSeriesSet(
            name=name,
            size_xyz=(x, y, z),
            pixel_angstrom=float(row["rlnTomoTiltSeriesPixelSize"]),
            hand=int(hand),
            voltage_kv=float(row["rlnVoltage"]),
            spherical_aberration_mm=float(row["rlnSphericalAberration"]),
            amplitude_contrast=float(row["rlnAmplitudeContrast"]),
            views=tuple(views),
        )
    return found


def read_particles(path: Path) -> list[RelionParticle]:
    """The particles where RELION places them: the rotation A_subtomogram A_particle,
    the position rlnCenteredCoordinate*Angst less A_subtomogram rlnOrigin*Angst
    (ParticleSet::getMatrix3x3 and getPosition)."""

    def three(row: Mapping[str, str], *labels: str) -> np.ndarray:
        return np.array([float(row.get(label, 0.0)) for label in labels])

    euler = ("Rot", "Tilt", "Psi")
    particles = []
    for row in _table(path, "particles", PARTICLE_LABELS):
        subtomogram = relion_euler_to_matrix(
            *three(row, *(f"rlnTomoSubtomogram{name}" for name in euler))
        )
        particle = relion_euler_to_matrix(*three(row, *(f"rlnAngle{name}" for name in euler)))
        origin = three(row, *(f"rlnOrigin{axis}Angst" for axis in "XYZ"))
        centred = three(row, *(f"rlnCenteredCoordinate{axis}Angst" for axis in "XYZ"))
        position = centred - subtomogram @ origin
        half = _whole(row["rlnRandomSubset"], "rlnRandomSubset")
        if half not in (1, 2):
            raise ValueError(f"{path}: rlnRandomSubset is {half}, not 1 or 2")
        x, y, z = (float(value) for value in position)
        particles.append(
            RelionParticle(
                tomogram=row["rlnTomoName"],
                centred_angstrom=(x, y, z),
                angles_deg=matrix_to_relion_euler(subtomogram @ particle),
                half=half,
            )
        )
    return particles


def dropped_optics(path: Path) -> list[str]:
    """Aberrations RELION refined that the export leaves behind, by label."""

    columns, rows = read_star_blocks(path).get("optics", ([], []))
    return [
        label
        for label in DROPPED_OPTICS
        if label in columns
        and any(row[columns.index(label)].strip("[]0., ") not in ("",) for row in rows)
        and not (label == "rlnMagMat00" and all(float(r[columns.index(label)]) == 1 for r in rows))
    ]


# RELION's model in Warp's terms ------------------------------------------------


def level_x_deg(series: TiltSeriesSet) -> float:
    """The one x tilt Warp has for a series: the median of its views'."""

    return float(np.median([view.xtilt_deg for view in series.views]))


def warp_tilt(view: TiltView, series: TiltSeriesSet, level_x: float, movie: str) -> WarpTilt:
    rotation = rotation_z(view.zrot_deg) @ rotation_y(view.ytilt_deg) @ rotation_x(level_x)
    size = np.array(series.size_xyz)
    odd = rotation[:2] @ (size / 2 - size // 2) * series.pixel_angstrom
    return WarpTilt(
        angle_deg=-view.ytilt_deg,
        axis_angle_deg=view.zrot_deg,
        offset_x_angstrom=view.xshift_angstrom + float(odd[0]),
        offset_y_angstrom=view.yshift_angstrom + float(odd[1]),
        defocus_um=(view.defocus_u_angstrom + view.defocus_v_angstrom) / 2 * 1e-4,
        defocus_delta_um=(view.defocus_u_angstrom - view.defocus_v_angstrom) * 1e-4,
        defocus_angle_deg=view.defocus_angle_deg,
        phase_shift_pi=view.phase_shift_deg / 180,
        dose=view.pre_exposure,
        movie=movie,
    )


def dropped_px(series: TiltSeriesSet, level_x: float) -> float:
    """How far, in pixels, one x tilt per series moves a volume corner on an image:
    0 unless RELION's tilts have different ones, as after Polish."""

    half = np.array(series.size_xyz) / 2
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    worst = 0.0
    for view in series.views:
        one = rotation_z(view.zrot_deg) @ rotation_y(view.ytilt_deg) @ rotation_x(level_x)
        moved = corners @ (view.rotation() - one)[:2].T
        worst = max(worst, float(np.max(np.linalg.norm(moved, axis=1))))
    return worst


def source_volume(series: Sequence[TiltSeriesSet]) -> tuple[tuple[int, int, int], float]:
    """The volume of the data source, in pixels, and the pixel: the largest size on
    each axis, made even. Series of different pixels cannot share a source."""

    pixels = {one.pixel_angstrom for one in series}
    if len(pixels) != 1:
        raise ValueError(f"the tilt series have different pixel sizes: {sorted(pixels)}")
    x, y, z = (max(one.size_xyz[axis] for one in series) for axis in range(3))
    return (x + x % 2, y + y % 2, z + z % 2), pixels.pop()


def warp_coordinate_px(
    centred_angstrom: Sequence[float], volume_xyz: Sequence[int], pixel_angstrom: float
) -> np.ndarray:
    """RELION's centred position in pixels of the source's volume, from its corner."""

    centred = np.asarray(centred_angstrom, dtype=float) / pixel_angstrom
    return np.asarray(centred + np.asarray(volume_xyz, dtype=float) / 2)


# Writing -----------------------------------------------------------------------


def _fixed(value: float) -> str:
    """Fixed point: Warp reads the CTF's numbers with decimal.Parse, which refuses 1e-05."""

    return f"{value:.9f}"


def _grid(root: ElementTree.Element, tag: str, values: Sequence[float]) -> None:
    grid = ElementTree.SubElement(
        root,
        tag,
        {"Width": "1", "Height": "1", "Depth": str(len(values)), "MarginX": "0", "MarginY": "0",
         "MarginZ": "0"},
    )  # fmt: skip
    for z, value in enumerate(values):
        ElementTree.SubElement(grid, "Node", {"X": "0", "Y": "0", "Z": str(z),
                                              "Value": _fixed(value)})  # fmt: skip


def series_xml(
    series: TiltSeriesSet,
    tilts: Sequence[WarpTilt],
    *,
    level_x: float,
    image_size_xy: tuple[int, int],
    volume_xyz: tuple[int, int, int],
) -> str:
    """Warp's metadata of a series. UnselectManual is left out: Warp parses what is
    there as a boolean, and an empty one stops it from reading the file."""

    px = series.pixel_angstrom
    root = ElementTree.Element(
        "TiltSeries",
        {
            "AreAnglesInverted": str(series.hand == -1),
            "PlaneNormal": "0, 0, 0",
            "LevelAngleX": _fixed(level_x),
            "LevelAngleY": "0",
            "Bfactor": "0",
            "Weight": "1",
            "MagnificationCorrection": "1, 0, 0, 1",
            "VolumeDimensionsAngstrom": ", ".join(_fixed(n * px) for n in volume_xyz),
            "ImageDimensionsAngstrom": ", ".join(_fixed(n * px) for n in image_size_xy),
            "UnselectFilter": "False",
            "CTFResolutionEstimate": "0",
        },
    )
    columns = {
        "Angles": [_fixed(tilt.angle_deg) for tilt in tilts],
        "Dose": [_fixed(tilt.dose) for tilt in tilts],
        "UseTilt": ["True"] * len(tilts),
        "AxisAngle": [_fixed(tilt.axis_angle_deg) for tilt in tilts],
        "AxisOffsetX": [_fixed(tilt.offset_x_angstrom) for tilt in tilts],
        "AxisOffsetY": [_fixed(tilt.offset_y_angstrom) for tilt in tilts],
        "MoviePath": [tilt.movie for tilt in tilts],
        "FOVFraction": ["1"] * len(tilts),
    }
    for tag, values in columns.items():
        ElementTree.SubElement(root, tag).text = "\n".join(values)
    ctf = ElementTree.SubElement(root, "CTF")
    for name, value in {
        "PixelSize": px,
        "Cs": series.spherical_aberration_mm,
        "Voltage": series.voltage_kv,
        "Amplitude": series.amplitude_contrast,
        "Defocus": float(np.mean([tilt.defocus_um for tilt in tilts])),
    }.items():
        ElementTree.SubElement(ctf, "Param", {"Name": name, "Value": _fixed(value)})
    _grid(root, "GridCTF", [tilt.defocus_um for tilt in tilts])
    _grid(root, "GridCTFDefocusDelta", [tilt.defocus_delta_um for tilt in tilts])
    _grid(root, "GridCTFDefocusAngle", [tilt.defocus_angle_deg for tilt in tilts])
    _grid(root, "GridCTFPhase", [tilt.phase_shift_pi for tilt in tilts])
    ElementTree.indent(root)
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        + ElementTree.tostring(root, encoding="unicode")
        + "\n"
    )


def tomostar_text(tilts: Sequence[WarpTilt]) -> str:
    labels = ("wrpMovieName", "wrpAngleTilt", "wrpAxisAngle", "wrpDose")
    rows = [(t.movie, t.angle_deg, t.axis_angle_deg, t.dose) for t in tilts]
    return star_text([("", labels, rows)])


def particles_text(
    particles: Sequence[RelionParticle], volume_xyz: Sequence[int], pixel_angstrom: float
) -> str:
    """The table `MTools create_species --particles_relion` reads: positions in pixels
    from the corner of the source's volume, no origins, the tilt series by its .tomostar."""

    labels = (
        "rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ",
        "rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnRandomSubset",
    )  # fmt: skip
    rows = []
    for one in particles:
        position = warp_coordinate_px(one.centred_angstrom, volume_xyz, pixel_angstrom)
        rows.append((f"{one.tomogram}.tomostar", *(float(v) for v in position),
                     *one.angles_deg, one.half))  # fmt: skip
    return star_text([("", labels, rows)])


def write_tilts(series: TiltSeriesSet, order: Sequence[int], folder: Path) -> tuple[int, int]:
    """Each view as `<folder>/<name>_<NNN>.mrc`, NNN from 1 in `order`, and a link to it
    in `<folder>/average/`, where Warp looks for a tilt movie's average. The images'
    even size (x, y) is returned."""

    (folder / "average").mkdir(parents=True, exist_ok=True)
    opened: dict[Path, mrcfile.mrcmemmap.MrcMemmap] = {}
    size: tuple[int, int] | None = None
    try:
        for number, index in enumerate(order, start=1):
            view = series.views[index]
            if view.image not in opened:
                if view.section is None:
                    for handle in opened.values():
                        handle.close()
                    opened.clear()
                opened[view.image] = mrcfile.mmap(view.image, mode="r", permissive=True)
            data = opened[view.image].data
            if data.ndim == 3:
                section = 1 if view.section is None else view.section
                if not 1 <= section <= data.shape[0]:
                    raise ValueError(f"{view.image} has no section {section}")
                image = data[section - 1]
            else:
                image = data
            ny, nx = image.shape
            even = (nx - nx % 2, ny - ny % 2)
            if size is not None and even != size:
                raise ValueError(f"{series.name}: tilt images of different sizes")
            size = even
            name = movie_name(series.name, number)
            with mrcfile.new(folder / name, overwrite=True) as out:
                out.set_data(np.asarray(image[: even[1], : even[0]], dtype=np.float32))
                out.voxel_size = series.pixel_angstrom
            link = folder / "average" / name
            link.unlink(missing_ok=True)
            link.symlink_to(Path("..") / name)
    finally:
        for handle in opened.values():
            handle.close()
    assert size is not None
    return size


def movie_name(series: str, number: int) -> str:
    return f"{series}_{number:03d}.mrc"


@dataclass(frozen=True)
class WrittenSeries:
    name: str
    tilts: int
    particles: int
    size_xyz: tuple[int, int, int]
    level_x_deg: float
    dropped_px: float
    defocus_um: tuple[float, float]


def write_project(
    folder: Path,
    tomograms: Mapping[str, TiltSeriesSet],
    particles: Sequence[RelionParticle],
) -> list[WrittenSeries]:
    """The Warp folders and the particle table: `tilts/`, `tomostar/`,
    `warp_tiltseries/`, `particles.star`. Series without particles are left out."""

    count: dict[str, int] = {}
    for one in particles:
        count[one.tomogram] = count.get(one.tomogram, 0) + 1
    unknown = sorted(set(count) - set(tomograms))
    if unknown:
        raise ValueError(f"particles of tomograms not in tomograms.star: {', '.join(unknown)}")
    chosen = [tomograms[name] for name in sorted(count)]
    if not chosen:
        raise ValueError("no particles")
    volume, pixel = source_volume(chosen)
    (folder / TOMOSTAR).mkdir(parents=True, exist_ok=True)
    (folder / PROCESSING).mkdir(parents=True, exist_ok=True)
    written = []
    for series in chosen:
        level_x = level_x_deg(series)
        # Warp keeps a series sorted by its own tilt angle, -ytilt.
        order = sorted(range(len(series.views)), key=lambda i: -series.views[i].ytilt_deg)
        tilts = [
            warp_tilt(series.views[index], series, level_x,
                      f"../{TILTS}/{movie_name(series.name, number)}")
            for number, index in enumerate(order, start=1)
        ]  # fmt: skip
        image = write_tilts(series, order, folder / TILTS)
        (folder / PROCESSING / f"{series.name}.xml").write_text(
            series_xml(series, tilts, level_x=level_x, image_size_xy=image, volume_xyz=volume)
        )
        (folder / TOMOSTAR / f"{series.name}.tomostar").write_text(tomostar_text(tilts))
        defoci = [tilt.defocus_um for tilt in tilts]
        written.append(
            WrittenSeries(
                name=series.name,
                tilts=len(tilts),
                particles=count[series.name],
                size_xyz=series.size_xyz,
                level_x_deg=level_x,
                dropped_px=dropped_px(series, level_x),
                defocus_um=(min(defoci), max(defoci)),
            )
        )
    (folder / "particles.star").write_text(particles_text(particles, volume, pixel))
    return written


def binary_mask(mask_zyx: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """RELION's soft mask as M takes one: tight and binary, which M widens itself."""

    mask = (np.asarray(mask_zyx) >= threshold).astype(np.float32)
    if not mask.any() or mask.all():
        raise ValueError(f"the mask is empty or full at {threshold:g}")
    return mask


# Predictions, for checks -------------------------------------------------------


def relion_defocus_um(
    view: TiltView, series: TiltSeriesSet, centred_angstrom: Sequence[float]
) -> float:
    """The mean defocus RELION gives a particle on a view (`Tomogram::getCtf`)."""

    depth = float(view.rotation()[2] @ np.asarray(centred_angstrom, dtype=float))
    mean = (view.defocus_u_angstrom + view.defocus_v_angstrom) / 2
    return (mean + series.hand * depth) * 1e-4


def relion_position_px(
    view: TiltView,
    series: TiltSeriesSet,
    centred_angstrom: Sequence[float],
    image_size_xy: Sequence[int],
) -> np.ndarray:
    """Where RELION puts a particle on a view, 0-based pixels of the image."""

    size = np.array(series.size_xyz)
    voxel = np.asarray(centred_angstrom, dtype=float) / series.pixel_angstrom + size / 2
    shift = np.array([view.xshift_angstrom, view.yshift_angstrom]) / series.pixel_angstrom
    centre = np.array([n // 2 for n in image_size_xy], dtype=float)
    return np.asarray(centre + shift + view.rotation()[:2] @ (voxel - size // 2))


def nyquist_angstrom(pixel_angstrom: float) -> float:
    if not math.isfinite(pixel_angstrom) or pixel_angstrom <= 0:
        raise ValueError(f"the maps' header gives a pixel of {pixel_angstrom} A")
    return 2 * pixel_angstrom
