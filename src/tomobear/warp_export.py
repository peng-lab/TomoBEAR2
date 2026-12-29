"""Tilt series for Warp's tools: a series' XML and stack, and its shifts back.

miss-alignment (warpem) reads and writes Warp's tilt-series XML through
warpylib. M reads files of the same kind, but not these: its export is
tomobear.m_export, in RELION's frame, the mirror image of the one here. Only
the global geometry crosses: a rotation, a tilt angle and a shift per image,
and one x-axis tilt per series. Warp's deformation grids
(GridMovementX/Y, GridVolumeWarpX/Y/Z), which miss-alignment's local [3, 3]
mode and M write, have no place in an IMOD transform, and reading them back is
refused rather than flattened.

The pipeline's tomogram is IMOD's (see tomobear.relion_export for the measured
model). In IMOD's standard orientation, a voxel `v` (pixels of the stack read,
0-based) lands on the raw tilt image at

    u = c + A^-1 ([Ry(theta) Rx(-xtilt)]_xy (v - C) - D),
    c = (n - 1) / 2,  C = ((Nx - 1)/2, (Ny - 1)/2, (Nz - 1)/2 - zshift),

with the view's transform `A`, `D` (raw image to aligned), its tilt angle
`theta`, tilt's -XAXISTILT `xtilt` and -SHIFT 0,zshift. The pipeline's
canonical volume is that orientation reversed in z, where the same point is

    u = c + A^-1 ([Ry(-theta) Rx(xtilt)]_xy (v - C') - D),
    C' = ((Nx - 1)/2, (Ny - 1)/2, (Nz - 1)/2 + zshift).

warpylib (1.3.0, tilt_series/positions.py) projects a point `v` of its volume
(Angstrom; pixel i centred at i times the pixel) to

    u = n/2 + offset + [Euler(0, angle, -axis) RotateX(level_x)]_xy (v - N/2),

and its matrix equals Rz(axis) Ry(-angle) Rx(level_x) (checked against
warpylib's own euler_to_matrix and rotate_x to 1e-16). So Warp's volume is the
pipeline's canonical one, voxel for voxel, when

    angle   = theta (the .tlt angle; WarpTools' ts_import negates an mdoc's unless
              --dont_invert is given, and its volume is then IMOD's standard one)
    axis    = the rotation of A^-1
    level_x = xtilt
    offset  = (c - n/2) - A^-1 D + [R]_xy (N/2 - C'),

`R` the rotation above. Particle positions of the pipeline's tomograms are then
Warp's without a mirror. Nothing CTF is exported, as miss-alignment runs with
apply_ctf False by default, so AreAnglesInverted has no effect here; in this
mirrored frame it would be False for RELION's rlnTomoHand -1, the opposite of
tomobear.m_export's.

What Warp's model cannot hold is reported, as in the RELION export: a rotation
per image, so tiltalign's per-view magnification and any stretch or skew are
dropped (`WarpView.dropped_px`).

warpylib refuses images of odd size (ops/resize.py), and binning makes them
(TS_01 at bin8 is 959 pixels wide), so an odd image loses its last column or
row. Pixel indices do not move, so IMOD's centre stays (n - 1)/2 of the image
IMOD read, `n` the binned size, while Warp's is half the exported one: `c` and
`n/2` above are of two sizes (`WarpGeometry.imod_image_size_xy` and
`image_size_xy`).

The files follow warpylib's layout: `<folder>/<name>.xml` and the stack at
`<folder>/tiltstack/<name>/<name>.st`, which miss-alignment reads when it is
run without --prepare-stacks. `<folder>/<name>.tomobear.json` records what the
export was made from, so that the shifts can be brought back to the same
alignment.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ElementTree
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import mrcfile  # type: ignore[import-untyped]
import numpy as np

from tomobear.backends.alignment import write_binned_mrc_stack
from tomobear.models import AlignmentTransform, TiltAlignment
from tomobear.relion_export import (
    SeriesSources,
    _nearest_rotation_deg,
    _rows_inputs,
    rotation_x,
    rotation_y,
    rotation_z,
)

SIDECAR_SUFFIX = ".tomobear.json"
# Warp's deformation grids; any nonzero node is geometry an IMOD transform cannot hold.
DEFORMATION_GRIDS = (
    "GridMovementX",
    "GridMovementY",
    "GridVolumeWarpX",
    "GridVolumeWarpY",
    "GridVolumeWarpZ",
    "GridAngleX",
    "GridAngleY",
    "GridAngleZ",
)
# What reading back allows of the numbers the export wrote and Warp's tools must
# not change: the XML holds 9 significant digits.
ANGLE_TOLERANCE_DEG = 1e-3
DIMENSION_TOLERANCE_ANGSTROM = 1e-2


@dataclass(frozen=True)
class WarpGeometry:
    """One exported series, in pixels of the exported stack.

    `image_size_xy` is the exported images', even; `imod_image_size_xy` the
    binned images' before that, whose centre is IMOD's. `volume_size_xyz` is
    the pipeline's tomogram in those pixels, `z_shift_px` tilt's -SHIFT z and
    `x_axis_tilt_deg` its -XAXISTILT.
    """

    image_size_xy: tuple[int, int]
    imod_image_size_xy: tuple[int, int]
    volume_size_xyz: tuple[int, int, int]
    x_axis_tilt_deg: float
    z_shift_px: float
    pixel_angstrom: float

    def __post_init__(self) -> None:
        if self.pixel_angstrom <= 0:
            raise ValueError("the pixel size must be positive")
        if min(self.image_size_xy) < 1 or min(self.volume_size_xyz) < 1:
            raise ValueError("image and volume sizes must be positive")
        if any(
            not 0 <= imod - exported <= 1
            for imod, exported in zip(self.imod_image_size_xy, self.image_size_xy, strict=True)
        ):
            raise ValueError(
                f"the exported images {self.image_size_xy} must be IMOD's"
                f" {self.imod_image_size_xy} or one pixel less"
            )

    def image_dimensions_angstrom(self) -> tuple[float, float]:
        nx, ny = self.image_size_xy
        return (nx * self.pixel_angstrom, ny * self.pixel_angstrom)

    def volume_dimensions_angstrom(self) -> tuple[float, float, float]:
        nx, ny, nz = self.volume_size_xyz
        return (nx * self.pixel_angstrom, ny * self.pixel_angstrom, nz * self.pixel_angstrom)

    def _image_term(self) -> np.ndarray:
        """c - n/2: IMOD's centre of 0-based pixel centres against Warp's."""

        imod = np.array(self.imod_image_size_xy, dtype=float)
        return (imod - 1) / 2 - np.array(self.image_size_xy, dtype=float) / 2

    def _volume_term(self) -> np.ndarray:
        """N/2 - C' in the canonical orientation."""

        return np.array([0.5, 0.5, 0.5 - self.z_shift_px])


@dataclass(frozen=True)
class WarpView:
    """One image's Angles, AxisAngle and AxisOffsetX/Y (Angstrom) in Warp's XML."""

    angle_deg: float
    axis_angle_deg: float
    offset_x_angstrom: float
    offset_y_angstrom: float
    dropped_px: float


def warp_rotation(angle_deg: float, axis_angle_deg: float, level_angle_x_deg: float) -> np.ndarray:
    """Warp's tilt matrix for a view, `Euler(0, angle, -axis) RotateX(level_x)`."""

    return rotation_z(axis_angle_deg) @ rotation_y(-angle_deg) @ rotation_x(level_angle_x_deg)


def _matrix(transform: AlignmentTransform) -> np.ndarray:
    return np.array([[transform.a11, transform.a12], [transform.a21, transform.a22]], dtype=float)


def warp_view(transform: AlignmentTransform, geometry: WarpGeometry) -> WarpView:
    """Warp's numbers for one view; `transform`'s shift in pixels of the exported stack."""

    matrix = _matrix(transform)
    inverse = np.linalg.inv(matrix)
    axis = _nearest_rotation_deg(inverse)
    rotation = warp_rotation(transform.tilt_angle_deg, axis, geometry.x_axis_tilt_deg)
    offset_px = (
        geometry._image_term()
        - inverse @ np.array([transform.shift_x_px, transform.shift_y_px])
        + rotation[:2] @ geometry._volume_term()
    )
    nx, ny, _ = geometry.volume_size_xyz
    half_x, half_y = (nx - 1) / 2, (ny - 1) / 2
    corners = np.array([[half_x, half_y], [half_x, -half_y], [-half_x, half_y], [-half_x, -half_y]])
    dropped = float(
        np.max(np.linalg.norm(corners @ (rotation_z(axis)[:2, :2] - inverse).T, axis=1))
    )
    return WarpView(
        angle_deg=float(transform.tilt_angle_deg),
        axis_angle_deg=axis,
        offset_x_angstrom=float(offset_px[0] * geometry.pixel_angstrom),
        offset_y_angstrom=float(offset_px[1] * geometry.pixel_angstrom),
        dropped_px=dropped,
    )


def shift_from_offset(
    transform: AlignmentTransform, offset_xy_angstrom: Sequence[float], geometry: WarpGeometry
) -> tuple[float, float]:
    """The shift `D` (pixels of the exported stack) that gives `transform`'s view
    Warp's offset `offset_xy_angstrom`, its matrix and angles left as they are:
    the inverse of `warp_view` for a new offset."""

    matrix = _matrix(transform)
    axis = _nearest_rotation_deg(np.linalg.inv(matrix))
    rotation = warp_rotation(transform.tilt_angle_deg, axis, geometry.x_axis_tilt_deg)
    offset_px = np.asarray(offset_xy_angstrom, dtype=float) / geometry.pixel_angstrom
    shift = matrix @ (geometry._image_term() + rotation[:2] @ geometry._volume_term() - offset_px)
    return float(shift[0]), float(shift[1])


def imod_position(
    transform: AlignmentTransform, geometry: WarpGeometry, position_xyz: Sequence[float]
) -> np.ndarray:
    """Where IMOD puts a point of the canonical volume (0-based pixels of the
    exported stack) on the raw image of the view, with the full transform."""

    nx, ny, nz = geometry.volume_size_xyz
    centre = np.array([(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2 + geometry.z_shift_px])
    projection = (rotation_y(-transform.tilt_angle_deg) @ rotation_x(geometry.x_axis_tilt_deg))[:2]
    image_centre = (np.array(geometry.imod_image_size_xy, dtype=float) - 1) / 2
    aligned = projection @ (np.asarray(position_xyz, dtype=float) - centre)
    shift = np.array([transform.shift_x_px, transform.shift_y_px])
    return image_centre + np.linalg.inv(_matrix(transform)) @ (aligned - shift)


def warp_position(
    view: WarpView, geometry: WarpGeometry, position_xyz: Sequence[float]
) -> np.ndarray:
    """Where Warp's global model puts the same point, in the same pixels."""

    rotation = warp_rotation(view.angle_deg, view.axis_angle_deg, geometry.x_axis_tilt_deg)
    volume_centre = np.array(geometry.volume_size_xyz, dtype=float) / 2
    image_centre = np.array(geometry.image_size_xy, dtype=float) / 2
    offset = np.array([view.offset_x_angstrom, view.offset_y_angstrom]) / geometry.pixel_angstrom
    return image_centre + offset + rotation[:2] @ (np.asarray(position_xyz) - volume_centre)


# The XML ---------------------------------------------------------------------


def _number(value: float) -> str:
    return f"{value:.9g}"


def _lines(values: Sequence[object]) -> str:
    return "\n".join(str(value) for value in values)


def tilt_series_xml(
    views: Sequence[WarpView],
    geometry: WarpGeometry,
    *,
    doses: Sequence[float],
    movie_names: Sequence[str],
) -> str:
    """Warp's tilt-series XML for the views, every one in use.

    No CTF and no grids: warpylib then takes its defaults (no CTF, flat grids).
    """

    if not views:
        raise ValueError("a series needs at least one view")
    if len(doses) != len(views) or len(movie_names) != len(views):
        raise ValueError("one dose and one movie name per view")
    image_x, image_y = geometry.image_dimensions_angstrom()
    volume = geometry.volume_dimensions_angstrom()
    root = ElementTree.Element(
        "TiltSeries",
        {
            "AreAnglesInverted": "False",
            "PlaneNormal": "0, 0, 0",
            "LevelAngleX": _number(geometry.x_axis_tilt_deg),
            "LevelAngleY": "0",
            "Bfactor": "0",
            "Weight": "1",
            "MagnificationCorrection": "1, 0, 0, 1",
            "VolumeDimensionsAngstrom": ", ".join(_number(v) for v in volume),
            "ImageDimensionsAngstrom": f"{_number(image_x)}, {_number(image_y)}",
            "UnselectFilter": "False",
            "CTFResolutionEstimate": "0",
        },
    )
    columns = {
        "Angles": [_number(view.angle_deg) for view in views],
        "Dose": [_number(dose) for dose in doses],
        "UseTilt": ["True"] * len(views),
        "AxisAngle": [_number(view.axis_angle_deg) for view in views],
        "AxisOffsetX": [_number(view.offset_x_angstrom) for view in views],
        "AxisOffsetY": [_number(view.offset_y_angstrom) for view in views],
        "MoviePath": list(movie_names),
        "FOVFraction": ["1"] * len(views),
    }
    for tag, values in columns.items():
        ElementTree.SubElement(root, tag).text = _lines(values)
    ElementTree.indent(root)
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        + ElementTree.tostring(root, encoding="unicode")
        + "\n"
    )


@dataclass(frozen=True)
class WarpXml:
    """What reading back needs of a tilt-series XML."""

    angles_deg: tuple[float, ...]
    axis_angles_deg: tuple[float, ...]
    offsets_x_angstrom: tuple[float, ...]
    offsets_y_angstrom: tuple[float, ...]
    use_tilt: tuple[bool, ...]
    level_angle_x_deg: float
    level_angle_y_deg: float
    image_dimensions_angstrom: tuple[float, ...]
    volume_dimensions_angstrom: tuple[float, ...]
    deformed_grids: tuple[str, ...]


def _column(root: ElementTree.Element, tag: str) -> list[str]:
    element = root.find(tag)
    if element is None or not (element.text or "").strip():
        return []
    return [line.strip() for line in (element.text or "").strip().split("\n") if line.strip()]


def read_tilt_series_xml(path: Path) -> WarpXml:
    root = ElementTree.parse(path).getroot()
    if root.tag != "TiltSeries":
        raise ValueError(f"{path}: not a Warp tilt-series XML (root <{root.tag}>)")
    angles = [float(v) for v in _column(root, "Angles")]
    n = len(angles)

    def per_view(tag: str, default: float) -> tuple[float, ...]:
        values = [float(v) for v in _column(root, tag)] or [default] * n
        if len(values) != n:
            raise ValueError(f"{path}: {len(values)} {tag} values for {n} angles")
        return tuple(values)

    use = _column(root, "UseTilt") or ["True"] * n
    if len(use) != n:
        raise ValueError(f"{path}: {len(use)} UseTilt values for {n} angles")
    deformed = []
    for tag in DEFORMATION_GRIDS:
        element = root.find(tag)
        if element is not None and any(
            float(node.get("Value", "0")) != 0.0 for node in element.iter("Node")
        ):
            deformed.append(tag)

    def dims(name: str) -> tuple[float, ...]:
        text = root.get(name, "")
        return tuple(float(v) for v in text.split(",")) if text.strip() else ()

    return WarpXml(
        angles_deg=tuple(angles),
        axis_angles_deg=per_view("AxisAngle", 0.0),
        offsets_x_angstrom=per_view("AxisOffsetX", 0.0),
        offsets_y_angstrom=per_view("AxisOffsetY", 0.0),
        use_tilt=tuple(value == "True" for value in use),
        level_angle_x_deg=float(root.get("LevelAngleX") or 0.0),
        level_angle_y_deg=float(root.get("LevelAngleY") or 0.0),
        image_dimensions_angstrom=dims("ImageDimensionsAngstrom"),
        volume_dimensions_angstrom=dims("VolumeDimensionsAngstrom"),
        deformed_grids=tuple(deformed),
    )


# A series of the registry ------------------------------------------------------


@dataclass(frozen=True)
class WarpExport:
    """What an export wrote and what reading back needs (the sidecar)."""

    name: str
    tomogram_id: str
    alignment_stage: str
    stack_binning: int
    raw_pixel_angstrom: float
    geometry: WarpGeometry
    z_values: tuple[int, ...]
    views: tuple[WarpView, ...]
    dropped_px_max: float
    notes: tuple[str, ...]
    # The registry id of the fine alignment the views were taken from, which
    # reading back into the registry starts from; None when the caller had none.
    alignment_id: str | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> WarpExport:
        data = json.loads(text)
        geometry = data.pop("geometry")
        geometry["image_size_xy"] = tuple(geometry["image_size_xy"])
        geometry["imod_image_size_xy"] = tuple(geometry["imod_image_size_xy"])
        geometry["volume_size_xyz"] = tuple(geometry["volume_size_xyz"])
        return cls(
            geometry=WarpGeometry(**geometry),
            views=tuple(WarpView(**view) for view in data.pop("views")),
            z_values=tuple(int(z) for z in data.pop("z_values")),
            notes=tuple(data.pop("notes")),
            **data,
        )


def xml_path(folder: Path, name: str) -> Path:
    return folder / f"{name}.xml"


def stack_path(folder: Path, name: str) -> Path:
    """Where warpylib's TiltSeries looks for the stack of `<folder>/<name>.xml`."""

    return folder / "tiltstack" / name / f"{name}.st"


def sidecar_path(folder: Path, name: str) -> Path:
    return folder / f"{name}{SIDECAR_SUFFIX}"


def export_series(
    sources: SeriesSources,
    folder: Path,
    *,
    stack_binning: int | None = None,
    dose_per_tilt: float | None = None,
    alignment_id: str | None = None,
) -> WarpExport:
    """Write the series' XML, stack and sidecar into `folder`.

    The views are the tomogram's, binned `stack_binning` times (by default as
    much as the tomogram is; it must divide the tomogram's binning, so that the
    tomogram is a whole number of stack pixels). Doses are the RELION export's
    pre-exposures (dose before each view), with its fallbacks named in `notes`.
    `alignment_id`, the registry id of `sources.alignment`, goes into the
    sidecar for reading back.
    """

    tomogram = sources.tomogram
    tomogram_binning = int(tomogram.binning or sources.final_stack.binning or 1)
    binning = tomogram_binning if stack_binning is None else stack_binning
    if type(binning) is not int or binning < 1 or tomogram_binning % binning:
        raise ValueError(
            f"the stack's binning must divide the tomogram's ({tomogram_binning}), got {binning!r}"
        )
    raw_px = float(sources.final_stack.parameters["raw_pixel_spacing_angstrom"])
    stack_px = raw_px * binning
    included = tomogram.parameters.get("included_z_values") or [
        t.z_value for t in sources.alignment.transforms
    ]
    included_set = {int(z) for z in included}
    transforms = [t for t in sources.alignment.transforms if t.z_value in included_set]
    if len(transforms) != len(included_set):
        raise ValueError(f"{sources.name}: the tomogram's views are not all in the fine alignment")
    images = {image.z_value: image for image in sources.manifest.images}
    index_by_z = {image.z_value: i for i, image in enumerate(sources.manifest.images)}

    stack = stack_path(folder, sources.name)
    stack.parent.mkdir(parents=True, exist_ok=True)
    binned = stack.with_name(f".{stack.stem}.binned.mrc")
    write_binned_mrc_stack(
        sources.raw_stack.path,
        binned,
        binning=binning,
        source_pixel_spacing_angstrom=raw_px,
        section_indices=[index_by_z[t.z_value] for t in transforms],
    )
    try:
        imod_xy, image_xy = _even_copy(binned, stack, stack_px)
    finally:
        binned.unlink(missing_ok=True)

    nz, ny, nx = (int(size) for size in tomogram.shape or ())
    scale = tomogram_binning // binning
    geometry = WarpGeometry(
        image_size_xy=image_xy,
        imod_image_size_xy=imod_xy,
        volume_size_xyz=(scale * nx, scale * ny, scale * nz),
        x_axis_tilt_deg=float(tomogram.parameters.get("x_axis_tilt_deg", 0.0)),
        z_shift_px=scale * float(tomogram.parameters.get("z_shift_px", 0.0)),
        pixel_angstrom=stack_px,
    )
    pre, _defocus, _optics, relion_notes = _rows_inputs(sources, dose_per_tilt, raw_px)
    # Of the RELION export's fallbacks only the dose's apply: no CTF is written here.
    notes = [
        note.replace(", so RELION weights no tilt by dose", "")
        for note in relion_notes
        if note.startswith(("acquisition order", "dose", "no dose"))
    ]
    notes.append("no CTF written (miss-alignment runs with apply_ctf False)")
    views = [warp_view(_scaled(transform, binning), geometry) for transform in transforms]
    names = [_movie_name(images[t.z_value], sources.name) for t in transforms]
    xml = xml_path(folder, sources.name)
    xml.write_text(
        tilt_series_xml(
            views, geometry, doses=[pre[t.z_value] for t in transforms], movie_names=names
        )
    )
    exported = WarpExport(
        name=sources.name,
        tomogram_id=tomogram.id,
        alignment_stage=sources.alignment.stage,
        stack_binning=binning,
        raw_pixel_angstrom=raw_px,
        geometry=geometry,
        z_values=tuple(t.z_value for t in transforms),
        views=tuple(views),
        dropped_px_max=max(view.dropped_px for view in views),
        notes=tuple(notes),
        alignment_id=alignment_id,
    )
    sidecar_path(folder, sources.name).write_text(exported.to_json())
    return exported


def _even_copy(source: Path, target: Path, pixel_angstrom: float) -> tuple[tuple[int, int], ...]:
    """Copy the stack without an odd last column or row; the sizes before and after."""

    with mrcfile.mmap(source, mode="r", permissive=True) as mrc:
        views, ny, nx = (int(size) for size in mrc.data.shape)
        even_y, even_x = ny - ny % 2, nx - nx % 2
        with mrcfile.new_mmap(
            target, shape=(views, even_y, even_x), mrc_mode=2, overwrite=True
        ) as out:
            for view in range(views):
                out.data[view] = mrc.data[view, :even_y, :even_x]
            out.voxel_size = pixel_angstrom
    return (nx, ny), (even_x, even_y)


def _movie_name(image: object, series: str) -> str:
    """The view's frame file name, for MoviePath: the local file, else the mdoc's
    SubFramePath (a Windows path on most microscopes), else the series and z."""

    local = getattr(image, "local_frame_file", None)
    if local:
        return Path(local).name
    subframe = getattr(image, "subframe_path", None)
    if subframe:
        return str(subframe).replace("\\", "/").rsplit("/", 1)[-1]
    return f"{series}_{int(image.z_value):03d}"


def _scaled(transform: AlignmentTransform, binning: int) -> AlignmentTransform:
    return transform.model_copy(
        update={
            "shift_x_px": transform.shift_x_px / binning,
            "shift_y_px": transform.shift_y_px / binning,
        }
    )


def shifts_read_back(
    exported: WarpExport, alignment: TiltAlignment, xml: WarpXml
) -> list[AlignmentTransform]:
    """The alignment's transforms with the shifts of the XML (raw pixels).

    Refused unless the XML is the export's with only the offsets changed: the
    same views, all in use, the same angles, axes, level angles and dimensions,
    and no deformation grid. The views the export left out keep their shifts.
    """

    problems = []
    n = len(exported.views)
    if len(xml.angles_deg) != n:
        problems.append(f"{len(xml.angles_deg)} views, the export wrote {n}")
    else:
        if not all(xml.use_tilt):
            off = [z for z, use in zip(exported.z_values, xml.use_tilt, strict=True) if not use]
            problems.append(f"views no longer in use (z {off})")
        for what, read, wrote in (
            ("tilt angle", xml.angles_deg, [v.angle_deg for v in exported.views]),
            ("axis angle", xml.axis_angles_deg, [v.axis_angle_deg for v in exported.views]),
        ):
            moved = max(abs(a - b) for a, b in zip(read, wrote, strict=True))
            if moved > ANGLE_TOLERANCE_DEG:
                problems.append(f"a {what} changed by {moved:.4f} deg")
    geometry = exported.geometry
    if abs(xml.level_angle_x_deg - geometry.x_axis_tilt_deg) > ANGLE_TOLERANCE_DEG:
        problems.append(
            f"LevelAngleX is {xml.level_angle_x_deg}, the export wrote {geometry.x_axis_tilt_deg}"
        )
    if abs(xml.level_angle_y_deg) > ANGLE_TOLERANCE_DEG:
        problems.append(f"LevelAngleY is {xml.level_angle_y_deg}, the export wrote 0")
    for what, read, wrote in (
        (
            "ImageDimensionsAngstrom",
            xml.image_dimensions_angstrom,
            geometry.image_dimensions_angstrom(),
        ),
        (
            "VolumeDimensionsAngstrom",
            xml.volume_dimensions_angstrom,
            geometry.volume_dimensions_angstrom(),
        ),
    ):
        if len(read) != len(wrote) or any(
            abs(a - b) > DIMENSION_TOLERANCE_ANGSTROM for a, b in zip(read, wrote, strict=False)
        ):
            problems.append(f"{what} is {read}, the export wrote {wrote}")
    if xml.deformed_grids:
        problems.append(
            "local deformation an IMOD transform cannot hold: " + ", ".join(xml.deformed_grids)
        )
    if problems:
        raise ValueError(f"{exported.name}: cannot read the shifts back: " + "; ".join(problems))

    by_z = {t.z_value: t for t in alignment.transforms}
    missing = [z for z in exported.z_values if z not in by_z]
    if missing:
        raise ValueError(f"{exported.name}: the alignment has no transform for z {missing}")
    new_shift = {}
    for index, z_value in enumerate(exported.z_values):
        scaled = _scaled(by_z[z_value], exported.stack_binning)
        if not math.isclose(scaled.tilt_angle_deg, exported.views[index].angle_deg, abs_tol=1e-9):
            raise ValueError(
                f"{exported.name}: z {z_value} has another tilt angle than the export's alignment"
            )
        offset = (xml.offsets_x_angstrom[index], xml.offsets_y_angstrom[index])
        x, y = shift_from_offset(scaled, offset, geometry)
        new_shift[z_value] = (x * exported.stack_binning, y * exported.stack_binning)
    return [
        t.model_copy(
            update={"shift_x_px": new_shift[t.z_value][0], "shift_y_px": new_shift[t.z_value][1]}
        )
        if t.z_value in new_shift
        else t
        for t in alignment.transforms
    ]
