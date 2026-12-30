# From RELION 5 to M

`scripts/export_m.py` turns a finished RELION 5 refinement into a folder in which
Warp's M runs: `tomobear.m_export` writes the files, `m_commands.sh` has the WarpTools,
MTools and MCore lines. Nothing is submitted.

```bash
python3 scripts/export_m.py <RELION export> --dry-run
python3 scripts/export_m.py <RELION export>
# on a node with GPUs, WARP_MODULE or WARP_HOME set:
bash <RELION export>/m/<job>/m_commands.sh check
bash <RELION export>/m/<job>/m_commands.sh refine
```

**State on 30 December 2026.** The files are checked against RELION and against
warpylib, which reimplements Warp's tilt series model (below), and every command of
`m_commands.sh check` has run with the real programs, in two jobs: Warp 2.0.0dev41 on
max, on ribo-mdc at bin 8 (1265 particles, 5 series, RELION 36.1 A). `refine` has not
run.

- The defocus hand (job 4263388): `ts_defocus_hand --check` gave an average correlation
  of -0.985, which is rlnTomoHand -1 as RELION had it.
- `MCore --iter 0` (job 4263660) reconstructed from RELION's poses at 36.8 A; M gave
  RELION's own half maps 36.5 A.
- M's map lies on RELION's: correlation 0.994 in the mask at 36 A, and the best small fit
  moves it 0.00 voxel and turns it 0.00 degrees (the same fit finds a 1 voxel z shift put
  into RELION's map). Mirrored, it reaches 0.955 at the best of 400 refined orientations.
- The two maps' FSC stays at 0.65 or more to about 22 A, where either's half maps no
  longer agree (0.1 or less past 35 A). They share their noise there, which they can only
  do if M took the same places in the images at the same angles.

What this run cannot show is accuracy finer than its 19.6 A limit. RELION's own HIV
tutorial project (EMPIAR-10164, in Munich, tried with `--dry-run` only) is for that: its
`Refine3D/bin1`, 3.99 A with its mask, before CtfRefine and Polish, has an x tilt of 0 in
every view and no particle trajectories, so nothing but the per-tilt scale factors is
left behind, and `MCore --iter 0` should come out near 4 A. RyR1 at bin 8 has had a dry
run too.

**Installing Warp.** The conda package 2.0.0dev41 does not limit PyTorch's version, and
conda gives it 2.14, which no longer has a function (`cholesky`) that Warp's
`libLibTorchSharp.so` calls: `create_species` then stops with `Unable to load shared
library 'LibTorchSharp'`. PyTorch 2.13 still has it: add `"pytorch=2.13.*=cuda129*"` to
the installation. `ldd -r $CONDA_PREFIX/lib/libLibTorchSharp.so | grep undefined` prints
nothing when the two fit.

## Where the numbers come from

Everything is read from RELION's files, starting at the optimisation set: the tilt
series tables for geometry and CTF, the particle table for positions and poses. CtfRefine
and Polish change the first two, and poses go with the geometry they were refined in, so
the registry's alignment is not read again.

By default the last finished Refine3D of an `export_relion.py` folder is taken, with its
unfiltered half maps, the mask it was given, its diameter and symmetry. Any other result
(Polish, CtfRefine, a reconstruction) is given by `--optimisation-set`, `--half1`,
`--half2`, `--mask`, `--diameter`, `--symmetry` and `--out`.

## The frame, and the z shift

RELION reconstructs IMOD's standard orientation; the pipeline's canonical tomogram is
that reversed in z, a mirror image ([relion_export.md](relion_export.md)). M gets
RELION's frame, so there is no mirror between RELION and M:

| Warp | from RELION |
|---|---|
| tilt angle | -rlnTomoYTilt |
| axis angle | rlnTomoZRot |
| level angle x (one a series) | the median rlnTomoXTilt |
| axis offset | rlnTomoX/YShiftAngst, plus half a pixel's projection on each odd axis |
| particle position | rlnCenteredCoordinate - A_subtomogram rlnOrigin, from the volume's centre |
| particle angles | A_subtomogram A_particle |
| half maps, mask | as they are, the mask made binary at 0.5 |

The z shift over the whole path:

1. IMOD's `tilt -SHIFT 0,z` moves the centre of rotation to (Nz - 1)/2 - z in the
   standard orientation.
2. `relion_export` puts that into each view's rlnTomoX/YShiftAngst.
3. `m_export` copies those shifts. It adds no z of its own.
4. M has one volume size for a whole data source and measures from its centre. Series of
   different thickness are therefore written into one volume, the largest on each axis,
   with every particle at its distance from the centre. From each tomogram's own corner,
   particles of a thinner one would move by half the difference.

This is not the frame of `tomobear.warp_export`, the bridge to miss-alignment: there
Warp's angle is the .tlt angle and its volume the canonical, mirrored one. That is
harmless for shifts, but a map refined in it would be the mirror image of RELION's, and
the defocus hand below changes sign. Do not give M that bridge's XML.

M's map has the hand of RELION's. Whether that is the molecule's is another question, and
the defocus hand does not answer it: compare the map with a known structure.

## The CTF and the defocus hand

| Warp | from RELION |
|---|---|
| GridCTF (um) | (rlnDefocusU + rlnDefocusV) / 2 |
| GridCTFDefocusDelta (um) | rlnDefocusU - rlnDefocusV |
| GridCTFDefocusAngle | rlnDefocusAngle |
| GridCTFPhase (pi) | rlnPhaseShift / 180 |
| Dose | rlnMicrographPreExposure |
| AreAnglesInverted | True for rlnTomoHand -1, False for +1 |

Both programs give a particle the tilt's defocus changed by its depth from the volume's
centre. In this frame rlnTomoHand -1 is Warp's "flip". In the mirrored frame it would be
"no flip". Warp's own RELION export (`GetRelionHand`) pairs them the other way round for
the matrix it writes; read against RELION's `getCtf` that looks inconsistent, and the
check below, which asks RELION, supports the pairing here.

What the check settles is that M and RELION use the **same** defocus for a particle. That
rlnTomoHand -1 is **right** for a microscope is RELION's convention, and the data have to say it.
`m_commands.sh check` measures it: WarpTools fits each tilt image on a 2 x 2 grid
(`fs_ctf`) and `ts_defocus_hand --check` compares the gradient with the geometry. It
expects a negative correlation for hand -1 and stops before M when

- the sign is the other one (then RELION refined with the wrong defocus too: refine there
  again with the other hand, and export again), or
- the correlation is below 0.3 in size, a threshold of ours: Warp goes by the sign alone.

`HAND=keep` goes on all the same.

## Checked

`scripts/m_geometry_check.py`, 29 December 2026, about a minute on a Mac (warpylib
1.3.0, torch 2.6.0, RELION 5.0):

- **Positions, defocus, rotations** of 12 particles in two synthetic series (odd and even
  sizes, x tilt -3.5 deg, both hands): warpylib's from the export's files against RELION's
  formulas, below 0.001 px, 0.001 nm and 0.001 deg. The other hand would be up to 156 nm
  off, and each tomogram's own corner up to 38.5 px.
- **CTF, by RELION itself.** `relion_tomo_subtomo` cut a point out of synthetic tilt images
  and multiplied it by its CTF for a particle 46 nm from the centre. That CTF and
  warpylib's from the export correlate at 0.9998 or more on every tilt, for both hands,
  with astigmatism and a phase shift. With the hand turned over the correlation falls to
  0.17 on the tilt where it matters most, with the astigmatism turned by 90 degrees to
  0.28 or less, without the phase shift to 0.82.
- **Images, with a z shift.** EMPIAR-10164 TS_01 reconstructed by IMOD with
  `-SHIFT 0,20` and through relion_export, m_export and warpylib: NCC 0.949 in the standard
  orientation, 0.011 in the next; shift 0.00 voxel at the centre, at most 0.07 in the
  quarters. Told -20 instead, the volume is 40 voxels off in z and the check fails.

## Not carried over

The export names each of these when RELION has it:

- Polish's particle trajectories; M refines image and volume warps of its own.
- Beam tilt, Zernike terms, anisotropic magnification, per-tilt scale factors.
- An x tilt per view, when they differ (Warp has one per series).

M works on the motion-corrected tilt images, so it cannot refine the frames' alignment
(`--refine_tiltmovies`).

## Open

- The first run with the real programs, and whether `MCore --iter 0` gives RELION's
  resolution from RELION's poses. That is the check that covers everything at once.
- **After Polish** RELION's x tilt differs from view to view and Warp's cannot. In the
  tutorial's last cycle that is up to 70 A at the corners of TS_54's 4000 x 4000 x 2000
  volume, 4 to 17 A in the other four series; less for particles near the centre, and not
  measured at their positions. The export says it and goes on. M's volume warp grid could
  carry it; not built. Until then give M a refinement from before Polish.
- The defocus hand on our data, from `ts_defocus_hand`.
- The astigmatism angle: RELION and M use it alike (above), but the turn from the aligned
  stack, where CTFFIND fits, to the raw images is still not measured
  ([relion_export.md](relion_export.md), Open).
- `fs_ctf` on tilt images binned to 4 A or so has little to fit; if the hand comes out
  unclear, export RELION's set at a finer `--stack-binning`.
- The image warp grid. `IMAGEWARP` is 1x1 unless set; how fine it can be depends on the
  particles in a tilt image and is not tried yet.
