# IsoNet2 restoration

IsoNet2 (Liu et al. 2025, bioRxiv 10.64898/2025.12.09.693325;
github.com/IsoNet-cryoET/IsoNet2) trains one network per dataset. The network
fills the missing wedge, denoises and corrects the CTF amplitude. The pipeline
runs it in two steps:

- `train-restoration` trains on the tomograms of several series. It registers
  a `restoration_model` artifact scoped to every series it saw.
- `restore-tomogram` applies that model to one series. It registers a
  `denoised_tomogram` beside the tomogram. Later steps keep taking the
  tomogram unless they are told otherwise.

Two IsoNet2 methods are wired:

- `isonet2` trains and predicts on the full tomograms. It is the path for data
  without halves.
- `isonet2-n2n` (Noise2Noise) trains on the even and odd half tomograms of each
  series, made by `reconstruct-halves` (below). Prediction gives IsoNet2 both
  halves; IsoNet2 predicts each and averages them. The result is registered as
  the restored version of the full tomogram. This is the method of the paper's
  recipe.

## What IsoNet2 is given

**Orientation.** IsoNet2 builds its missing wedge in the (kz, kx) plane of the
volume as mrcfile reads it. A tilt θ in [tilt_min, tilt_max] samples the line
kz = tan θ · kx. The pipeline's canonical volume is IMOD's standard orientation
reversed in z, and that reversal turns the wedge over. So IsoNet2 is given the
canonical volume reversed in z, with the tilt range as reconstruction used it,
and its output is reversed back.

This was measured on 2026-12-15. Random tilt images over −60..+20 were
reconstructed with IMOD `tilt -PERPENDICULAR` and made canonical by
reconstruction's own writer. The canonical volume's sampled region is
[−20, +60] in IsoNet2's terms; the reversed volume's is [−60, +20].
`tests/test_isonet2.py::test_isonet2_wedge_matches_imod_reconstruction` repeats
this whenever IMOD is installed. It checks both lopsided ranges and both
orientations against IsoNet2's own mask code (mw2D, identical in 2.0.0-beta and
2.1.0).

**Tilt range.** This is the lowest and highest angle in the `.tlt` the
tomogram was reconstructed from. Each series has its own range: alignment and
correct-ctf leave out views. The pipeline writes IsoNet2's `tomograms.star`
itself, because IsoNet2's `prepare_star` takes one range for every tomogram.

**CTF.** By default the input is our CTF-corrected (phase-flipped) tomogram,
with `--CTF_mode network --isCTFflipped True`. This needs no second
reconstruction, and IsoNet2 sees the same tomogram that picking sees.

- Whether a tomogram was flipped is what reconstruction recorded on it
  (`ctf_corrected`). It is not an option.
- Training refuses a mix of flipped and unflipped tomograms, and prediction
  refuses a model trained the other way.
- The defocus (`rlnDefocus`) is the mean defocus of the view nearest 0° among
  the views the tomogram kept. It comes from the CTF model that corrected the
  tomogram.
- `CTF_mode` is always passed. The installed 2.0.0-beta defaults it to `None`,
  while 2.1.0 defaults it to `network`.

An unflipped tomogram also works (`isCTFflipped False`, with the series' CTF
model): that is the paper's route. Comparing the two routes is worth running
only if the default result looks clearly worse than the paper's figures. No
automatic metric exists, so the comparison is by eye, plus ResMap as in the
paper.

**Pixel size.** One network is trained at one pixel size, and prediction
refuses a tomogram at another.

## Half tomograms (`reconstruct-halves`)

`reconstruct-halves` splits the views of a series' full tomogram in two and
reconstructs each half. The split is by tilt: the views are ranked by angle
and taken alternately, so each half spans the whole range with twice the step.
This is the paper's "interleaved subsets"; the paper also recommends a split by
frames where the frames allow it, which the pipeline does not make.

- **Same geometry as the full tomogram.** Each half is IMOD `tilt` on the same
  aligned stack, with the full `.tlt` and `-INCLUDE` for its views, and the
  thickness, x-axis tilt, z shift and radial filter recorded on the full
  tomogram. The halves can be made after the full tomogram, without
  reconstructing it again. They are refused if the stack no longer holds the
  views the tomogram was made from.
- **Same scale.** IMOD weights by the number of views, so even + odd ≈ 2 ×
  full (measured: correlation 0.9997). Each half is √2 noisier.
- **Measured against a sub-stack.** A half equals `tilt` on a stack holding
  only its views, to 1e-4 of the standard deviation, once the images are
  zero-mean. With nonzero means, `tilt` fills rays that leave the images with
  the stack's mean, which differs between the stack and the sub-stack.
  `tests/test_reconstruction_halves.py` repeats this when IMOD is installed.
- **Where they go.** Beside the full tomogram, as `<stem>_even.zarr` and
  `<stem>_odd.zarr` with each half's own `.tlt` and `tilt` log. They are
  registered as tomograms with branch `even` and `odd`, which every step that
  takes a tomogram passes over: they are only read by name.
- **Stale halves.** Training and prediction refuse halves older than their full
  tomogram (it was reconstructed again after them); `reconstruct-halves
  --overwrite` makes them again.

## Commands

```bash
tomobear train-restoration \
  --manifest outputs/chlamy/manifests/A.json --manifest outputs/chlamy/manifests/B.json \
  --registry outputs/chlamy/artifacts.json --out outputs/chlamy \
  --name trial --variant bin4 --epochs 10 --save-interval 10 --isonet2-gpu-id 0

# Noise2Noise on the halves: make them for each series, then train with the method.
tomobear reconstruct-halves \
  --manifest outputs/chlamy/manifests/A.json --registry outputs/chlamy/artifacts.json \
  --variant bin4
tomobear train-restoration ... --method isonet2-n2n --mw-weight 20

tomobear restore-tomogram \
  --manifest outputs/chlamy/manifests/A.json \
  --registry outputs/chlamy/artifacts.json --out outputs/chlamy \
  --variant bin4 --isonet2-gpu-id 0

# The paper's second refine: masks from what the first network restored.
tomobear train-restoration ... --method isonet2-n2n --name second \
  --mw-weight 200 --cube-size 128 --epochs 100 --mask-from first
```

- **Training rounds.** IsoNet2 trains in rounds of `--save-interval` epochs,
  so `--epochs` must be a multiple of it. With fewer epochs than one round,
  refine trains nothing.
- **Subtomograms.** `--subtomos-per-tomogram` defaults to 3000 over the number
  of tomograms, as `prepare_star` does.
- **Where the model goes.** The model and its record go to
  `<out>/restoration_models/<name>/`:
  - `tomograms.star`;
  - the reversed input volumes;
  - `refine/` with the networks;
  - `refine.log`;
  - `training.json`.

  A failed refine keeps its log in `<name>.failed/`.
- **Choosing the model.** `restore-tomogram` takes `--model` (an id such as
  `isonet2_model:trial`), or the one model that covers the series. An
  `isonet2-n2n` model is given the series' halves.
- **`--mw-weight`.** Passed to IsoNet2 as is. Above 0, the n2n loss weighs the
  missing-wedge part by it; 0 or below is IsoNet2's default plain loss.
- **Finding IsoNet2.** Both commands find `isonet.py` on PATH (on max:
  `module load envs/isonet/v2.0-cu12.1`, IsoNet2 2.0.0-beta) or take
  `--isonet2-executable`.

## Order of work (Anna, 2026-12-15)

1. **A short trial of the step itself, on full tomograms.** One or two
   tomograms and a few epochs. It checks the orientation on real data, the
   CTF settings and the registration. It is not a control against the paper.
2. **A tilt split in reconstruction.** Even and odd views give two half
   tomograms. Built: `reconstruct-halves`.
3. **The paper's recipe on EMPIAR-11830, in `isonet2-n2n` on the halves.** This
   is the control against the paper. Its Methods ("Processing of FIB-milling
   cellular cryoET dataset EMPIAR-11830", read 2026-12-29):
   - 15 tomograms with mitochondria, binned by 4 to 7.84 Å, reconstructed by
     weighted back-projection from the deposited alignment and defocus;
   - a first refine at mw_weight 20, cube 96, B-factor 0, on 1500
     subtomograms, 100 per tomogram; its epochs are not given;
   - that network applied to all 15;
   - masks with IsoNet2's defaults: std 50%, density 50%, z_crop 0.2;
   - a final refine with those masks at mw_weight 200, cube 128, B-factor 0,
     on 1500 subtomograms for 100 epochs.

   The paper names neither its 15 tomograms nor whether they were halves,
   nor what the masks were made from, nor whether the final refine started
   from the first network. mw_weight acts only in `isonet2-n2n`. Read again
   on 2026-12-30, it also does not state the IsoNet2 version (only the
   GitHub repository), whether the tomograms were phase flipped, or the first
   refine's epochs (its general method gives about 50 to 100). In general it
   makes halves from even and odd frames or from interleaved tilts, and it
   recommends frames where possible. For 11830 it does not say which.

The full-tomogram mode stays as the permanent path for data without halves.

## Masks for the second refine (`--mask-from`)

`train-restoration --mask-from <model>` makes a mask for each tomogram from the
tomogram that model restored from it, and refine draws its subtomograms inside
the masks. The first network's own weights are not carried over. IsoNet2's
`pretrained_model` would also bring back that network's cube size (96, where
the second refine takes 128), and the paper does not say it continued one.

**What IsoNet2 2.0.0-beta does with a mask.** The tag's code was read on
2026-12-29.

- `make_mask` bins the volume by 2 and smooths it. It keeps about
  density_percentage % of the voxels with the highest local maximum of the
  negated volume, so dense and dark voxels. It keeps about std_percentage % of
  those with the highest local standard deviation. It multiplies the two and
  leaves out z_crop / 2 of the depth at the top and at the bottom.
- `refine` reads the mask from `rlnMaskName` and only draws subtomogram
  centres from it, at least cube_size / 2 from every face. The loss does not
  see the mask.
- `make_mask` writes its paths back into the STAR it read, so it is given a
  STAR of its own.

**What the pipeline does.**

- **The restored tomogram.** It has to be one the model restored from this
  very tomogram, `input_tomogram_id`, so it lies in the same frame. It is
  written as IsoNet2 is given the halves, reversed in z, so the mask lies in
  their frame.
- **Settings.** All four make_mask options are passed. The defaults are the
  paper's for EMPIAR-11830: density 50, std 50, z_crop 0.2, and IsoNet2's
  patch size 4. The paper's HIV run and IsoNet2's README take std 80
  (`--mask-std-percentage`).
- **What is kept.** The masks stay in `restoration_models/<name>/masks/`. The
  restored copies are removed once the masks are read. `training.json` and the
  model record each mask's source and the share of the volume it keeps. The
  restored tomograms are the model's parents.
- **What is refused.** A mask for some series and not others; a restored
  tomogram of another tomogram; a mask of another shape; and a mask with no
  voxel cube_size / 2 or more from the faces, where refine could draw nothing.

First run on real data: job 4261157, 2026-12-30 (below).

## Float16 training and the cube size

IsoNet2 trains in float16 by default (`--mixed_precision True`). In method
`isonet2` its refine applies the CTF filter (CTF_mode network or wiener) to
the network's float16 output before casting it to float32 (`models/train.py`,
2.0.0b and 2.1.0 alike). torch's cuFFT takes float16 only on edges that are
powers of two, so the default cube 96 crashed in the first epoch (max, job
4188267: "cuFFT only supports dimensions whose sizes are powers of two when
computing in half precision"). `isonet2-n2n` casts to float32 first and is not
affected. So refine is always given `--mixed_precision`, False only for method
`isonet2` with that CTF mode and a cube that is not a power of two, and the
model records the value. The float32 run's memory and time on an A40 have not
been measured; cube 64 or 128 keeps float16.

## The wedge readout and its control

`scripts/isonet2_wedge_fill.py` reads a restored tomogram against its input in
the (kz, kx) plane. It splits the plane by the tilt range and by its mirror
(regions `both`, `recorded`, `missing`, `neither`). For one restored tomogram it
gives:

- **data:** `recorded` minus `missing` before restoration. It is positive when
  the tomogram's data lie where the range says, in the volume as IsoNet2 is
  given it. It needs no IsoNet2 and could come out negative.
- **recorded** and **missing:** the change on each side region, with what
  IsoNet2 was told that side is.

Each reading is taken on 8 slabs along y and counts only beyond 3 standard
errors. The slabs share the specimen, so the error is if anything too small.
It also does not include how much two trainings differ.

One restored tomogram does not say which side IsoNet2 took for missing. The
control is a run given the mirrored range: `train-restoration --mirror-wedge`,
or `MIRROR_WEDGE=1` in the trial job. Prediction gives the network the mirror
too. Such a network is a control, not a restoration. The artifacts keep the
tomogram's own range and say `wedge_mirrored`.

`--against` compares two models slab by slab on the tomograms both restored. It
reads the size of the change on `recorded` in one minus that in the other:

- **true range against mirror:** in exactly one of the two runs, IsoNet2 took
  the side with the data for missing. A run that takes a side for recorded is
  trained to reproduce it, so the run that changed `recorded` more is that one.
  If it is the mirrored run, IsoNet2 reads the range as written.
- **two true-range runs:** what training alone changes, the yardstick for the
  first comparison.

The reading takes the size of the change, not its sign. A run that takes the
data side for missing replaces it with its own prediction, and that prediction
could have more power than the data as well as less.

**P6, 2026-12-28 (bin4, range −46..+35, 10 epochs, 300 subtomograms).** The
original trial (job 4217469), its mirror (4226452) and a repeat (4226453), as
log power before → after, relative to `both`:

| run | `recorded` (data side) | `missing` |
|---|---|---|
| true range | −0.16 → −0.18 | −3.22 → −3.18 |
| repeat | −0.16 → −0.17 | −3.22 → −3.17 |
| mirror | −0.16 → **−3.12** | −3.22 → −2.79 |

Told that the data side was missing, IsoNet2 overwrote it: 95% of its power
went. Given the true range, it kept that side within 0.02. The repeat differs
from the original by 0.01, about 300 times less than the mirror. So IsoNet2
reads the range as this pipeline writes it, and the orientation check passed.

The first version of the script read `missing` minus `recorded`, on the
assumption that IsoNet2 adds power on the side it takes for missing. The
mirror's large value then came from the power lost on `recorded`, not from
power gained on `missing`, and the script called the orientation wrong. Its
synthetic tests modelled the mirror on the same assumption, so they could not
catch it. They now model what the P6 controls showed: the side IsoNet2 is told
was recorded is kept, and the rest is replaced by its prediction.

The trial also shows how little 10 epochs fill: `missing` rose by 0.04 to 0.05,
about 5% of its power. `neither` rose by 0.35 in the true-range runs and by 0.01 in
the mirror. That difference is not explained.

## Comparing with the authors' tomograms

Before the n2n run, the six chlamy-mito bin4 tomograms looked flat in the
report (2026-12-28). `scripts/compare_tomograms.py` draws a pipeline tomogram
beside another reconstruction of the same series, one page per pair, so we can
judge by eye whether ours is worse before we tune alignment or CTF. The
authors deposited theirs as `data/ctf3d_bin4/<tomo_num>.rec` in EMPIAR-11830:
1024 × 1024 × 512 voxels, int16, 7.84 Å. Their numbers for our series are
P17 1660, P35 1680, P6 1694, P8 1696, and for the 2022 series P15 773 and
P17 775.

The script matches the other volume to ours and does not resample it. In
plane it tries the eight turns and mirrors and keeps the best whole-voxel
shift. In depth it keeps one offset for all slabs, the volume as it is or
turned over: the one at which the slabs agree best on average. The page
reports the transform it found and whether the two volumes have the same
hand. It says UNCERTAIN when the next best transform in plane, or the other
way up in depth, scores nearly as high, and then names no hand.

The first version matched each of three slabs on its own. On P8 and P6 the
slabs scored 0.05 to 0.12 and their offsets spread over 85 and 209 voxels,
so the authors' slabs were drawn at other depths than ours, and P8 was
called a mirror image. Both pipelines process every series the same way, so
the hand cannot differ between series.

Rerun with one offset (2026-12-28):

| series | offset (voxels) | mean slab correlation | turned the other way |
|---|---|---|---|
| P35 | −5 | 0.072 | 0.018 |
| P6 | −31 | 0.026 | 0.012 |
| P8 | uncertain | 0.017 | 0.013 |

P35 and P6 have the same hand as ours.

The slabs correlate in the order of the tilt-angle shift AreTomo2 found in
our alignment: +1° for P35, +8° for P6 and +10° for P8. P17 got +9°. Both
2022 series got +15°, the end of the search range. If the authors
reconstructed without such a shift, our volume is turned about the tilt axis
against theirs by that angle. Across the 0.8 µm field a slab then moves in
depth by about ±70 nm at 10°, but only ±7 nm at 1°. This is not measured:
three series could fall in that order by chance. Until it is measured, P35 is
the one fair pair among the six. On P35 the authors' tomogram has visibly
more contrast than ours.

The authors' MRC labels name steps this pipeline does differently. They
exposure-filtered the images ("Exposure filtered on images with 1.1552
e/(A^2)/s"); we do no dose filtering. They aligned frames with RELION's
MotionCorr2; we use MotionCor3. They phase-flipped with ctfPhaseFlip, then
reconstructed with TILT and ASSEMBLEVOL, and finally rotated with `clip rotx`.
Their tomograms are 512 voxels thick; ours are 500.

### Exposure filtering on P35

The CTF does not explain the contrast gap at bin4: P35's first zero lies at
17.2 Å, beyond bin4's 15.7 Å Nyquist. The exposure filter is the first
candidate. P35's last views were taken after about 50 e/Å², and the critical
exposure at 300 kV is about 27 e/Å² at 15.7 Å. So those views would keep 0.4
of their amplitude at Nyquist and 0.7 at 30 Å.

`scripts/dose_filter_check.py` tests this on one tomogram with one change. It
reconstructs the tomogram's own CTF-corrected stack twice with IMOD tilt,
using the geometry and radial filter the tomogram recorded. One run uses the
stack as it is (`<series>_control.mrc`); the other runs IMOD `mtffilter` on it
first (`<series>_dosefiltered.mrc`). mtffilter applies Grant and Grigorieff's
filter with IMOD's default constants, at every frequency. The dose of each
view comes from the mdoc: PriorRecordDose and ExposureDose, written in the
stack's order. The script refuses a view without either field, because a
dose-symmetric stack is not stored in the order it was taken. The control is
correlated with the registered tomogram, to show that the reconstruction was
rebuilt as the pipeline made it. `compare_tomograms.py` now also takes an MRC
on the left of a pair, so each volume can face the authors' 1680.

What the tests verified, with the local IMOD:

- mtffilter's weighting matched Grant and Grigorieff to within about 3%.
- On a dose-symmetric series stored in tilt-angle order, each view was
  weakened by its own prior dose.

Run on P35 on max (2026-12-29):

- The mdoc gave 30 views of 1.42 to 1.87 e/Å² each, taken after 0 to
  50.1 e/Å². PriorRecordDose agreed with the running sum of ExposureDose to
  within 0.01 e/Å².
- The control matched the registered tomogram at r = 0.996.
- The dose-filtered volume correlates with the control at r = 0.978, so at
  bin4 the filter changes little.
- Against the authors' 1680, the three slabs went from r 0.26, 0.24 and 0.14
  to 0.27, 0.25 and 0.14. The mean over the slabs went from 0.071 to 0.074.
- The two pages look the same by eye, and the authors' P35 still has more
  contrast.

Exposure filtering does not explain the gap, so the pipeline does not get it
as an option for now. Two things are still unchecked on the authors' side:
their radial filter (ours is 0.35, 0.05) and how they binned. P35 was taken
close to focus (about 1.5 µm), which lowers its contrast in both pipelines
alike.

## The first n2n run: six chlamy-mito series at bin4 (2026-12-29)

Job 4258653 (code d1ad5f6) ran on max025, on one A40, with name `n2n-mito-bin4`.
The settings were method `isonet2-n2n`, mw_weight 20, cube 96, 100
subtomograms per tomogram (as the paper's 1500 over 15 tomograms; 600 in
all), 50 epochs and a save interval of 10. IsoNet2 trained in float16,
since n2n casts to float32 before its CTF filter. An earlier attempt (job
4258612) had made the half tomograms of all six series, 40 to 77 s each, and
then died in refine on maxg21. There torch could not open the card that
`nvidia-smi` listed ("CUDA unknown error"). The trial job now stops on such a
node before doing anything.

- Training took 7092 s (1 h 58 min). The earlier estimate was 2.5 to 5 h.
- Restoring took 285 to 316 s per series, both halves predicted. Restoration
  QC passed on all six.
- The STAR gave IsoNet2 the following defocus values: P6 3.39 µm, P17 2.93,
  P8 2.45, P17/2022 1.99, P15/2022 1.64 and P35 1.53.

The wedge readout, as log power relative to 'both' in 0.05 to 0.2
cycles/voxel:

| series | recorded | missing | neither |
|---|---|---|---|
| P6 | −0.12 | +1.95 | +3.24 |
| P8 | −0.19 | +0.89 | +3.08 |
| P17 | −0.33 | +1.80 | +2.96 |
| P35 | too symmetric to tell the sides | | +2.91 |
| P15/2022 | −0.03 | +1.82 | +3.04 |
| P17/2022 | −0.28 | +1.44 | +3.16 |

The 10-epoch trial on P6 in method `isonet2` raised 'missing' by only 0.05.
Here it rose by 0.9 to 1.95. The readout cannot say how much of that rise is
wedge filling. Every power is relative to 'both', and n2n also takes the noise
out of 'both'. So a missing wedge left as empty as before would still rise
against it. 'recorded', which holds data and noise as 'both' does, moved
little.

`compare_tomograms.py` takes a registry id on either side of a pair. So a
restored tomogram can be drawn beside the tomogram it was made from
(`--ours-label` for the left side). The match is also a check:
restore-tomogram turns IsoNet2's input over in z and back, so it should find
the two volumes not turned, not shifted and not turned over.

### Before and after, by eye (2026-12-29)

`outputs/chlamy/reports/n2n-mito-bin4-before-after.pdf`, each series' fine
bin4 tomogram beside its n2n volume:

- **Frame.** All six were found not turned, at depth offset +0, with the
  same hand. The registration, on images reduced by 4, put P8, P15/2022 and
  P17/2022 4 voxels off in y, one reduced pixel.
- **Shift at full resolution.** Anna checked on max: projections of the
  middle half, correlated without reduction. Both volumes are 500 × 1024 ×
  1024. The shifts in (y, x) were P6 (−2, +1), P8 (−2, +1), P17 (0, 0),
  P35 (−1, +1), P15/2022 (−1, +1) and P17/2022 (−2, +1), at r 0.08 to 0.22.
  The 4 voxels were rounding. Whether a shift of 1 to 2 voxels (0.8 to 1.6 nm)
  is real is open. Five series point the same way, but P17, which matched
  best, shows none. It would matter only if particles found in one volume
  were cut from the other.
- **Noise.** n2n took most of it out. Membranes, cristae and ribosomes stand
  out where the tomogram before showed them faintly. Membranes are drawn as
  a dark line beside a light one; that is not explained.
- **Side views.** The elongation and the streaks along the highest tilts are
  now visible, not filled: X-shaped streaks in P17/2022, a long diagonal in
  P17, hatching in P6. This is the paper's first stage only (mw_weight 20).
  Its second stage, with a mask and mw_weight 200, is `--mask-from` (above).
- **The light grey look was the grey scale.** Four pages (P6, P8, P17, P35)
  drew the n2n volume in light grey. In the PDF's own pixels, the median grey
  was 179 to 206 of 255 against 125 to 135 before n2n, and the quartiles
  spanned 28 to 52 levels against 58 to 65. The scale was the 1-99
  percentiles of each volume. Denoising narrows the background, while dense
  objects keep their distance below it and take the 1st percentile. In P8
  and P35 the darkest 2.5% of the n2n slab lay mostly (76 to 94%) in the
  outer 8% of the picture. These are dark bands and corners that the
  tomogram before n2n shows as well, so they are not the network's own. In
  P6 and P17 ribosomes and membranes spread over the slab. The same panels
  stretched to the median ± 3 robust standard deviations look as a tomogram
  should. compare_tomograms.py now draws every volume at its median ± 2.33
  standard deviations, read from the quartiles. On noise this is the 1-99
  percentile scale. Rerun on max with it (835db46), the n2n panels had their
  median grey at 127 to 131 on all six series, as the panels before n2n do.
  5 to 8% of the 2023 series' n2n pixels are black: ribosomes and other
  dense objects, beyond the scale. The side views read as before: nothing
  filled, and in P17 straight diagonals cross the whole side view from the
  dense object at its top left. They are faint in the tomogram before n2n
  too, so n2n did not make them; it took away the noise that hid them.

## The second refine: masks, mw_weight 200, cube 128 (2026-12-30)

Job 4261157 (code 3c936db) ran on max020, on one A40, with name
`n2n-mito-bin4-masked`. It used the same six series and halves as the first
run. The settings were the paper's final refine: method `isonet2-n2n`,
mw_weight 200, cube 128, B-factor 0, 100 subtomograms per tomogram (600 in
all, where the paper has 1500 over 15 tomograms), 100 epochs, and masks from
what `n2n-mito-bin4` restored (`--mask-from`, density 50, std 50, z_crop
0.2). It trained anew, not from the first network.

- **The masks.** make_mask ran on all six, and every row of the STAR named
  its mask. They keep 27 to 34% of each volume: P35 26.9%, P15/2022 29.9%,
  P8 30.1%, P17/2022 30.1%, P17 30.2% and P6 33.5%.
- **What refine was told.** `--mw_weight 200 --cube_size 128 --CTF_mode
  network --isCTFflipped True --mixed_precision True`, as asked.
- **Time.** Training took 28694 s (7 h 58 min, 4.0 times the first run).
  Restoring took 288 to 306 s per series, and QC passed on all six.
- **The frame against the first run.** `compare_tomograms.py`
  (`outputs/chlamy/reports/n2n-mito-bin4-stage1-stage2.pdf`) found all six
  not turned, not shifted in plane and of the same hand. The depth offset was
  +1 voxel on P6, P8, P17 and P15/2022, 0 on P35, and −3 on P17/2022, the
  weakest pair (mean slab correlation 0.28). The slab correlation cannot tell
  a shift from a change in the objects' depth profile, which is what this
  refine is meant to change, so the offsets are not followed up. P6's
  in-plane match is marked uncertain by the 1.5 ratio rule (0.905 against
  0.649), though both volumes come from one input.

**By eye**, stage 1 against stage 2. Each volume has its own grey scale, so
"stands out" is relative to its own background.

- Membranes, cristae and ribosomes are sharper and darker.
- The broad light and dark patches of stage 1 are gone. Empty regions (the
  mitochondrial matrix, gaps in the cytoplasm, outside the lamella) are now a
  fine grain. The faint texture in stage 1's matrix is gone too; whether it
  was structure or noise is not known.
- In the side views, ribosomes and other dense objects are still drawn out
  along the (tilted) beam axis, as in stage 1. This shows best in P8 and
  P17/2022. Only the X-shaped tails around them are weaker.
- The streaks along the highest tilts remain. In P6 they stand out more than
  in stage 1 and run to the top and bottom of the volume, beyond the
  lamella, so they are not material.

**The wedge readout.** It is the same readout as for the first run, against
the same tomograms: log power relative to 'both' in 0.05 to 0.2
cycles/voxel. Since the 'before' column is the same for both runs, the
difference of the changes is the difference between the two restored
volumes.

| series | recorded, 1 → 2 | missing, 1 → 2 | neither, 1 → 2 |
|---|---|---|---|
| P6 | −0.12 → +0.09 | +1.95 → +1.09 | +3.24 → +2.10 |
| P8 | −0.19 → −0.06 | +0.89 → +0.25 | +3.08 → +1.77 |
| P17 | −0.33 → −0.15 | +1.80 → +0.87 | +2.96 → +1.67 |
| P35 | too symmetric to tell the sides | | +2.91 → +1.60 |
| P15/2022 | −0.03 → +0.34 | +1.82 → +0.93 | +3.04 → +1.84 |
| P17/2022 | −0.28 → +0.04 | +1.44 → +0.66 | +3.16 → +1.88 |

Relative to 'both', stage 2 left 'neither' 1.1 to 1.3 log units lower than
stage 1, on all six. That is about 4 to 6% of the power of 'both', against 13
to 19% after stage 1 and 0.5 to 0.9% before. 'missing' is 0.6 to 0.9 lower.
This is the opposite of what a weight of 200 on the wedge loss is meant to
do. The readout cannot tell whether stage 2 filled less, or kept more power
in 'both'. In a back-projection, noise lies only where views were recorded,
so noise left in raises 'both' and not 'neither'. The fine grain in the empty
regions fits the second reading. Either way, neither the readout nor the
pages show stage 2 filling the wedge more than stage 1.

`isonet2_wedge_fill.py --against` (run 2026-12-30) does not answer this. It
compares the size of the change on 'recorded', which between two true-range
runs is what training alone changes. Stage 1 minus stage 2 was +0.035 on P6,
+0.13 on P8, +0.18 on P17, +0.21 on P17/2022 and −0.32 on P15/2022, each
beyond its noise. The P6 mirror changed 'recorded' by 2.96 (above), though
in method `isonet2`, not `isonet2-n2n`.

### Against the paper's figure (2026-12-30)

The paper shows 11830 in slices in one place only: Extended Data Fig. 6a,
orthogonal XY, XZ and YZ slices of one of its 15 tomograms, without saying
which. It is not obviously one of our six. Its XY slice, scaled to our pages,
correlates with our 18 stage-1 slabs at best 0.08 (median 0.05 over all slabs,
orientations and four scales), and the layouts do not match by eye. The test
is weak: our pages' slabs are at other depths.

In its side views ribosomes are compact dots, membranes run in many
directions, among them a nearly flat one along the lamella in YZ, and no
streaks show. The dark blobs were measured the same way on its side views and
on our stage 1 and stage 2 XZ panels, at our pages' 3 nm per pixel (its scale
bar gives 1 nm per pixel). A blob is a group of 3 to 45 connected pixels below
the 3rd percentile of the image, with slow gradients removed. Each blob gives
the ratio of its principal axes and the direction of its long axis.

| side view | blobs | axis ratio, median | long axis within 30° of z |
|---|---|---|---|
| paper XZ | 28 | 1.73 | 50% |
| paper YZ | 26 | 2.05 | 46% |
| ours, stage 1, six series | 274 | 2.62 | 82% |
| ours, stage 2, six series | 240 | 2.62 | 83% |

Random directions would put 33% within 30° of z. These numbers are rough:
one tomogram chosen for display against six, and a JPEG against our PDF
panels. But by eye and by them, our side views are clearly more drawn out
along z. That meets Anna's condition for comparing with the authors' route
(unflipped tomograms, `isCTFflipped False`).

The paper's ResMap (Extended Data Fig. 8) ran on a 128-pixel crop around ATP
synthase on a crista, with the contrast inverted. Most of its voxels lie at
29 to 41 Å, and the most common value is 32 Å.

Still different from the paper: 6 tomograms and 600 subtomograms against 15
and 1500, our CTF-corrected tomograms with `--isCTFflipped True` (Anna's
default), masks from the first run's restored volumes, and a second refine
trained anew. The paper states neither of the last two.

## Segmenting a restored tomogram (2026-12-30)

Picking and averaging do not need the wedge filled. pytom's search and the
averages both take the wedge into account, and they run on the tomogram, not
on a restored volume. The restored tomograms are for looking at and for
segmentation (the plan of 2026-12-09). Segmentation is where the wedge could
matter. A membrane that lies nearly flat in the lamella has most of its
signal inside the wedge, so MemBrain-seg may miss it in the tomogram. The
question is whether MemBrain-seg finds more real membrane in a restored
tomogram, or also takes streaks and noise for membrane.

`segment-tomogram --tomogram-id` segments any registered volume of the series:
the tomogram, or a restored tomogram. A restored tomogram lies in its
tomogram's frame, so its segmentation lies over the tomogram as well. Its
segmentation needs a `--variant` of its own, so that it does not take the
place of the series' own segmentation; the command refuses one without it.

```bash
tomobear segment-tomogram --manifest outputs/chlamy/manifests/A.json \
  --registry outputs/chlamy/artifacts.json --out outputs/chlamy \
  --tomogram-id 'A:tomogram:full:isonet2:n2n-mito-bin4:bin4' --variant bin4-n2n-mito-bin4 \
  --membrain-executable "$MEMBRAIN_EXE" --membrain-model "$MEMBRAIN_CKPT"
```

`scripts/compare_segmentations.py` draws two segmentations of one tomogram,
one page per series. It refuses two segmentations of different tomograms or
of different shapes. Each page has four rows: three depths through the
lamella and one XZ side view, each a 10 nm slab. The columns are:

- the left volume with its segmentation;
- the right volume with its segmentation;
- the right volume with both: yellow where both segment, magenta where only
  the left does, cyan where only the right does;
- the share of each depth that each segments.

The printout gives, per series, the share of the volume each segments, and
how much of each the other finds within 2 voxels on every axis. Without
ground truth these numbers say how much the two differ and where, not which
is right. Which voxels are membrane has to be judged by eye on the pages,
the side view first, since flat membranes show there.

`scripts/segment_restored.sbatch` does it all for the six chlamy-mito series.
For each series, it segments the tomogram and the tomogram each model in
MODELS restored. It then writes one PDF per model,
`<project>/reports/segmentation-<variant>-vs-<model>.pdf`. Every segmentation
uses the same checkpoint and `segment-tomogram`'s defaults, which are also the
lanes' settings: patches rescaled to 10 Å, sliding window 160, test-time
augmentation.

Not run on real data yet.

## Not done

- Extraction and averaging should refuse a `denoised_tomogram`, since a
  wedge-filled volume must not be wedge-compensated. They do not refuse it yet;
  today they take a denoised volume only when it is passed explicitly.
