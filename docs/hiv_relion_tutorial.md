# HIV-1 CA: the RELION 5 tutorial project as the reference chain

The RELION 5 subtomogram-averaging tutorial on five series of EMPIAR-10164
(TS_01 TS_03 TS_43 TS_45 TS_54) was deposited whole on Zenodo (record
11068319, `relion-5-sta-results.tar.gz`, 29,534,205,696 bytes, md5
`da6ec13c645d05754308e7ab923b5a74`). Its final map is the 3.32 Å that
Celeris and others quote as "the RELION reference". This page records what
that project did, read from its own files, so that our run from frames can be
compared with it step by step and its RELION part can be run by hand with the
same commands.

Everything below was read on 2026-12-21 from the extracted project in Munich:
`/ictstr01/groups/aih/anna.berdichevskaia/cryoet-runs/relion-tutorial/Relion-5.0`
(md5 checked, extracted by job 45274064 in 7 min 50 s, 36 GB). Commands are
quoted from each job's `note.txt` without `--pipeline_control`.

## What the 3.32 Å is

`PostProcess/job079` (aliased `PostProcess/final`):

```
relion_postprocess --mask mask_fsc.mrc --i Reconstruct/job078/half1.mrc \
  --o PostProcess/job079/postprocess --angpix -1 --auto_bfac --autob_lowres 10
```

FINAL RESOLUTION 3.32308 Å, B-factor -82.7, phases randomised beyond 7.005 Å,
solvent fraction 10.68. `Reconstruct/job078` rebuilds the 9,038 particles of
`Select/job077` with `Polish/job070`'s tomograms and motion, box 512 cropped to
192 at 1.35 Å, C6.

The tutorial's web pages stop after one CtfRefine and one Polish (4.0 → 3.87 →
3.65 Å). The deposited project went on: a scheme,
`Schemes/tutorial_tomo_refine_cycles`, ran five cycles of CtfRefine → Polish →
Extract → Refine3D, and the 3.32 Å is the map after the fifth. A run that
stops after one cycle is to be compared with 3.65 Å, not with 3.32 Å.

At box 192 and 1.35 Å, shell n is at 259.2/n Å, so every number in this
project is a whole shell: 3.65 = shell 71, 3.41 = 76, 3.32 = 78, 3.28 = 79.
One shell is 0.04–0.05 Å here; two maps a shell apart are not told apart by the
shell rule, so report the interpolated crossing and the curve as well.

## Resolution after each step

Every step is followed by a Reconstruct and a PostProcess in `mask_fsc.mrc`
(no B-factor except job079). Shell rule, 0.143.

| Step | Job | PostProcess | Å |
|---|---|---|---|
| Class3D's particles, bin1, before refinement | Reconstruct/job021 | job022 | 5.08 |
| Refine3D bin1 + duplicates removed at 50 Å | Refine3D/job023 → Select/job024 | job026 | 3.99 |
| cycle 0 CtfRefine | CtfRefine/job027 | job029 | 3.87 |
| cycle 0 Polish | Polish/job030 | job033 | 3.65 |
| cycle 0 Refine3D | Refine3D/job034 | job036 | 3.60 |
| cycle 1 CtfRefine | CtfRefine/job037 | job039 | 3.55 |
| cycle 1 Polish | Polish/job040 | job043 | 3.50 |
| cycle 1 Refine3D | Refine3D/job044 | job046 | 3.46 |
| cycle 2 CtfRefine | CtfRefine/job047 | job049 | 3.41 |
| cycle 2 Polish | Polish/job050 | job053 | 3.41 |
| cycle 2 Refine3D | Refine3D/job054 | job056 | 3.41 |
| cycle 3 CtfRefine | CtfRefine/job057 | job059 | 3.41 |
| cycle 3 Polish | Polish/job060 | job063 | 3.32 |
| cycle 3 Refine3D | Refine3D/job064 | job066 | 3.41 |
| cycle 4 CtfRefine | CtfRefine/job067 | job069 | 3.32 |
| cycle 4 Polish | Polish/job070 | job073 | 3.28 |
| cycle 4 Refine3D | Refine3D/job074 | job076 | 3.32 |
| duplicates removed at 50 Å, rebuilt with job070's motion | Select/job077 → Reconstruct/job078 | job079 | 3.32 |

From cycle 2 on the number moves between shells 76 and 79 and does not go on
falling: cycles 0–1 bring 3.99 → 3.46 Å, cycles 2–4 a plateau.

Refine3D's own masked resolutions: bin6 job012 16.5 Å (unmasked), bin2
job015 5.49 Å (unmasked), bin1 job023 4.32 Å, then 3.87, 3.70, 3.65, 3.60,
3.55 Å after each cycle.

## Particles at each stage

| Stage | File | Particles |
|---|---|---|
| sphere picks, spacing 60 Å | Extract/job010/particles.star | 30,596 |
| Refine3D bin2, duplicates removed at 30 Å | Select/job016 | 21,659 |
| Class3D, classes 1 and 5 kept by hand | Select/job018 | 9,442 (3,754 + 5,688) |
| Refine3D bin1, duplicates removed at 50 Å | Select/job024 | 9,053 |
| after cycle 4, duplicates removed at 50 Å | Select/job077 | 9,038 |

Per series, picks → final: TS_01 6,623 → 1,829; TS_03 4,661 → 1,820; TS_43
6,811 → 2,428; TS_45 6,710 → 1,604; TS_54 5,791 → 1,357.

`Picks/job009/particles.star` now holds 36,088 rows: the pick job was run
again on 2024-03-25, after the processing, so the counts above are taken from
Extract/job010, which used the earlier picks. These counts confirm the RELION
5 paper's 30,597 and 9,053 (FEBS Open Bio, doi 10.1002/2211-5463.13873) to
one particle; its 9,053 "after Class3D" is after the bin1 refinement and its
duplicate removal, Class3D itself kept 9,442.

Class3D's nine classes at iteration 25 (fraction of particles): 0.173, 0.061,
0.153, 0.250, 0.263, 0.006, 0.005, 0.050, 0.039. Classes 1 and 5, kept, had the
best rotational accuracy (0.563° and 0.709°); class 4, a quarter of the
particles, was dropped (1.25°).

## The chain, with the commands

Before particles (RELION's own programs; IMOD for alignment):

- Import: SerialEM mdoc, pixel 0.675 Å, 300 kV, Cs 2.7, Q0 0.1, 3 e/Å² per
  tilt, tilt axis 85°, `--invert-defocus-handedness`.
- MotionCorr: RELION's own, `--bin_factor 2 --bfactor 150 --patch_x 1
  --patch_y 1 --even_odd_split --float16` (global motion only, 1.35 Å).
- CtfFind: CTFFIND4, box 512, 50–5 Å, defocus 0.5–5 µm, step 500,
  `--use_given_ps`.
- ExcludeTiltImages by hand; AlignTiltSeries with IMOD fiducials, 10 nm beads.
- Tomograms with `--w 4000 --h 4000 --d 2000 --binned_angpix 10
  --generate_split_tomograms`; cryoCARE trained on all five (1200 subvolumes
  of 72) and applied.
- Picks: spheres drawn by hand on the denoised tomograms, particles placed on
  them every 60 Å (`relion_python_tomo_get_particle_poses spheres
  --spacing-angstroms 60`); the initial orientation is the sphere's normal.

Particles, up to Class3D:

```
relion_tomo_subtomo_mpi --i Picks/job009/optimisation_set.star --o Extract/job010/ \
  --b 192 --crop 96 --bin 6 --max_dose 50 --min_frames 1 --float16 --stack2d --j 12
relion_tomo_reconstruct_particle_mpi --i Extract/job010/optimisation_set.star \
  --o Reconstruct/job011/ --b 192 --crop 96 --bin 6 --sym C6
relion_refine_mpi --o Refine3D/job012/run --auto_refine --split_random_halves \
  --ios Extract/job010/optimisation_set.star --sigma_tilt 10 \
  --ref Reconstruct/job011/merged.mrc --trust_ref_size --ini_high 60 \
  --pad 2 --ctf --particle_diameter 500 --flatten_solvent --zero_mask \
  --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 \
  --offset_range 5 --offset_step 2 --sym C6 --low_resol_join_halves 40 \
  --norm --scale --gpu ""
relion_tomo_subtomo_mpi --i Refine3D/job012/run_optimisation_set.star \
  --o Extract/job013/ --b 256 --crop 128 --bin 2 --max_dose 50 --min_frames 1 \
  --float16 --stack2d
relion_tomo_reconstruct_particle_mpi --i Extract/job013/optimisation_set.star \
  --o Reconstruct/job014/ --b 256 --crop 128 --bin 2 --sym C6
relion_refine_mpi --o Refine3D/job015/run --auto_refine --split_random_halves \
  --ios Extract/job013/optimisation_set.star --sigma_tilt 10 \
  --ref Reconstruct/job014/half1.mrc --trust_ref_size --ini_high 20 \
  --pad 2 --ctf --particle_diameter 230 --flatten_solvent --zero_mask \
  --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 \
  --offset_range 5 --offset_step 2 --sym C6 --low_resol_join_halves 40 \
  --norm --scale --gpu ""
relion_star_handler --i Refine3D/job015/run_data.star \
  --o Select/job016/particles.star --remove_duplicates 30
relion_refine_mpi --o Class3D/job017/run --i Select/job016/particles.star \
  --tomograms Denoise/job008/tomograms.star --sigma_tilt 10 \
  --ref Refine3D/job015/run_class001.mrc --trust_ref_size --ini_high 60 \
  --pad 2 --ctf --iter 25 --tau2_fudge 1 --particle_diameter 230 --K 9 \
  --flatten_solvent --zero_mask --oversampling 1 --healpix_order 4 \
  --sigma_ang 1.66667 --offset_range 5 --offset_step 2 --sym C1 \
  --norm --scale --gpu ""
```

Class3D runs in C1 at bin2 with local searches (sigma 1.67°) from the bin2
consensus. Classes were then chosen by hand in `relion_display` (Select/job018).

Bin1 (box 512 cropped to 192, 1.35 Å):

```
relion_tomo_subtomo_mpi --p Select/job018/particles.star \
  --t Denoise/job008/tomograms.star --o Extract/job020/ --b 512 --crop 192 \
  --bin 1 --max_dose 50 --min_frames 1 --float16 --stack2d
relion_tomo_reconstruct_particle_mpi --i Extract/job020/optimisation_set.star \
  --o Reconstruct/job021/ --b 512 --crop 192 --bin 1 --sym C6
relion_refine_mpi --o Refine3D/job023/run --auto_refine --split_random_halves \
  --ios Extract/job020/optimisation_set.star --sigma_tilt 10 \
  --ref Reconstruct/job021/half1.mrc --trust_ref_size --ini_high 5.5 \
  --pad 2 --ctf --particle_diameter 230 --flatten_solvent --zero_mask \
  --solvent_mask mask_align.mrc --solvent_correct_fsc --oversampling 1 \
  --healpix_order 4 --auto_local_healpix_order 4 --offset_range 5 \
  --offset_step 2 --sym C6 --low_resol_join_halves 40 --norm --scale --gpu ""
relion_star_handler --i Refine3D/job023/run_data.star \
  --o Select/job024/particles.star --remove_duplicates 50
relion_tomo_reconstruct_particle_mpi --p Select/job024/particles.star \
  --t Denoise/job008/tomograms.star --o Reconstruct/job025/ --b 512 --crop 192 \
  --bin 1 --sym C6
relion_postprocess --mask mask_fsc.mrc --i Reconstruct/job025/half1.mrc \
  --o PostProcess/job026/postprocess --angpix -1
```

One cycle (cycle 0 shown; the input of cycle k+1 is cycle k's Refine3D
`run_optimisation_set.star`, and its references are the Reconstruct of that
refinement). Every Reconstruct is `--b 512 --crop 192 --bin 1 --sym C6`, every
PostProcess `--mask mask_fsc.mrc --angpix -1`:

```
relion_tomo_refine_ctf_mpi --p Select/job024/particles.star \
  --t Denoise/job008/tomograms.star \
  --ref1 Reconstruct/job025/half1.mrc --ref2 Reconstruct/job025/half2.mrc \
  --mask mask_align.mrc --fsc PostProcess/job026/postprocess.star \
  --o CtfRefine/job027/ --b 512 --do_defocus --d0 -3000 --d1 3000 \
  --do_reg_defocus --lambda 0.1 --do_scale --per_frame_scale --j 12
#   Reconstruct/job028 + PostProcess/job029 from CtfRefine/job027/optimisation_set.star
relion_tomo_align_mpi --i CtfRefine/job027/optimisation_set.star \
  --ref1 Reconstruct/job028/half1.mrc --ref2 Reconstruct/job028/half2.mrc \
  --mask mask_align.mrc --fsc PostProcess/job029/postprocess.star \
  --o Polish/job030/ --b 512 --r 5 --motion --s_vel 0.2 --s_div 5000 --j 12
relion_tomo_subtomo_mpi --i Polish/job030/optimisation_set.star \
  --o Extract/job031/ --b 512 --crop 192 --bin 1 --max_dose 50 --min_frames 1 \
  --float16 --stack2d
#   Reconstruct/job032 + PostProcess/job033
relion_refine_mpi --o Refine3D/job034/run --auto_refine --split_random_halves \
  --ios Extract/job031/optimisation_set.star --sigma_tilt 10 \
  --ref Reconstruct/job032/half1.mrc --trust_ref_size --ini_high 4 \
  --pad 2 --ctf --particle_diameter 230 --flatten_solvent --zero_mask \
  --solvent_mask mask_align.mrc --solvent_correct_fsc --oversampling 1 \
  --healpix_order 5 --auto_local_healpix_order 4 --offset_range 5 \
  --offset_step 2 --sym C6 --low_resol_join_halves 40 --norm --scale --gpu ""
#   Reconstruct/job035 + PostProcess/job036
```

The cycle refinements start at healpix order 5 (1.8°) with `--ini_high 4`;
the bin1 refinement before them at order 4 with `--ini_high 5.5`. After cycle
4: `relion_star_handler --remove_duplicates 50` on Refine3D/job074, then
Reconstruct/job078 with `--p Select/job077/particles.star --t
Polish/job070/tomograms.star --mot Polish/job070/motion.star`, then job079.

All refinements also carried `--dont_combine_weights_via_disc --scratch_dir
$RELION_SCRATCH_DIR --pool 30 --j 6`, left out above.

## How long it took

From the start times in the notes, on hardware the project does not name:
Refine3D bin6 3 h 31 min, bin2 7 h 35 min, Class3D and the choice of classes
under 4 h 48 min, Refine3D bin1 1 h 26 min. One cycle about 4 h: CtfRefine
6 min, Polish 1 h 30 min, Refine3D 1 h 42 min – 2 h 20 min, each Reconstruct
about 5 min. From extraction of the picks to job077: 43 h of wall time.

## What the archive does not hold

- The raw frames and mdocs: `frames` and `mdoc` are links to `../0first/`,
  which is not in the archive, so Import and MotionCorr cannot run again here.
  MotionCorr's output (17 GB, with even and odd halves), the aligned tilt
  series, the tomograms and the denoised tomograms are all there.
- How the masks were made: `mask_align.mrc` and `mask_fsc.mrc` lie at the
  project root (192³ at 1.35 Å), and no job in the pipeline wrote them. To
  score another map with them, use the files.

## Checking the meter

`relion_postprocess` seeds its phase randomisation with 0 unless told
otherwise (`--random_seed`, src/postprocessing.cpp in 5.0.1), so the same
command on the same half maps must give the same numbers. Run job079's
command again with our RELION build, writing outside the project:

```
cd /ictstr01/groups/aih/anna.berdichevskaia/cryoet-runs/relion-tutorial/Relion-5.0
mkdir -p ../meter
relion_postprocess --mask mask_fsc.mrc --i Reconstruct/job078/half1.mrc \
  --o ../meter/postprocess --angpix -1 --auto_bfac --autob_lowres 10
```

Pass: FINAL RESOLUTION 3.32308, B-factor -82.70, and the FSC table of
`../meter/postprocess.star` equal to `PostProcess/job079/postprocess.star`
column by column. This checks both the build and our reading of how the
number was made; it is independent of anything we computed.

**Passed on 2026-12-21** (job 45276412, gpusrv47, 4 s, with the RELION 5.0.1
built by scripts/build_relion.sh; job079 was made by 5.0-beta-2): FINAL
RESOLUTION 3.32308, B-factor -82.702, Guinier slope, intercept and correlation
the same. `postprocess.star` differs from job079's only in its version line,
its command line and the two output paths; every row of the FSC and Guinier
tables is the same, and `postprocess_fsc.dat` and `postprocess_fsc.xml` are the
same files byte for byte. In the maps, `postprocess_masked.mrc` differs only in
header label bytes; `postprocess.mrc` in those, in the header's mean (-2.8058e-12
against -2.80582e-12) and in one byte of the 28 MB of data, not looked into
further. The meter reads as the tutorial's own, so a map of ours scored this way
is scored as job078 was.

## What our run is compared with

Our run starts from the frames with our own picks (decided 2026-12-21). The
numbers it is set against, by the point it has reached:

- after Class3D and a bin1 refinement with duplicates removed: 3.99 Å from
  9,053 particles;
- after one CtfRefine and one Polish: 3.65 Å;
- after five cycles: 3.32 Å (3.28–3.41 Å over the last three cycles).

Celeris's run from movies (3.64 and 5.6 Å on two seeds) is a separate row;
how many cycles it ran is in its own records, not here.

Pixel sizes, in export_relion.py's `--binning` (counted on raw 0.675 Å
pixels): the tutorial's bin6 (8.1 Å) is our `--binning 12`, bin2 (2.7 Å) is
`--binning 4`, bin1 (1.35 Å) is `--binning 2`.
