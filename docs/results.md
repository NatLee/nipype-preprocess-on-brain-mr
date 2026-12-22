[Back to the README](../README.md)

# Results and methods

## The report

Every scan gets a page with each step side by side, the AC-PC landmarks acpcdetect found, what N4
changed, the three segmentations with their volumes and agreement, the 3D brain and the original
probability maps.

<p align="center"><img src="images/pipeline.png" alt="The scan after each step: original, AC-PC, registered, skull stripped, N4 corrected, and the equalised view" width="100%"></p>

**Bias correction, measured.** The scanner makes some parts of the head brighter than others. N4
estimates that smooth drift (left) and divides it out; afterwards the grey- and white-matter peaks are
narrower and further apart (right). The report puts numbers on it: the coefficient of joint variation
(CJV, lower is better) and the grey/white contrast-to-noise ratio (CNR, higher is better).

<p align="center"><img src="images/bias_correction.png" alt="Bias field maps and tissue histograms before and after N4" width="100%"></p>

**Volumes and agreement.** Volumes are counted in template space and divided by the volume scale of
the affine registration (the determinant of FLIRT's matrix), which gives an estimate at the scan's own
size. Agreement between methods is the Dice overlap per tissue (1 = the same voxels).

<p align="center">
  <img src="images/volumes.png" alt="Tissue volumes of the three demo scans" width="49%">
  <img src="images/agreement.png" alt="Dice overlap between K-means, FAST and Atropos per tissue" width="49%">
</p>

Results for the three demo scans (1 mm template, FSL FAST volumes at each scan's own size):

| Scan | TIV (mL) | Grey matter | White matter | CSF | CJV before → after N4 | Grey-matter Dice, FAST vs Atropos |
|---|---:|---:|---:|---:|---:|---:|
| sub-01 | 1,324 | 45.1% | 33.6% | 21.3% | 0.64 → 0.56 | 0.89 |
| sub-02 | 1,481 | 44.4% | 34.1% | 21.4% | 0.63 → 0.54 | 0.92 |
| sub-03 | 1,228 | 45.7% | 33.8% | 20.6% | 0.64 → 0.56 | 0.87 |

These are three healthy adults aged 24 to 27, and FAST puts grey matter at about 45% of the
intracranial volume and white matter at about a third. N4 lowered the grey/white CJV on every scan.

## Why FSL FAST is the default

The tissue maps (`GM@map.png` and friends, `final_output/`), the QC numbers, the 3D brain and the
summary page all come from one primary segmentation. It used to be K-means; since November 2026 it
is FSL FAST (`--segmentation kmeans` brings the old choice back, and all three methods still run for
the comparison). K-means has no spatial model and no intensity model: it
sorts every voxel by brightness alone, so the in-between voxels on the border of grey and white matter
are cut by a hard threshold. FAST models partial-volume voxels at tissue borders, neighbourhood
smoothness and the remaining bias, and it is the most widely used and validated of the three (it is the
FSL standard behind SIENAX, FSL-VBM and `fsl_anat`). Even on the corrected intensities, K-means gives
about 5 to 7 points less grey matter and 2 to 4 points more white matter than FAST on the demo scans:

| Scan | K-means CSF / GM / WM | FAST CSF / GM / WM | Atropos CSF / GM / WM |
|---|---:|---:|---:|
| sub-01 | 24.4 / 39.7 / 35.9% | 21.3 / 45.1 / 33.6% | 25.2 / 38.4 / 36.4% |
| sub-02 | 22.1 / 39.7 / 38.2% | 21.4 / 44.4 / 34.1% | 22.4 / 39.2 / 38.4% |
| sub-03 | 24.2 / 39.0 / 36.7% | 20.6 / 45.7 / 33.8% | 26.8 / 37.3 / 35.9% |

Atropos, which has a spatial model but no partial-volume model, lands close to K-means here. The
volumes CSV and every report keep all three, so you can see the spread for your own scans.

## Why K-means no longer reads the equalised image

The first version of this comparison showed K-means cutting every brain into almost exactly equal
thirds. That came from the pipeline, not from the brains: K-means clustered the histogram-equalised
image, equalisation flattens the histogram, and three clusters on a flat histogram end up the same
size. K-means now clusters the bias-corrected brain, the same image FAST and Atropos get, after the
same percentile clipping as before but without the equalisation. The equalised image is still made
and shown in the report. This changes the K-means output on purpose:

| Scan | K-means CSF / GM / WM, equalised (old) | K-means CSF / GM / WM, now | GM Dice vs FAST, old → now | GM Dice vs Atropos, old → now |
|---|---:|---:|---:|---:|
| sub-01 | 32.8 / 34.3 / 33.0% | 24.4 / 39.7 / 35.9% | 0.82 → 0.91 | 0.85 → 0.95 |
| sub-02 | 33.0 / 34.0 / 33.0% | 22.1 / 39.7 / 38.2% | 0.82 → 0.93 | 0.78 → 0.96 |
| sub-03 | 32.6 / 33.9 / 33.5% | 24.2 / 39.0 / 36.7% | 0.80 → 0.89 | 0.88 → 0.94 |

All three methods now agree closely on white matter (Dice 0.93 to 0.99 for every pair). The
remaining differences sit on the border between grey matter and CSF, where FAST calls a few more
voxels grey matter than K-means and Atropos do (Dice 0.85 to 0.96).
