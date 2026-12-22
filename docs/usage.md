[Back to the README](../README.md)

# Usage

## Quick start

You need Docker (8 GB of memory for the container) and about 2 GB of disk for the image.

```bash
git clone https://github.com/NatLee/nipype-preprocess-on-brain-mr.git
cd nipype-preprocess-on-brain-mr

# 1. Build the image (FSL, ANTs, acpcdetect and Python 3.14; about 2 GB)
docker build -t nipype-preprocess-on-brain-mr .

# 2. Download three demo scans (OpenNeuro ds000001, CC0) into ./data
docker run --rm -v "$PWD/data:/data" nipype-preprocess-on-brain-mr python fetch_demo_data.py

# 3. Run the pipeline on everything in ./data, results in ./output
docker run --rm --memory 8g --user "$(id -u):$(id -g)" \
    -v "$PWD/data:/data:ro" -v "$PWD/output:/output" \
    nipype-preprocess-on-brain-mr
```

Then open `output/index.html`. One scan at a time, each takes roughly 5 to 7 minutes on the 1 mm
template; with `--n-procs 3` and 8 CPU cores the three demo scans took about 7 minutes in total and
peaked at 2.5 GB of memory. For a quick look, add
`--reference /opt/fsl/data/standard/MNI152_T1_2mm.nii.gz` (about two minutes per scan).

`--user` makes the result files yours instead of root's (leave it out on Windows and macOS).

### Use your own scans

Put `.nii` or `.nii.gz` T1-weighted scans in `./data` (DICOM? convert them first with
[dcm2niix](https://github.com/rordenlab/dcm2niix)). Each scan gets a folder in `./output` named after
the file. Scans that look nothing like an adult T1-weighted head (other contrasts, babies, heavy
artefacts) may fail at the AC-PC or registration step; the report shows the detected landmarks so you
can check.

## Examples

```bash
# Everything, one scan at a time (the defaults: /data -> /output)
docker run --rm --memory 8g -v "$PWD/data:/data:ro" -v "$PWD/output:/output" nipype-preprocess-on-brain-mr

# Three scans in parallel
docker run ... nipype-preprocess-on-brain-mr python workflow.py --n-procs 3

# Use ANTs Atropos for the tissue maps, the 3D brain and the summary (FAST is the default)
docker run ... nipype-preprocess-on-brain-mr python workflow.py --segmentation atropos

# Like the original pipeline: K-means only, no comparison, no 3D render
docker run ... nipype-preprocess-on-brain-mr python workflow.py --segmentation kmeans --methods --no-3d

# FAST compared with K-means only, on the 2 mm template (8 times fewer voxels, a few minutes per scan)
docker run ... nipype-preprocess-on-brain-mr python workflow.py --methods kmeans \
    --reference /opt/fsl/data/standard/MNI152_T1_2mm.nii.gz

# All options
docker run --rm nipype-preprocess-on-brain-mr python workflow.py --help

# A shell inside the image with ./data and ./output mounted
./dev-bash.sh
```

## What you get

```
output/
├── index.html                  all scans: volumes table, chart, 3D brains, links to the reports
├── cohort/volumetrics.csv      every scan x every method in one table
├── graph.png, graph_detailed.png   the nipype workflow graph
└── sub-01_T1w/
    ├── acpc/                   AC-PC oriented scan, landmark previews, transform matrices
    ├── zip/  orient2std/  registration/  skull_stripping/  bias_correction/  enhancement/
    ├── segmentation/           K-means labels and weighted images (the original output)
    ├── segmentation_fast/  segmentation_atropos/   the other two methods
    ├── draw_segmentation/      GM@map.png, WM@map.png, CSF@map.png (nilearn, primary method)
    ├── analysis/               volumetrics.csv, agreement.csv, quality.json
    ├── render3d/               brain_3d.gif, brain_3d.html (interactive)
    ├── report/index.html       the QC report for this scan
    └── final_output/           the files most people want, in one place
```
