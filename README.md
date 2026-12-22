<p align="center">
  <img src="docs/images/cover.png" alt="nipype-preprocess-on-brain-mr: a T1-weighted brain MRI goes through AC-PC alignment, MNI152 registration, skull stripping, N4 and tissue segmentation, and comes out as tissue maps, volumes and a 3D brain" width="100%">
</p>

[![CI](https://github.com/NatLee/nipype-preprocess-on-brain-mr/actions/workflows/ci.yml/badge.svg)](https://github.com/NatLee/nipype-preprocess-on-brain-mr/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)
![nipype](https://img.shields.io/badge/nipype-1.12-orange)
[![License: MIT](https://img.shields.io/github/license/NatLee/nipype-preprocess-on-brain-mr)](LICENSE)

A brain MRI preprocessing pipeline that is small enough to read in an afternoon and complete enough to learn from. Point it at T1-weighted scans and it aligns them, registers them to a standard template, strips the skull, corrects the brightness and splits the brain into grey matter, white matter and CSF.

It is built from [nipype](https://nipype.readthedocs.io/) nodes and made for students and researchers. Everything runs in one Docker image, on CPU, with openly licensed demo scans.

## Results

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/brain_3d.gif" alt="A brain surface rotating, coloured by grey-matter depth" width="100%">
      <br><b>The brain in 3D</b><br>Coloured by how deep the grey matter is under each point
    </td>
    <td width="50%" valign="top">
      <a href="docs/images/segmentation.png"><img src="docs/images/gallery/segmentation.webp" alt="Axial slices with CSF, grey matter and white matter painted by K-means, FSL FAST and ANTs Atropos" width="100%"></a>
      <br><b>Three segmentations side by side</b><br>K-means (the original method), FSL FAST and ANTs Atropos
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="docs/images/volumes.png"><img src="docs/images/gallery/volumes.webp" alt="Tissue volumes of the three demo scans" width="100%"></a>
      <br><b>Tissue volumes</b><br>FAST puts grey matter at about 45% in all three demo scans
    </td>
    <td width="50%" valign="top">
      <a href="docs/images/agreement.png"><img src="docs/images/gallery/agreement.webp" alt="Dice overlap between K-means, FAST and Atropos per tissue" width="100%"></a>
      <br><b>How much the methods agree</b><br>Dice overlap per tissue; 1 means the same voxels
    </td>
  </tr>
</table>

The scans are three healthy adults from OpenNeuro ds000001. The [full results](docs/results.md) have the numbers per scan, what bias correction changed, and why FAST is the default.

## What it does

| Step | What happens |
|---|---|
| **Align and register** | AC-PC alignment with ART, then registration to the MNI152 template with FSL FLIRT |
| **Clean up** | Skull stripping with FSL BET and bias-field correction with ANTs N4 |
| **Segment, three ways** | FSL FAST by default, next to K-means (the original method) and ANTs Atropos |
| **Measure** | Tissue volumes, agreement between the methods, and what N4 actually changed |
| **Render** | A rotating GIF and an interactive page of each brain in 3D |
| **Report** | An HTML report per scan, and one page for the whole run |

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

Then open `output/index.html`. Each scan takes roughly 5 to 7 minutes. Leave `--user` out on Windows and macOS.

Next: [use your own scans](docs/usage.md#use-your-own-scans), or [make it faster and pick another method](docs/usage.md#examples).

## Documentation

| Document | What's in it |
|---|---|
| [Usage](docs/usage.md) | Your own scans, running time, example commands, every output file |
| [Results and methods](docs/results.md) | The report explained, volumes and agreement per scan, why FAST is the default, what changed in K-means |
| [How it works](docs/how-it-works.md) | The workflow graph and what is inside the Docker image |
| [Development](docs/development.md) | Fast tests, and the full pipeline test inside the image |

## Data and licences

- **Demo scans**: [OpenNeuro ds000001](https://openneuro.org/datasets/ds000001) (Schonberg et al.,
  2012), released under **CC0**. `src/fetch_demo_data.py` downloads them and checks each file's
  SHA-256 ([manifest](src/demo_data.json)); no scan is stored in this repository.
- **FSL** is free for non-commercial use only ([licence](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/license)).
  Build the image yourself and do not publish it.
- **ANTs** is Apache 2.0. **ART** (`acpcdetect`, by Babak Ardekani, from [NITRC](https://www.nitrc.org/projects/art))
  is bundled as it was in the original project; ATRA, also in `utils/`, is not used by the pipeline.
- **MNI152 template**: FSL's MNI ICBM 152 non-linear 6th generation template, fetched from
  [TemplateFlow](https://www.templateflow.org/) (`tpl-MNI152NLin6Asym`); same voxels as FSL's copy,
  stored right-to-left instead of left-to-right.
- Earlier versions of this README showed ADNI scans. ADNI data cannot be redistributed, so those
  pictures are gone and every image here comes from the CC0 demo scans.
- The code is MIT licensed. This is a teaching and research tool, not a medical device.

## References

- [nipype](https://nipype.readthedocs.io/), [nilearn](https://nilearn.github.io/), [FSL](https://fsl.fmrib.ox.ac.uk/), [ANTs](https://github.com/ANTsX/ANTs)
- Ardekani, B. A. & Bachman, A. H. (2009). Model-based automatic detection of the anterior and posterior commissures on MRI scans. *NeuroImage* 46(3).
- Tustison, N. J. et al. (2010). N4ITK: improved N3 bias correction. *IEEE TMI* 29(6).
- Zhang, Y., Brady, M. & Smith, S. (2001). Segmentation of brain MR images through a hidden Markov random field model (FAST). *IEEE TMI* 20(1).
- Avants, B. B. et al. (2011). An open source multivariate framework for n-tissue segmentation (Atropos). *Neuroinformatics* 9(4).
- [quqixun/BrainPrep](https://github.com/quqixun/BrainPrep), which inspired the original pipeline.

## Contributor

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center"><a href="https://github.com/NatLee"><img src="https://avatars.githubusercontent.com/u/10178964?v=3?s=100" width="100px;" alt="Nat Lee"/><br /><sub><b>Nat Lee</b></sub></a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->
