[Back to the README](../README.md)

# How it works

## What it does

```mermaid
flowchart TD
    scan[/"T1-weighted scan (.nii or .nii.gz)"/]
    subgraph prep["Preprocessing (original chain)"]
        acpc["AC-PC detection and alignment<br/>ART acpcdetect"]
        gz["gzip"]
        reorient["Reorient to standard<br/>FSL fslreorient2std"]
        flirt["Affine registration to MNI152<br/>FSL FLIRT, 12 dof"]
        bet["Skull stripping<br/>FSL BET"]
        n4["Bias-field correction<br/>ANTs N4"]
        enhance["Histogram-equalised view<br/>for the report"]
    end
    subgraph seg["Tissue segmentation"]
        fast["FSL FAST<br/>primary by default"]
        kmeans["K-means<br/>the original method"]
        atropos["ANTs Atropos"]
    end
    subgraph out["Outputs and analysis"]
        maps["GM / WM / CSF maps<br/>nilearn"]
        final["final_output/"]
        analysis["Volumes, TIV, Dice agreement,<br/>CJV / CNR before and after N4"]
        render["3D surface: marching cubes<br/>turntable GIF + interactive page"]
        report["HTML report per scan"]
        index["index.html for the whole run"]
    end
    scan --> acpc --> gz --> reorient --> flirt --> bet --> n4 --> enhance
    n4 --> fast
    n4 --> kmeans
    n4 --> atropos
    fast -- "primary (--segmentation)" --> maps
    fast -- primary --> render
    kmeans -. "--segmentation kmeans" .-> maps
    atropos -. "--segmentation atropos" .-> maps
    flirt --> maps
    maps --> final
    acpc --> final
    fast --> analysis
    kmeans --> analysis
    atropos --> analysis
    analysis --> report
    render --> report
    maps --> report
    enhance --> report
    report --> index
```

Each box is a nipype node; nipype runs them in order, in parallel across scans when you ask it to,
and draws the graph for you (`output/graph.png`). Every node writes its result into its own folder,
so you can open any intermediate image in a viewer such as [FSLeyes](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/utilities/fsleyes)
or [ITK-SNAP](http://www.itksnap.org/).

## Inside the Docker image

The image holds exactly the tools the pipeline calls and nothing else; `docker images` reports
**2.0 GB**. The layers:

| Part | What | Size |
|---|---|---|
| Base | `python:3.14-slim` plus graphviz, netpbm, bc/dc and BLAS/LAPACK from apt | 0.27 GB |
| Python packages | nipype 1.12, nibabel, nilearn, scikit-learn, scikit-image, matplotlib, plotly, pandas | 0.73 GB |
| FSL (5 conda packages) | `fslreorient2std`, `flirt`, `bet`, `fast`, `fslmaths` and friends | 0.47 GB |
| ANTs 2.6.5 | `N4BiasFieldCorrection` and `Atropos` only, from the official release | 45 MB |
| ART | `acpcdetect` and its three model files (bundled in `utils/`) | 25 MB |
| MNI152 template | FSL's MNI152 T1 at 1 mm and 2 mm (TemplateFlow mirror, SHA-256 checked) | 13 MB |

The previous setup built a neurodocker image that downloaded the whole of FSL 6.0.5.1 (a 4.1 GB
archive before unpacking) and every ANTs program (a 709 MB zip), then a second image on top. One
`Dockerfile` with three build stages replaces both. It runs on CPU only; give the container
`--memory 8g` and the 1 mm pipeline fits comfortably.
