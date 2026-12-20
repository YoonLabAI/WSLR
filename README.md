# Within-scan signal log ratio (WSLR)

Calculate the signal of each of 36 bilateral brain regions relative to the other 35 in the same MRI sequence. Start from a CSV of regional medians or extract medians from prepared NIfTI images and a matching segmentation. No reference participants, trained models or study files are needed.

**Start here** — open [START_HERE.ipynb](START_HERE.ipynb) in Jupyter and choose **Run All**. The notebook uses invented numbers and, if the image libraries are installed, geometric cubes. It writes example results to a temporary folder. No downloads occur during calculation.

## Try it in a terminal

Open a terminal in the directory containing this README and use Python 3.10 or later. The CSV workflow uses the Python standard library.

```sh
python -m wslr normalize --input examples/synthetic_medians.csv --output output/demo.csv
```

Expect 72 rows, 36 for each of two sequences, with zero failed profiles. The quality report is `output/demo.qc.json`. For the synthetic FLAIR scan, three example regions have the following scores.

| Region | Median signal | Reference | WSLR | Relative difference |
|---|---:|---:|---:|---:|
| Entorhinal cortex | 80 | 100 | −0.2231 | −20% |
| Amygdala | 100 | 100 | 0.0000 | 0% |
| Hippocampus | 120 | 100 | +0.1823 | +20% |

The examples illustrate arithmetic. The values have no diagnostic meaning.

## Use your own data

### Option 1. Regional medians

Follow [synthetic_medians.csv](examples/synthetic_medians.csv) and the [region and label list](examples/regions.csv). Each row supplies four fields.

| Field | What to enter |
|---|---|
| `scan_id` | A local code unique to the examination. Give repeat visits different codes. |
| `sequence` | A sequence name, such as `FLAIR` or `T1`. Each sequence is scored independently. |
| `region` | One of the 36 region names, with the exact spelling shown in the list. |
| `intensity` | A positive, finite median of all retained voxels pooled across both hemispheres. |

Use one row per scan, sequence and region. The calculator rejects duplicate rows. It reports extra region names in the QC file. Missing or invalid reference medians leave the full default profile unscored. Check `status` and `detail` before using `wslr`. The program never substitutes zero for missing data.

```sh
python -m wslr normalize --input local/medians.csv --output output/scores.csv
```

For different CSV headers, see `python -m wslr normalize --help`. To override the default panel, pass `--panel` and a JSON file containing two lists of region names, `reference_regions` and `target_regions`. A different panel changes the measurement.

### Option 2. Prepared MRI images

Install optional dependencies from this folder in your preferred Python environment. For Jupyter, the optional `notebook` extra adds JupyterLab and a Python kernel.

```sh
python -m pip install ".[images]"
```

To try the complete workflow with synthetic volumes, run these commands in the same directory.

```sh
python -m examples.make_synthetic_images output/cubes
python -m wslr images --scan-id demo --image T1=output/cubes/SYNTHETIC_T1.nii.gz --image FLAIR=output/cubes/SYNTHETIC_FLAIR.nii.gz --segmentation output/cubes/SYNTHETIC_labels.nii.gz --output-prefix output/demo_image
```

For your own data, replace the paths and the scan ID. Quote the full `"FLAIR=path with spaces/FLAIR.nii.gz"` argument when needed.

```sh
python -m wslr images --scan-id scan_001 --image T1=local/T1.nii.gz --image FLAIR=local/FLAIR.nii.gz --segmentation local/labels.nii.gz --output-prefix output/scan_001
```

- Supply bias-corrected 3D volumes registered to the same voxel grid as a 3D integer label image. Prepare registration, bias correction and segmentation upstream. Verify alignment and parcel boundaries visually.
- The default labels are 34 Desikan–Killiany cortical pairs plus hippocampus and amygdala, using FreeSurfer-compatible numbering. The CSF labels are 4, 5, 14, 15, 24, 43, 44 and 72. Check these against your segmentation. Spatial units must be millimetres. Unknown header units are assumed to be millimetres.
- For the paired T1 and FLAIR procedure, supply both sequences. Only voxels with finite positive values in every supplied sequence enter the shared mask. Supplying a single sequence is supported and can change the mask.
- Left and right voxels are pooled before taking a median. The mask undergoes one voxel of erosion with six face-sharing neighbours. Retained voxels must be more than 1.5 mm from labelled CSF. A core must retain at least 200 voxels and at least 20% of the eroded mask.

| Output suffix | Contents |
|---|---|
| `_medians.csv` | Core counts, retention, missing labels, original label volume, QC flags and regional medians. Only `intensity` is passed to scoring. |
| `_wslr.csv` | Log ratios, reference centres, reference counts, status and details for each region. |
| `_qc.json` | Panel definition, extraction settings, sequence names, missing labels and profile status. |

Inspect `missing_labels_by_region` even when all profiles pass. One side alone can meet the pooled voxel threshold. Verify both sides before treating a measurement as bilateral. Image and mask quality remain the user's responsibility.

Both commands return code 0 on successful calculation and 2 on invalid input or a failed profile. A failed profile can still produce QC files. Choose fresh output paths for each run. The optional `--force` flag replaces existing results.

## How WSLR works

For each scan and sequence, let `S[i]` be the bilateral median signal in region `i`.

```text
WSLR[i] = ln(S[i]) − median(ln(S[j]) for j ≠ i)
```

The reference gives equal weight to each of the other 35 regions. A score of zero means that the target equals its reference. Convert a score to percentage difference with `100 * math.expm1(score)`. Multiplying all signals by one positive factor leaves scores unchanged. Spatial bias, additive offsets, segmentation error and changes in the reference regions can still affect the measurement.

### Use the Python functions

```python
from wslr import DK36_TARGETS, calculate_wslr, score_profile

medians = {name: 100.0 for name in DK36_TARGETS}
medians["hippocampus"] = 120.0
scores = calculate_wslr(medians)
print(round(scores["hippocampus"], 4))  # 0.1823
print(score_profile(medians).ok)        # True
```

Use `calculate_wslr` for strict calculation, `score_profile` for per-region quality checks and `extract_regional_medians` for prepared images. Run the package tests with `python -m unittest discover -s tests`. Image tests require the optional image dependencies.

## Research use

The Python module and output score column are both named `wslr`. Keep participant identifiers, clinical files, results and private notebook outputs outside shared repositories. Review the [licence status](LICENSE_PENDING.md) before distributing the software.
