"""Generate geometric cubes for software tests/demos, NOT synthetic clinical brains."""
from pathlib import Path
import argparse
import numpy as np
import nibabel as nib
from wslr.panels import DK36_LABELS


def make_example(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    paths = [destination / name for name in ("SYNTHETIC_T1.nii.gz", "SYNTHETIC_FLAIR.nii.gz", "SYNTHETIC_labels.nii.gz")]
    if any(path.exists() for path in paths):
        raise ValueError("Example images already exist; use a new empty directory")
    labels = np.full((64, 64, 24), 24, dtype=np.int16)
    first = np.full(labels.shape, 10.0, dtype=np.float32)
    # All 72 labels are geometric cubes. They are NOT anatomical segmentations.
    for region_index, pair in enumerate(DK36_LABELS.values()):
        for side_index, label in enumerate(pair):
            index = region_index * 2 + side_index
            x, y, z = 2 + 10 * (index % 6), 2 + 10 * ((index // 6) % 6), 2 + 10 * (index // 36)
            block = (slice(x, x + 8), slice(y, y + 8), slice(z, z + 8))
            labels[block] = label
            first[block] = 100 + 5 * region_index + 2 * side_index
    affine = np.eye(4)
    for path, data in zip(paths, [first, first * 2, labels]):
        image = nib.Nifti1Image(data, affine)
        image.header.set_xyzt_units("mm")
        nib.save(image, path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    print(*make_example(parser.parse_args().output_directory), sep="\n")
