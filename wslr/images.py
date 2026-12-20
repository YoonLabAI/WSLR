"""Optional registered-image extraction and explicit QC; no segmentation model."""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .panels import CSF_LABELS, DK36_LABELS


def _dependencies():
    try:
        import numpy as np
        import nibabel as nib
        from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
    except ImportError as error:
        raise RuntimeError("Image extraction requires the optional dependencies: python -m pip install '.[images]'") from error
    return np, nib, binary_erosion, distance_transform_edt, generate_binary_structure


@dataclass(frozen=True)
class ExtractionSettings:
    csf_clearance_mm: float = 1.5
    min_voxels: int = 200
    min_retained_fraction: float = 0.20
    erosion_iterations: int = 1

    def validate(self):
        import math
        if not math.isfinite(self.csf_clearance_mm) or self.csf_clearance_mm < 0:
            raise ValueError("CSF clearance must be finite and nonnegative")
        if isinstance(self.min_voxels, bool) or not isinstance(self.min_voxels, int) or self.min_voxels < 1:
            raise ValueError("min_voxels must be a positive integer")
        if not math.isfinite(self.min_retained_fraction) or not 0 <= self.min_retained_fraction <= 1:
            raise ValueError("min_retained_fraction must be between 0 and 1")
        if isinstance(self.erosion_iterations, bool) or not isinstance(self.erosion_iterations, int) or self.erosion_iterations < 1:
            raise ValueError("erosion_iterations must be a positive integer")


def _check_geometry(np, image, reference, description):
    if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"{description} must use spatial units of millimeters")
    if len(image.shape) != 3:
        raise ValueError(f"{description} must be a scalar 3D image")
    if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-3, rtol=0):
        raise ValueError(f"{description} geometry differs from segmentation; register/resample upstream")


def extract_regional_medians(
    image_paths: Mapping[str, str | Path], segmentation_path: str | Path, *,
    settings: ExtractionSettings | None = None,
    label_pairs: Mapping[str, tuple[int, ...]] = DK36_LABELS,
    csf_labels: tuple[int, ...] = CSF_LABELS,
) -> list[dict]:
    """Native-space medians from a common positive, finite tissue-core mask.

    Images must already be bias-corrected, aligned, and sampled on the same grid
    as integer DK cortical/subcortical labels. When both T1 and FLAIR are supplied,
    the joint-validity mask reproduces the manuscript's signal-extraction rule.
    Left/right labeled voxels are pooled BEFORE taking the regional median.
    """
    settings = settings or ExtractionSettings()
    settings.validate()
    if not image_paths or any(not isinstance(name, str) or not name.strip() for name in image_paths):
        raise ValueError("Provide at least one named image")
    if not label_pairs:
        raise ValueError("No target label definitions supplied")
    if not csf_labels or any(isinstance(x,bool) or not isinstance(x,int) or x<0 for x in csf_labels):
        raise ValueError("csf_labels must contain nonnegative integer label values")
    seen_labels = set()
    for region,labels in label_pairs.items():
        if not labels or any(isinstance(x,bool) or not isinstance(x,int) or x<=0 for x in labels):
            raise ValueError(f"Region {region!r} must use positive integer segmentation labels")
        if len(set(labels)) != len(labels) or seen_labels.intersection(labels):
            raise ValueError("Target label numbers must be unique across and within regions")
        seen_labels.update(labels)
        if set(labels)&set(csf_labels):
            raise ValueError(f"Region {region!r} overlaps the configured CSF labels")
    np, nib, erode, distance_transform, structure = _dependencies()
    segmentation = nib.load(str(segmentation_path))
    if segmentation.header.get_xyzt_units()[0] not in ('mm','unknown'):
        raise ValueError("Convert spatial units to millimeters before extraction")
    if len(segmentation.shape) != 3:
        raise ValueError("Segmentation must be 3D")
    if not np.isfinite(segmentation.affine).all():
        raise ValueError("Nonfinite segmentation affine")
    spacing = nib.affines.voxel_sizes(segmentation.affine)
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Invalid voxel dimensions")
    direction = segmentation.affine[:3, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-3, rtol=0):
        raise ValueError("Sheared image grids are unsupported for Euclidean CSF clearance")
    raw_seg = np.asarray(segmentation.dataobj)
    if not np.isfinite(raw_seg).all() or not np.allclose(raw_seg, np.rint(raw_seg), atol=1e-4, rtol=0):
        raise ValueError("Segmentation must contain finite integer labels, not tissue probabilities")
    if (raw_seg < 0).any() or raw_seg.max(initial=0) > np.iinfo(np.int32).max:
        raise ValueError("Segmentation label values are outside the supported range")
    seg = np.rint(raw_seg).astype(np.int32)
    present_labels = set(np.unique(seg).tolist())
    csf = np.isin(seg, csf_labels)
    if not csf.any():
        raise ValueError("No recognized CSF labels: clearance cannot be computed reliably")
    arrays = {}
    valid = np.ones(seg.shape, dtype=bool)
    for sequence, path in image_paths.items():
        image = nib.load(str(path))
        _check_geometry(np, image, segmentation, sequence)
        array = np.asarray(image.dataobj, dtype=np.float32)
        arrays[sequence] = array
        valid &= np.isfinite(array) & (array > 0)
    distance = distance_transform(~csf, sampling=spacing)
    connectivity = structure(3, 1)
    voxel_volume = float(np.prod(spacing))
    rows = []
    for region, labels in label_pairs.items():
        if not isinstance(region, str) or not region or not labels:
            raise ValueError("Region names and label lists must be nonempty")
        positions = np.where(np.isin(seg, labels))
        present = bool(len(positions[0]))
        if present:
            bounds = tuple(slice(max(0, int(v.min()) - settings.erosion_iterations),
                                 min(size, int(v.max()) + settings.erosion_iterations + 1))
                           for v, size in zip(positions, seg.shape))
            full = np.isin(seg[bounds], labels) & valid[bounds]
            eroded = erode(full, structure=connectivity, iterations=settings.erosion_iterations)
            core = eroded & (distance[bounds] > settings.csf_clearance_mm)
            full_n, eroded_n, core_n = int(full.sum()), int(eroded.sum()), int(core.sum())
        else:
            full_n = eroded_n = core_n = 0
        retained = core_n / eroded_n if eroded_n else 0.0
        # Preserve the published pooled-voxel rule. Flag absent sides separately.
        missing = [str(label) for label in labels if label not in present_labels]
        reasons = []
        if not present:
            reasons.append("missing_label")
        if core_n < settings.min_voxels:
            reasons.append("insufficient_core_voxels")
        if retained < settings.min_retained_fraction:
            reasons.append("insufficient_core_retention")
        for sequence, array in arrays.items():
            raw_median = float(np.median(array[bounds][core])) if core_n else None
            rows.append(dict(sequence=sequence, region=region,
                             intensity=raw_median if not reasons else None,
                             raw_core_median=raw_median, n_voxels=core_n,
                             eroded_core_voxels=eroded_n, full_valid_voxels=full_n,
                             retained_fraction_eroded=retained,
                             volume_mm3=int(len(positions[0])) * voxel_volume,
                             missing_labels=";".join(missing),
                             adequate_core=not reasons, qc_reason=";".join(reasons)))
    return rows
