"""Dependency-free WSLR arithmetic, separate from image preprocessing/QC."""
from dataclasses import asdict, dataclass
from math import exp, isfinite, log
from statistics import median
from typing import Mapping, Sequence

from .panels import DK36_REFERENCE, DK36_TARGETS


@dataclass(frozen=True)
class Measurement:
    region: str
    intensity: float | None
    log_intensity: float | None
    reference_log_median: float | None
    reference_center: float | None
    reference_count: int
    wslr: float | None
    status: str
    detail: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Profile:
    measurements: tuple[Measurement, ...]
    reference_regions: tuple[str, ...]
    valid_reference: bool

    @property
    def ok(self) -> bool:
        return self.valid_reference and all(row.status == "ok" for row in self.measurements)


def _names(values: Sequence[str], argument: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{argument} must be a sequence of names, not one string")
    try:
        result = tuple(values)
    except TypeError as error:
        raise ValueError(f"{argument} must be a sequence of region names") from error
    if not result or any(not isinstance(v, str) or not v.strip() for v in result):
        raise ValueError(f"{argument} must contain nonempty region names")
    if len(set(result)) != len(result):
        raise ValueError(f"Duplicate names in {argument}")
    return result


def _positive(value: object) -> float | None:
    if isinstance(value, (bool, str, bytes)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if isfinite(result) and result > 0 else None


def score_profile(
    intensities: Mapping[str, object], *,
    reference_regions: Sequence[str] = DK36_REFERENCE,
    target_regions: Sequence[str] = DK36_TARGETS,
) -> Profile:
    """Score one scan and one sequence, returning explicit per-region QC states.

    The fixed reference must be complete, positive and finite. No epsilon is
    added and no missing reference parcel is silently dropped. Invalid optional
    targets outside the reference fail only their own measurement.
    """
    refs = _names(reference_regions, "reference_regions")
    targets = _names(target_regions, "target_regions")
    if len(refs) < 2:
        raise ValueError("At least two reference regions are required")
    valid = {name: _positive(intensities.get(name)) for name in set(refs + targets)}
    missing = [name for name in refs if name not in intensities]
    invalid = [name for name in refs if name in intensities and valid[name] is None]
    if missing or invalid:
        detail = "; ".join(part for part in (
            "Missing reference regions: " + ", ".join(missing) if missing else "",
            "Nonpositive/nonfinite/invalid reference intensities: " + ", ".join(invalid) if invalid else "",
        ) if part)
        rows = tuple(Measurement(name, valid[name], None, None, None,
                                 len(refs) - (name in refs), None,
                                 "incomplete_reference", detail) for name in targets)
        return Profile(rows, refs, False)
    logs = {name: log(valid[name]) for name in refs}
    rows = []
    for name in targets:
        count = len(refs) - (name in refs)
        value = valid[name]
        if value is None:
            status = "missing_target" if name not in intensities else "invalid_target"
            rows.append(Measurement(name, None, None, None, None, count, None, status,
                                    "Target intensity must be positive and finite"))
            continue
        reference = median(logs[other] for other in refs if other != name)
        target_log = log(value)
        rows.append(Measurement(name, value, target_log, reference, exp(reference),
                                count, target_log - reference, "ok"))
    return Profile(tuple(rows), refs, True)


def calculate_wslr(
    intensities: Mapping[str, object], *,
    reference_regions: Sequence[str] = DK36_REFERENCE,
    target_regions: Sequence[str] = DK36_TARGETS,
) -> dict[str, float]:
    """Convenient strict API: return scores or raise on any invalid input."""
    profile = score_profile(intensities, reference_regions=reference_regions, target_regions=target_regions)
    if not profile.ok:
        failures = [f"{row.region}: {row.status} ({row.detail})" for row in profile.measurements if row.status != "ok"]
        raise ValueError("WSLR could not be calculated: " + "; ".join(failures))
    return {row.region: row.wslr for row in profile.measurements}
