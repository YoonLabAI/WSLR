"""Local-only command line interface. No network calls or telemetry."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

from . import __version__
from .core import score_profile
from .panels import DK36_REFERENCE, DK36_TARGETS, DK36_LABELS, PANEL_ID

FIELDS = ["scan_id", "sequence", "region", "intensity", "wslr", "log_intensity",
          "reference_log_median", "reference_center", "reference_count", "status", "detail"]


def _json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _destinations(paths, *, sources=(), force=False):
    resolved = [Path(path).resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Output files must have different paths")
    if any(path in {Path(p).resolve() for p in sources} for path in resolved):
        raise ValueError("An output path would overwrite an input")
    for index, path in enumerate(resolved):
        if path.exists() and any(Path(p).exists() and os.path.samefile(path, p)
                                 for p in [*sources, *resolved[:index]]):
            raise ValueError("An output path aliases another input or output")
        if path.exists() and (not force or not path.is_file()):
            raise ValueError(f"Output exists: {path.name}. Choose another path or explicitly use --force")


def _panel(args):
    if args.panel is None:
        return DK36_REFERENCE, DK36_TARGETS, PANEL_ID
    data = json.loads(args.panel.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"reference_regions", "target_regions"}:
        raise ValueError("Panel JSON must contain reference_regions and target_regions, with no other keys")
    # Validate configuration even before any input rows are read.
    score_profile({}, reference_regions=data["reference_regions"], target_regions=data["target_regions"])
    return tuple(data["reference_regions"]), tuple(data["target_regions"]), "custom-explicit-panel"


def _read_medians(args):
    groups = {}
    columns = [args.id_column, args.sequence_column, args.region_column, args.intensity_column]
    if len(set(columns)) != 4:
        raise ValueError("Input column mappings must be distinct")
    with args.input.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or any(name not in reader.fieldnames for name in columns):
            raise ValueError("Required CSV columns: " + ", ".join(columns))
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Duplicate CSV column names")
        for number, row in enumerate(reader, 2):
            if None in row:
                raise ValueError(f"Malformed CSV row {number}")
            sid, sequence, region = [str(row.get(name) or "").strip() for name in columns[:3]]
            if not sid or not sequence or not region:
                raise ValueError(f"Empty scan, sequence, or region on CSV row {number}")
            values = groups.setdefault((sid, sequence), {})
            if region in values:
                raise ValueError(f"Duplicate scan/sequence/region entry on CSV row {number}; medians are never averaged")
            raw = (row.get(args.intensity_column) or "").strip()
            try:
                value = float(raw) if raw else None
            except ValueError:
                value = None
            values[region] = value
    if not groups:
        raise ValueError("No regional median rows in input CSV")
    return groups


def _normalization_rows(groups, refs, targets):
    rows = []
    summary = []
    for (sid, sequence), values in groups.items():
        profile = score_profile(values, reference_regions=refs, target_regions=targets)
        for measurement in profile.measurements:
            rows.append({"scan_id": sid, "sequence": sequence, **measurement.as_dict()})
        summary.append(dict(scan_id=sid, sequence=sequence, valid_reference=profile.valid_reference,
                            ok=profile.ok, successful_targets=sum(m.status == "ok" for m in profile.measurements),
                            requested_targets=len(targets)))
    return rows, summary


def _qc(refs, targets, panel, summary):
    return dict(software="wslr", version=__version__, panel=panel, log_base="natural",
                reference_regions=list(refs), target_regions=list(targets),
                reference_rule="Equal region weights; exclude target if it belongs to the reference; require complete reference",
                profiles=summary, all_profiles_ok=all(row["ok"] for row in summary))


def normalize(args):
    refs, targets, panel = _panel(args)
    qc_path = args.qc or args.output.with_suffix(".qc.json")
    sources = [args.input] + ([args.panel] if args.panel else [])
    _destinations([args.output, qc_path], sources=sources, force=args.force)
    groups = _read_medians(args)
    ignored = sorted(set().union(*(v.keys() for v in groups.values())) - set(refs) - set(targets))
    if ignored:
        print(f"{len(ignored)} region name(s) outside the selected panel were ignored", file=sys.stderr)
    rows, summary = _normalization_rows(groups, refs, targets)
    _csv(args.output, rows, FIELDS)
    report = _qc(refs, targets, panel, summary)
    report["ignored_regions"] = ignored
    _json(qc_path, report)
    failures = sum(not row["ok"] for row in summary)
    print(f"Wrote {len(rows)} measurements from {len(summary)} sequence profiles; {failures} profile(s) with QC failures")
    return 2 if failures else 0


def images(args):
    from dataclasses import asdict
    from .images import ExtractionSettings, extract_regional_medians
    paths = {}
    for specification in args.image:
        sequence, separator, value = specification.partition("=")
        sequence = sequence.strip()
        if not separator or not sequence or not value.strip() or sequence in paths:
            raise ValueError("Use unique --image SEQUENCE=PATH entries")
        paths[sequence] = Path(value)
    if not args.scan_id.strip():
        raise ValueError("scan-id cannot be empty")
    prefix = args.output_prefix
    median_path = Path(str(prefix) + "_medians.csv")
    score_path = Path(str(prefix) + "_wslr.csv")
    qc_path = Path(str(prefix) + "_qc.json")
    _destinations([median_path, score_path, qc_path], sources=[args.segmentation, *paths.values()], force=args.force)
    settings = ExtractionSettings(args.csf_clearance_mm, args.min_voxels, args.min_retained_fraction)
    extracted = extract_regional_medians(paths, args.segmentation, settings=settings)
    medians = [{"scan_id": args.scan_id, **row} for row in extracted]
    groups = {}
    for row in medians:
        groups.setdefault((args.scan_id, row["sequence"]), {})[row["region"]] = row["intensity"]
    rows, summary = _normalization_rows(groups, DK36_REFERENCE, DK36_TARGETS)
    _csv(median_path, medians, list(medians[0]))
    _csv(score_path, rows, FIELDS)
    report = _qc(DK36_REFERENCE, DK36_TARGETS, PANEL_ID, summary)
    report["extraction_settings"] = asdict(settings)
    report["sequences_in_common_validity_mask"] = list(paths)
    report["geometry_resampled"] = False
    report["bias_correction_performed"] = False
    report["segmentation_performed"] = False
    report["anatomical_qc_required"] = True
    report["missing_labels_by_region"] = {
        row["region"]: [int(x) for x in row["missing_labels"].split(";")]
        for row in medians if row["missing_labels"]
    }
    if report["missing_labels_by_region"]:
        print("Review absent segmentation labels in the QC report before using results", file=sys.stderr)
    _json(qc_path, report)
    failures = sum(not row["ok"] for row in summary)
    print(f"Wrote native-space regional medians, WSLR, and QC; {failures} profile(s) with QC failures")
    return 2 if failures else 0


def example(args):
    _destinations([args.output], force=args.force)
    rows = []
    for sid, multiplier in [("SYNTHETIC_SCAN_001", 1.0), ("SYNTHETIC_SCAN_002", 3.0)]:
        for sequence, base in [("T1", 500.0), ("FLAIR", 300.0)]:
            for index, region in enumerate(DK36_TARGETS):
                value = multiplier * (base + 7 * index + 11 * (index % 3))
                rows.append(dict(scan_id=sid, sequence=sequence, region=region, intensity=value))
    _csv(args.output, rows, ["scan_id", "sequence", "region", "intensity"])
    print("Wrote 144 entirely synthetic measurements; the second scan differs only by a scale factor")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Within-scan signal log ratio (WSLR) for MRI research")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    n = commands.add_parser("normalize", help="Calculate WSLR from a long-format regional-median CSV")
    n.add_argument("--input", type=Path, required=True)
    n.add_argument("--output", type=Path, required=True)
    n.add_argument("--qc", type=Path)
    n.add_argument("--panel", type=Path, help="Explicit custom reference/target JSON; changes method definition")
    n.add_argument("--id-column", default="scan_id")
    n.add_argument("--sequence-column", default="sequence")
    n.add_argument("--region-column", default="region")
    n.add_argument("--intensity-column", default="intensity")
    n.add_argument("--force", action="store_true")
    n.set_defaults(run=normalize)
    im = commands.add_parser("images", help="Extract cores and WSLR from already-registered, segmented 3D images")
    im.add_argument("--image", action="append", required=True, metavar="SEQUENCE=PATH")
    im.add_argument("--segmentation", type=Path, required=True)
    im.add_argument("--scan-id", required=True)
    im.add_argument("--output-prefix", type=Path, required=True)
    im.add_argument("--csf-clearance-mm", type=float, default=1.5)
    im.add_argument("--min-voxels", type=int, default=200)
    im.add_argument("--min-retained-fraction", type=float, default=.20)
    im.add_argument("--force", action="store_true")
    im.set_defaults(run=images)
    e = commands.add_parser("example", help="Generate a synthetic CSV, with no imaging dependencies")
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--force", action="store_true")
    e.set_defaults(run=example)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"wslr: {error}", file=sys.stderr)
        return 2
