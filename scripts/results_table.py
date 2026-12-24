"""Print the README results tables (Markdown) from an exported model.

Usage:
    .venv/bin/python scripts/results_table.py --model-dir web/model --teacher runs/signal_teacher/metrics.json \
        [--report reports/export_report.json]

Reads model_meta.json (written by ecgai.train.export) and, when given, the metrics.json of the
signal teacher. Prints two tables:
  1. Test AUROC with 95% interval per shown head: the waveform teacher next to the image model
     on clean pages, simulated photos, and varied pages.
  2. The risk band cuts with the sensitivity and specificity measured on the test split, and
     how many test ECGs of each band had the finding. When the two cuts of a head would print
     the same, both get one more decimal.
With --report (the export_report.json of the same export) it adds plain Markdown lines after the
tables (report_lines): the input check per kind of picture including turned pages and two-ECG
pictures, the OMI head among ECGs with an acute MI diagnosis, the OMI source probe on both
splits, the new AF heads on ECGs in atrial fibrillation and on paced ECGs, and exact binomial
intervals at the low cut. A block an older report does not have is named as missing.
Nothing is computed here; every number is copied from the files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDITIONS = (("test_clean", "Image, clean page"), ("test_photo", "Image, simulated photo"), ("test_varied", "Image, varied pages"))
SPLIT_NAMES = (("val", "Validation"), ("test", "Test"))
BAND_NAMES = ("low", "intermediate", "high")
WRONG_PICTURE_NAMES = {
    "turned_90": "turned by 90 degrees",
    "turned_180": "turned by 180 degrees",
    "turned_270": "turned by 270 degrees",
    "two_ecg_stacked": "two ECGs, one above the other",
    "two_ecg_side_by_side": "two ECGs side by side",
}
PROBE_GROUP_NAMES = {
    "ptbxl_acute_mi_pattern": "PTB-XL ECGs with an acute MI pattern",
    "ptbxl_presumptive_negative": "PTB-XL ECGs taken as negative",
    "reference_negative": "angiography cohort ECGs without OMI",
}
OUTSIDE_NAMES = {"afib_flutter": "ECGs in atrial fibrillation or flutter", "paced": "Paced ECGs"}


def auroc_cell(m: dict | None) -> str:
    """'0.913 (0.882 to 0.940)', or 'n/a'."""
    if not m or m.get("auroc") is None:
        return "n/a"
    cell = f"{m['auroc']:.3f}"
    if m.get("auroc_lo") is not None and m.get("auroc_hi") is not None:
        cell += f" ({m['auroc_lo']:.3f} to {m['auroc_hi']:.3f})"
    return cell


def percent(v: float | None, digits: int = 0) -> str:
    return "n/a" if v is None else f"{100 * v:.{digits}f}%"


def cut(v: float, more: int = 0) -> str:
    """A probability cut as a percentage: no decimal from 10%, one from 1%, two below; `more` adds decimals."""
    p = 100 * v
    digits = (0 if p >= 10 else (1 if p >= 1 else 2)) + int(more)
    return f"{p:.{digits}f}%"


def cut_pair(a: float, b: float) -> tuple[str, str]:
    """The two cuts of one head as percentages that can be told apart.

    Both are printed as cut() prints them. When the two texts are the same although the cuts
    differ, both get one more decimal (0.1544 and 0.1549 print as 15.4% and 15.5%, not 15% and
    15%), and another one while they still read the same, up to four. Equal cuts stay equal.
    """
    more = 0
    while cut(a, more) == cut(b, more) and a != b and more < 4:
        more += 1
    return cut(a, more), cut(b, more)


def band_cell(counts: dict | None) -> str:
    if not counts or not counts.get("n"):
        return "none"
    share = counts["n_pos"] / counts["n"]
    return f"{counts['n_pos']} of {counts['n']} ({percent(share, 1 if share < 0.095 else 0)})"


def count_share(k: int | None, n: int | None, digits: int = 1) -> str:
    """'339 of 361 (93.9%)', or 'n/a' without a count."""
    if k is None or not n:
        return "n/a"
    return f"{k:,} of {n:,} ({percent(k / n, digits)})"


def interval_cell(entry: dict | None) -> str:
    """'84 of 87, 96.6% (90.3% to 99.3%)' from a share with its exact interval."""
    if not entry or not entry.get("n"):
        return "n/a"
    return f"{entry['k']:,} of {entry['n']:,}, {percent(entry['share'], 1)} ({percent(entry['lo'], 1)} to {percent(entry['hi'], 1)})"


def input_check_lines(report: dict) -> list[str]:
    by_kind = (report.get("input_check_report") or {}).get("by_kind")
    if not by_kind:
        return ["Input check by kind of picture: not in this report."]
    lines = [f"Input check by kind of picture (share rejected; {' and '.join(by_kind['renderings'])} rendering together):", ""]
    for split, name in SPLIT_NAMES:
        kinds, n_ecgs = by_kind.get(split), by_kind["n_ecgs_turned_and_two_ecg"].get(split)
        if not kinds or not n_ecgs:
            continue
        wrong = {**kinds["turned"], **kinds["two_ecg"]}
        lines.append(
            f"- {name}, ECG pages that must not pass ({n_ecgs:,} ECGs): "
            + "; ".join(f"{WRONG_PICTURE_NAMES.get(kind, kind)} {count_share(r['n_rejected'], r['n'])}" for kind, r in wrong.items()) + "."
        )
        lines.append(
            f"- {name}, generated non-ECG pictures by kind: "
            + "; ".join(f"{kind.replace('_', ' ')} {count_share(r['n_rejected'], r['n'])}" for kind, r in kinds["non_ecg"].items() if r["n"])
            + f"; all kinds {count_share(kinds['non_ecg_all']['n_rejected'], kinds['non_ecg_all']['n'])}."
        )
    return lines


def omi_lines(report: dict) -> list[str]:
    omi = report.get("omi_by_acute_mi")
    if not omi:
        return ["OMI among ECGs with an acute MI diagnosis: not in this report."]

    def auroc(m: dict) -> str:
        return f"{auroc_cell(m)} ({m['n']:,} ECGs, {m['n_pos']:,} OMI)"

    lines = [f"OMI among ECGs with an acute MI diagnosis ({omi['rendering']} pages, angiography cohort, AUROC with 95% interval):", ""]
    for split, name in SPLIT_NAMES:
        part = omi.get(split)
        if not part:
            continue
        line = f"- {name}: OMI against other ECGs with acute MI {auroc(part['within_acute_mi'])}; OMI against ECGs without acute MI {auroc(part['against_no_acute_mi'])}."
        if part.get("bands"):
            line += " OMI bands: " + "; ".join(
                f"{band} {part['bands'][band]['n']:,} ECGs with {part['bands'][band]['n_omi']:,} OMI and {part['bands'][band]['n_acute_mi']:,} with any acute MI" for band in BAND_NAMES
            ) + "."
        lines.append(line)
    return lines


def probe_lines(report: dict) -> list[str]:
    probes = (report.get("probes") or {}).get("probes") or {}
    found = [(key, name) for key, name in (("omi", "Validation, clean"), ("omi_photo", "Validation, photo"), ("omi_test", "Test, clean"), ("omi_photo_test", "Test, photo")) if probes.get(key)]
    if not found:
        return ["OMI source probe: not in this report."]
    lines = ["OMI source probe (median OMI probability and the number of ECGs in the low / intermediate / high band):", ""]
    for key, name in found:
        parts = []
        for group, values in probes[key]["groups"].items():
            median = "n/a" if values.get("median_probability") is None else f"{values['median_probability']:.2f}"
            share = values.get("band_share")
            bands = "" if not share else ", bands " + " / ".join(f"{int(round(share[band] * values['n'])):,}" for band in BAND_NAMES)
            parts.append(f"{PROBE_GROUP_NAMES.get(group, group)} n {values['n']:,}, median {median}{bands}")
        lines.append(f"- {name}: " + "; ".join(parts) + ".")
    if not probes.get("omi_test"):
        lines.append("- Test: not in this report.")
    return lines


def af_lines(report: dict, names: dict) -> list[str]:
    outside = report.get("af_outside_definition")
    if not outside:
        return ["New AF heads on ECGs in atrial fibrillation and on paced ECGs: not in this report."]
    lines = ["New AF heads on ECGs they are not defined for (ECGs in the high band of the head):", ""]
    for split, name in SPLIT_NAMES:
        for group, heads in (outside.get(split) or {}).items():
            parts = [
                f"{names.get(head, head)}: "
                + (", ".join(f"{count_share(m['n_high'], m['n'])} {rendering}" for rendering, m in renderings.items() if m["n_high"] is not None) or "no risk bands")
                for head, renderings in heads.items()
            ]
            lines.append(f"- {OUTSIDE_NAMES.get(group, group)}, {name.lower()}: " + "; ".join(parts) + ".")
    return lines


def interval_lines(report: dict, names: dict) -> list[str]:
    intervals = report.get("low_cut_intervals")
    if not intervals or not intervals.get("tasks"):
        return ["Exact intervals at the low cut: not in this report."]
    lines = [f"Sensitivity at the low cut and share of positives in the low band, with {intervals['method']} intervals (counts are ECGs):", ""]
    for key, entry in intervals["tasks"].items():
        for split, name in SPLIT_NAMES:
            e = (entry or {}).get(split)
            if e:
                lines.append(
                    f"- {names.get(key, key)}, {name.lower()}: sensitivity {interval_cell(e['sensitivity_at_low_cut'])}; "
                    f"positives in the low band {interval_cell(e['low_band_positive_share'])}."
                )
    return lines


def report_lines(report: dict, meta: dict) -> list[str]:
    """The Markdown lines --report adds after the tables, from an export_report.json and its model_meta.json.

    Five blocks, a blank line between them: the input check per kind of picture, the OMI head
    among ECGs with an acute MI diagnosis, the OMI source probe, the new AF heads outside their
    definition, and the exact intervals at the low cut. A block the report does not hold gives
    one line that says so.
    """
    names = {t["key"]: t["name"] for t in meta.get("tasks", [])}
    blocks = [input_check_lines(report), omi_lines(report), probe_lines(report), af_lines(report, names), interval_lines(report, names)]
    lines: list[str] = []
    for block in blocks:
        lines += ([""] if lines else []) + block
    return lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=Path("web/model"))
    ap.add_argument("--teacher", type=Path, default=None, help="metrics.json of the signal teacher (optional)")
    ap.add_argument("--report", type=Path, default=None, help="export_report.json of the same export: adds the report lines after the tables (optional)")
    args = ap.parse_args(argv)

    meta = json.loads((args.model_dir / "model_meta.json").read_text())
    teacher = json.loads(args.teacher.read_text())["test"] if args.teacher else {}
    shown = [t for t in meta["tasks"] if t.get("trained") and t.get("group") in ("target", "finding")]

    head = ["Prediction", "Test ECGs (positive)"] + (["Waveform teacher"] if teacher else []) + [name for _, name in CONDITIONS]
    print("| " + " | ".join(head) + " |")
    print("| " + " | ".join(["---"] * len(head)) + " |")
    for t in shown:
        metrics = t.get("metrics") or {}
        ref = metrics.get("test_clean") or {}
        row = [t["name"], f"{ref.get('n', 0):,} ({ref.get('n_pos', 0):,})"]
        if teacher:
            row.append(auroc_cell(teacher.get(t["key"])))
        row += [auroc_cell(metrics.get(key)) for key, _ in CONDITIONS]
        print("| " + " | ".join(row) + " |")

    print()
    head = ["Prediction", "Low cut", "Sensitivity / specificity at the low cut", "High cut", "Sensitivity / specificity at the high cut", "Had the finding: low band", "Intermediate band", "High band"]
    print("| " + " | ".join(head) + " |")
    print("| " + " | ".join(["---"] * len(head)) + " |")
    for t in shown:
        th = t.get("thresholds")
        if not th:
            print("| " + " | ".join([t["name"], "no bands (fewer than 20 positive or 20 negative validation ECGs)"] + [""] * 6) + " |")
            continue
        test = th.get("test") or {}
        points = sorted(("sens90", "spec90"), key=lambda k: th[k]["threshold"])
        cuts = cut_pair(th[points[0]]["threshold"], th[points[1]]["threshold"])
        cells = [t["name"]]
        for k, text in zip(points, cuts):
            rates = test.get(k) or {}
            cells += [text, f"{percent(rates.get('sensitivity'))} / {percent(rates.get('specificity'))}"]
        bands = test.get("bands") or {}
        cells += [band_cell(bands.get(b)) for b in ("low", "intermediate", "high")]
        print("| " + " | ".join(cells) + " |")

    check = meta.get("input_check")
    print()
    if check:
        print(
            f"Input check: passes {percent(check['ecg_pass_rate'], 1)} of {check['n_ecg']:,} rendered test ECG pages and rejects "
            f"{percent(check['non_ecg_reject_rate'], 1)} of {check['n_non_ecg']:,} generated non-ECG pictures."
        )
    else:
        print("Input check: not available in this model.")
    hidden = [t["name"] for t in meta["tasks"] if not t.get("trained") and t.get("group") in ("target", "finding")]
    if hidden:
        print("Not available in this model: " + "; ".join(hidden) + ".")

    if args.report is not None:
        print()
        for line in report_lines(json.loads(args.report.read_text()), meta):
            print(line)


if __name__ == "__main__":
    main()
