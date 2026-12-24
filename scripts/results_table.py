"""Print the README results tables (Markdown) from an exported model.

Usage:
    .venv/bin/python scripts/results_table.py --model-dir web/model --teacher runs/signal_teacher/metrics.json

Reads model_meta.json (written by ecgai.train.export) and, when given, the metrics.json of the
signal teacher. Prints two tables:
  1. Test AUROC with 95% interval per shown head: the waveform teacher next to the image model
     on clean pages, simulated photos, and varied pages.
  2. The risk band cuts with the sensitivity and specificity measured on the test split, and
     how many test ECGs of each band had the finding.
Nothing is computed here; every number is copied from the two files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CONDITIONS = (("test_clean", "Image, clean page"), ("test_photo", "Image, simulated photo"), ("test_varied", "Image, varied pages"))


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


def cut(v: float) -> str:
    """A probability cut as a percentage with enough digits to be told from its neighbour."""
    p = 100 * v
    return f"{p:.0f}%" if p >= 10 else (f"{p:.1f}%" if p >= 1 else f"{p:.2f}%")


def band_cell(counts: dict | None) -> str:
    if not counts or not counts.get("n"):
        return "none"
    share = counts["n_pos"] / counts["n"]
    return f"{counts['n_pos']} of {counts['n']} ({percent(share, 1 if share < 0.095 else 0)})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=Path("web/model"))
    ap.add_argument("--teacher", type=Path, default=None, help="metrics.json of the signal teacher (optional)")
    args = ap.parse_args()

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
        cells = [t["name"]]
        for k in points:
            rates = test.get(k) or {}
            cells += [cut(th[k]["threshold"]), f"{percent(rates.get('sensitivity'))} / {percent(rates.get('specificity'))}"]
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


if __name__ == "__main__":
    main()
