"""Recompute crossing, propagation and initiation measures from archived load histories and separation events."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .data import Archive


def crossing_measure(history, boundary_x):
    """Initiation load, largest load up to the first tip arrival at boundary_x + 2, and their ratio."""
    initial = np.flatnonzero(history[:, 2] > 0)
    crossed = np.flatnonzero(history[:, 10] >= boundary_x + 2)
    initiation = float(history[initial[0], 1]) if initial.size else None
    propagation = float(history[: crossed[0] + 1, 1].max()) if crossed.size else None
    return dict(
        initiation=initiation,
        propagation=propagation,
        crossing_ratio=propagation / initiation if initiation and propagation else None,
        reached_crossing=bool(crossed.size),
        maximum_load=float(history[:, 1].max()),
    )


def first_separation(history):
    """Load of the first accepted step with a separated pair."""
    rows = np.flatnonzero(history[:, 2] > 0)
    return float(history[rows[0], 1]) if rows.size else None


def main_crack(events, meta):
    """Radius-3 periodic connectivity of separated-pair midpoints, rooted at the pre-crack."""
    xyz = events[:, 3:6].copy()
    xyz[:, :2] -= xyz[:, :2].min(axis=0)
    xyz[:, 2] = np.mod(xyz[:, 2], meta["Lz"])
    pairs = cKDTree(xyz, boxsize=[1e6, 1e6, meta["Lz"]]).query_pairs(
        3.0, output_type="ndarray"
    )
    graph = csr_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xyz), len(xyz))
    )
    _, labels = connected_components(graph, directed=False)
    root = np.flatnonzero(
        (events[:, 3] < meta["a0"] + 1) & (abs(events[:, 4] - meta["y0"]) < 1)
    )
    mask = labels == labels[root[0]] if root.size else np.zeros(len(xyz), bool)
    return mask & (events[:, 3] > meta["a0"] + 0.5)


def multigrain_measure(history, events, meta, reference=None, scale=1.0):
    """Main-crack size, final load, load steps without new separation, and distance to a reference path."""
    selected = main_crack(events, meta)
    points = events[selected, 3:5]
    if not len(points):
        return dict(main_pairs=0, final_load=float(history[-1, 1]), holds=None), points
    start = np.flatnonzero(history[:, 2] > 100)
    valid = np.arange(len(history)) >= (start[0] if start.size else len(history))
    hold = (
        valid
        & (history[:, 3] == 0)
        & (history[:, 10] > 0.15 * meta["W"])
        & (history[:, 10] < meta["W"] - 10)
    )
    out = dict(
        main_pairs=len(points),
        final_load=float(history[-1, 1]),
        holds=int(hold.sum()),
        held_load=float(history[hold, 1].max()) if hold.any() else None,
    )
    if reference is not None:
        limit = min(points[:, 0].max(), reference[:, 0].max())
        distance = cKDTree(reference).query(points[points[:, 0] <= limit])[0]
        out["projected_reference_distance"] = float(scale * distance.mean())
    return out, points


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _check(checks, name, value, target, tolerance=2e-6):
    checks.append(
        dict(
            check=name,
            difference=value - target,
            passed=bool(abs(value - target) < tolerance),
        )
    )


def reproduce(output, archive=None):
    """Recompute the archived summaries from the raw histories and compare them value by value."""
    archive = archive or Archive()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, checks = [], []

    # Single-junction bicrystals: crossing, parallel junction and crack on the junction.
    control = archive.json("data/results/bicrystal_controls.json")
    groups = [("reference", "reference", control["reference"])]
    for group in ("crossing", "crack on the junction", "parallel, junction 2 h above"):
        for method, values in control[group].items():
            for value in values if isinstance(values, list) else [values]:
                if value is not None:
                    groups.append((group, method, value))
    for group, method, expected in groups:
        result = crossing_measure(archive.array(expected["tag"]), 16.0)
        result.update(
            group=group, construction=method, run=archive.run(expected["tag"])["id"]
        )
        # A remote junction failure is a location event, not a crack-crossing ratio.
        if group.startswith("parallel") and "plain" in method:
            result["crossing_ratio"] = None
            result["interpretation"] = "remote junction separation"
        for key, source_key in [("initiation", "init"), ("propagation", "cross")]:
            target = expected.get(source_key)
            if target is not None and result[key] is not None:
                _check(checks, f"{result['run']}:{key}", result[key], target)
        rows.append(result)
    write_csv(output / "bicrystal_measures.csv", rows)

    # Transparent multigrain specimens: final loads and load steps without new separation.
    expected_all = archive.json("data/results/multigrain_controls.json")
    polyrows = []
    for seed in (1, 2, 3, 4):
        ref = f"pxt0_s{seed}_naive_e19"
        _, points = multigrain_measure(
            archive.array(ref), archive.array(ref, "events"), archive.metadata(ref)
        )
        expected = expected_all[f"-_s{seed}"]
        for method, tag, key in [
            ("reference", ref, "single crystal"),
            ("merging", f"pxtJm_s{seed}_naive_e19", "merged, energy-matched"),
            ("ghost", f"pxtEm1_s{seed}_ghost_e19cm025", "coupling, mu 1e-1"),
        ]:
            value, _ = multigrain_measure(
                archive.array(tag),
                archive.array(tag, "events"),
                archive.metadata(tag),
                points,
            )
            value.update(seed=seed, method=method)
            polyrows.append(value)
            for field, target in [("final_load", "lam_final"), ("holds", "holds")]:
                if target in expected[key]:
                    _check(
                        checks,
                        f"multigrain:{seed}:{method}:{field}",
                        value[field],
                        expected[key][target],
                    )
    write_csv(output / "multigrain_measures.csv", polyrows)

    # Tensile strips: load of the first separated pair.
    strips = archive.json("data/results/tensile_initiation.json")
    striprows = []
    for specimen, constructions in strips.items():
        for method, expected in constructions.items():
            if not isinstance(expected, dict) or "tag" not in expected:
                continue
            load = first_separation(archive.array(expected["tag"]))
            striprows.append(dict(specimen=specimen, construction=method, first_separation=load))
            if expected.get("first_sep") and load is not None:
                _check(checks, f"strip:{specimen}:{method}", load, expected["first_sep"][0])
    write_csv(output / "strip_initiation.csv", striprows)

    report = dict(
        checks=checks,
        checks_passed=all(c["passed"] for c in checks),
        scope="Reanalysis of archived records; no fracture simulation is run.",
    )
    (output / "reproduction_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if not report["checks_passed"]:
        raise RuntimeError(
            "Archived-data comparison failed; see reproduction_report.json"
        )
    return report
