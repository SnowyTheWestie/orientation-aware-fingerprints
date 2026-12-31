#!/usr/bin/env python3
"""Reproducibility audit for SnowyTheWestie/orientation-aware-fingerprints.

Run from a local checkout, or pass --repo PATH:
    python reproducibility_check.py --repo .
    python reproducibility_check.py --repo . --execute --notebooks 05 06
    python reproducibility_check.py --repo . --execute

The checker does not modify coaf.py, any manuscript file, or original notebooks.
Execution takes place in an isolated copy under .reproducibility_audit/workspace.
The four original notebooks can take substantial computation time.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import json
import math
import os
import shutil
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

NAMES = {
    "01": "01_similarity_retention.ipynb",
    "02": "02_two_component_similarity.ipynb",
    "03": "03b_matched_attachment_positions.ipynb",
    "04": "04_matched_topology_benchmark.ipynb",
    "05": "05_unrestricted_nearest_neighbors_SC_SO.ipynb",
    "06": "06_conditional_orientation_heterocycles.ipynb",
}
DATA_NAMES = (
    "SMILES_1aa.csv", "Combinatorial_FS_DEL.csv",
    "heterocycles.csv", "LibraryComparison.csv",
)
SAMPLES = {
    "A": "[Hg]C(=O)c1cc2ccccc2o1",
    "B": "[Hg]C(=O)c1cc2ccccc2s1",
    "C": "[Hg]C(=O)c1cc2ccoc2cc1",
    "D": "[Hg]C(=O)c1cc2ccsc2cc1",
}
EXPECTED_PAIRS = {
    ("A", "B"): (0.2, 1.0, 0.7017543859649122, 0.72),
    ("A", "C"): (0.1509433962264151, 0.4166666666666667, 0.765625, 0.75),
    ("A", "D"): (0.10909090909090909, 0.625, 0.8181818181818181, 0.8),
}
EXPECTED_HET = {
    "A": {"n": 499, "SC_mean": 0.2127, "SC_sd": 0.0861,
          "SO_mean": 0.4565, "SO_sd": 0.1468, "SO_gt_08": 0.002, "SO_eq_1": 0.0},
    "B": {"n": 4718, "SC_mean": 0.1686, "SC_sd": 0.0911,
          "SO_mean": 0.8743, "SO_sd": 0.1259, "SO_gt_08": 0.755, "SO_eq_1": 0.3232},
}
EXPECTED_NN = {
    "ECFP6": {"SC_mean": .347, "SO_mean": .734, "SO_gt_08": .580, "SO_eq_1": .445},
    "ECFP6-RN": {"SC_mean": .346, "SO_mean": .727, "SO_gt_08": .572, "SO_eq_1": .434},
    "COAF6": {"SC_mean": .341, "SO_mean": .948, "SO_gt_08": .911, "SO_eq_1": .671},
    "POAF6": {"SC_mean": .325, "SO_mean": .905, "SO_gt_08": .817, "SO_eq_1": .578},
}

class Audit:
    def __init__(self):
        self.results = []

    def check(self, label: str, passed: bool, detail: str = "", category="check"):
        entry = {"test": label, "status": "PASS" if passed else "FAIL",
                 "detail": detail, "category": category}
        self.results.append(entry)
        print(f"{'PASS' if passed else 'FAIL'} | {label}" + (f" — {detail}" if detail else ""))
        return passed

    def note(self, label, detail):
        self.results.append({"test": label, "status": "NOTE", "detail": detail, "category": "note"})
        print(f"NOTE | {label} — {detail}")

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        summary = Counter(item["status"] for item in self.results)
        report = {"created_utc": datetime.now(timezone.utc).isoformat(),
                  "summary": dict(summary), "results": self.results}
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nAudit report: {path}")
        print("Summary:", ", ".join(f"{k}={v}" for k, v in summary.items()))
        return summary.get("FAIL", 0)


def near(a, b, tol=1e-4):
    return math.isfinite(float(a)) and abs(float(a) - b) <= tol


def load_module(repo, audit):
    sys.path.insert(0, str(repo))
    if "coaf" in sys.modules:
        del sys.modules["coaf"]
    importlib.invalidate_caches()
    try:
        import coaf
        audit.check("Import coaf.py", Path(coaf.__file__).resolve() == (repo / "coaf.py").resolve(), coaf.__file__)
        return coaf
    except Exception as exc:
        audit.check("Import coaf.py", False, repr(exc))
        return None


def check_core(coaf, audit):
    if coaf is None:
        return
    for name in ("coaf_fingerprint_from_smiles", "directed_linear_fingerprint_from_smiles",
                 "ecfp_fingerprint", "coaf_connectivity_features", "coaf_paired_orientation_features",
                 "conditional_orientational_similarity", "coaf_conditional_orientational_similarity"):
        audit.check("API: " + name, callable(getattr(coaf, name, None)))
    for (an, bn), values in EXPECTED_PAIRS.items():
        a, b = SAMPLES[an], SAMPLES[bn]
        scores = coaf.coaf_conditional_orientational_similarity(a, b)
        dc = 1.0 - coaf.tanimoto_similarity(coaf.coaf_fingerprint_from_smiles(a),
                                            coaf.coaf_fingerprint_from_smiles(b))
        de = 1.0 - coaf.tanimoto_similarity(coaf.ecfp_fingerprint(a, marker_replacement="O"),
                                            coaf.ecfp_fingerprint(b, marker_replacement="O"))
        for name, actual, expected in zip(("S_C", "S_O", "d_COAF6", "d_ECFP6"),
                                          (scores["S_C"], scores["S_orient"], dc, de), values):
            audit.check(f"Example {an}-{bn} {name}", near(actual, expected, 1e-7),
                        f"got {actual:.6f}, expected {expected:.6f}")
    for letter, smiles in SAMPLES.items():
        f = coaf.coaf_paired_orientation_features(smiles)
        independent = {v for v in coaf.coaf_connectivity_features(smiles, radius=3) if v[0] > 0}
        audit.check(f"Paired/connectivity WL agreement: {letter}", f.connectivity == independent)
        s = coaf.conditional_orientational_similarity(f, f)
        audit.check(f"Identical molecule similarity: {letter}", near(s["S_C"], 1) and near(s["S_orient"], 1))
        for method, fp in (
            ("COAF6", coaf.coaf_fingerprint_from_smiles(smiles, radius=3, n_bits=1024)),
            ("POAF6", coaf.directed_linear_fingerprint_from_smiles(smiles, max_path_length=6, n_bits=1024)),
            ("ECFP6", coaf.ecfp_fingerprint(smiles, radius=3, n_bits=1024, marker_replacement="O")),
        ):
            bitstring = coaf.fingerprint_to_bitstring(fp)
            audit.check(f"1024-bit {method}: {letter}", len(bitstring) == 1024 and set(bitstring) <= {"0","1"})
    audit.note("RDKit version", __import__("rdkit").__version__)
    # An older public API uses the signed difference S_R - S_C; it should not be confused with S_O.
    audit.note("Legacy signed orientational_similarity()", "present" if hasattr(coaf, "orientational_similarity") else "not exposed")


def load_nb(path):
    import nbformat
    return nbformat.read(str(path), as_version=4)


def inspect_notebooks(repo, audit):
    notebooks = {}
    for number, file in NAMES.items():
        path = repo / "notebooks" / file
        if not audit.check("Notebook exists: " + file, path.is_file()):
            continue
        try:
            nb = load_nb(path)
            audit.check("Notebook JSON valid: " + file, len(nb.cells) > 0,
                        f"{sum(c.cell_type == 'code' for c in nb.cells)} code cells")
            notebooks[number] = nb
            n_executed = sum(c.cell_type == "code" and c.execution_count is not None for c in nb.cells)
            audit.note("Saved outputs " + number, f"{n_executed} executed code cells")
        except Exception as exc:
            audit.check("Notebook JSON valid: " + file, False, str(exc))
    return notebooks


def check_embedded_05(notebooks, coaf, repo, audit):
    """Compare notebook 05's duplicated similarity implementation against coaf.py."""
    if "05" not in notebooks or coaf is None:
        return
    cells = [c for c in notebooks["05"].cells if c.cell_type == "code"
             and "def conditional_orientational_similarity(" in c.source
             and "def coaf_paired_orientation_features(" in c.source]
    if not cells:
        audit.note("Notebook 05 conditional implementation", "Uses shared implementation (no embedded copy found)")
        return
    audit.note("Notebook 05 conditional implementation", "Embedded copy detected; cross-checking against coaf.py")
    scope = {"__name__": "_coaf_notebook05_"}
    try:
        exec(compile(cells[0].source, "notebook05_embedded_conditional", "exec"), scope)
        for a, b in EXPECTED_PAIRS:
            first = scope["coaf_conditional_orientational_similarity"](SAMPLES[a], SAMPLES[b])
            second = coaf.coaf_conditional_orientational_similarity(SAMPLES[a], SAMPLES[b])
            ok = near(first["S_C"], second["S_C"], 1e-12) and near(first["S_orient"], second["S_orient"], 1e-12)
            audit.check(f"Notebook 05 vs coaf.py: {a}-{b}", ok, f"{first['S_C']:.6f}/{first['S_orient']:.6f}")
        path = repo / "data" / "heterocycles.csv"
        if path.is_file():
            import pandas as pd
            data = pd.read_csv(path, dtype=str).dropna(how="all")
            structures = data.SMILES_Structure.dropna().tolist()
            if len(structures) == 241:
                for i, s in enumerate(structures):
                    f1 = scope["coaf_paired_orientation_features"](s, radius=3)
                    f2 = coaf.coaf_paired_orientation_features(s, radius=3)
                    if f1.connectivity != f2.connectivity or f1.paired != f2.paired:
                        audit.check("Notebook 05 vs coaf.py: all 241 feature sets", False,
                                    f"first mismatch at molecule {i}")
                        break
                else:
                    audit.check("Notebook 05 vs coaf.py: all 241 feature sets", True)
    except Exception as exc:
        audit.check("Notebook 05 embedded implementation runnable", False, repr(exc))


def validate_06_results(workspace, audit):
    path = workspace / "results" / "heterocycle_pairwise_SC_SO.csv"
    if not audit.check("Notebook 06 pairwise results CSV produced", path.is_file(), str(path)):
        return
    import pandas as pd
    data = pd.read_csv(path)
    audit.check("Notebook 06 pairwise results fields", {"Class", "S_C", "S_orient"}.issubset(data.columns))
    if not {"Class", "S_C", "S_orient"}.issubset(data.columns):
        return
    for cls, exp in EXPECTED_HET.items():
        q = data.loc[data["Class"] == cls]
        obs = {
            "n": len(q),
            "SC_mean": q.S_C.mean(),
            "SC_sd": q.S_C.std(),
            "SO_mean": q.S_orient.mean(),
            "SO_sd": q.S_orient.std(),
            "SO_gt_08": (q.S_orient > .8).mean(),
            "SO_eq_1": (q.S_orient.sub(1).abs() < 1e-8).mean(),
        }
        for k, expected in exp.items():
            tolerance = 0 if k == "n" else .001
            audit.check(f"Notebook 06 Class {cls} {k}", abs(obs[k] - expected) <= tolerance,
                        f"{obs[k]:.5f} vs {expected:.5f}")


def validate_05_results(workspace, audit):
    path = workspace / "results" / "unrestricted_nn_SC_SO_r3" / "all_top5_neighbors_SC_SO.csv"
    if not audit.check("Notebook 05 nearest neighbors CSV produced", path.is_file(), str(path)):
        return
    import numpy as np
    import pandas as pd
    data = pd.read_csv(path)
    audit.check("Notebook 05 output columns", {"method", "query_index", "neighbor_index", "S_C", "S_O"}.issubset(data.columns))
    if not {"method", "query_index", "neighbor_index", "S_C", "S_O"}.issubset(data.columns):
        return
    audit.check("Notebook 05 n selected rows", len(data) == 241 * 5 * 4, str(len(data)))
    audit.check("Notebook 05 self-exclusion", not (data.query_index == data.neighbor_index).any())
    audit.check("Notebook 05 exactly 5 per query", data.groupby(["method", "query_index"]).size().eq(5).all())
    for method, exp in EXPECTED_NN.items():
        q = data.loc[data.method == method]
        obs = {"SC_mean": q.S_C.mean(), "SO_mean": q.S_O.mean(),
               "SO_gt_08": (q.S_O.dropna() > .8).mean(),
               "SO_eq_1": np.isclose(q.S_O.dropna(), 1.).mean()}
        audit.check(f"Notebook 05 {method} n queries", q.query_index.nunique() == 241)
        for k, expected in exp.items():
            audit.check(f"Notebook 05 {method} {k}", near(obs[k], expected, .006),
                        f"{obs[k]:.5f} vs {expected:.5f}")


def execute_notebooks(repo, selection, outdir, timeout, audit):
    import nbformat
    from nbclient import NotebookClient
    workspace = outdir / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)
    for name in ("coaf.py", "requirements.txt"):
        src = repo / name
        if src.exists():
            shutil.copy2(src, workspace / name)
    for folder in ("data", "validation", "notebooks"):
        if (repo / folder).is_dir():
            shutil.copytree(repo / folder, workspace / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints"))
    (outdir / "executed_notebooks").mkdir(parents=True, exist_ok=True)
    for number in selection:
        name = NAMES[number]
        source = workspace / "notebooks" / name
        if not source.is_file():
            audit.check("Execute notebook " + number, False, "not found")
            continue
        print(f"\nEXECUTING notebook {number}: {name} in isolated workspace")
        nb = nbformat.read(str(source), as_version=4)
        client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                                resources={"metadata": {"path": str(workspace)}},
                                allow_errors=False)
        error = None
        try:
            client.execute()
        except Exception as exc:
            error = exc
        saved = outdir / "executed_notebooks" / name
        nbformat.write(nb, str(saved))
        audit.check("Execute notebook " + number, error is None,
                    "success" if error is None else repr(error))
        if error is None and number == "05":
            validate_05_results(workspace, audit)
        if error is None and number == "06":
            validate_06_results(workspace, audit)
    return workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Path to downloaded GitHub repository")
    parser.add_argument("--core-only", action="store_true", help="Test only coaf.py, without requiring datasets or notebooks")
    parser.add_argument("--execute", action="store_true", help="Execute notebooks in a separate workspace; may be slow")
    parser.add_argument("--notebooks", nargs="+", choices=sorted(NAMES), default=list(NAMES),
                        help="Notebook numbers to execute (default: all six)")
    parser.add_argument("--timeout", type=int, default=3600, help="Seconds per notebook code cell")
    parser.add_argument("--outdir", type=Path, default=Path(".reproducibility_audit"),
                        help="Output/workspace directory, relative to repo by default")
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    outdir = (repo / args.outdir).resolve()
    audit = Audit()
    audit.note("Repository", str(repo))
    for rel in ("coaf.py", *["data/" + n for n in DATA_NAMES]):
        source = repo / rel
        if source.is_file():
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            audit.note("SHA256 " + rel, digest)
    required_files = ("coaf.py",) if args.core_only else ("coaf.py", "requirements.txt")
    for f in required_files:
        audit.check("Required source file: " + f, (repo / f).is_file())
    if not args.core_only:
        for f in DATA_NAMES:
            audit.check("Dataset exists: " + f, (repo / "data" / f).is_file())
    core = load_module(repo, audit)
    try:
        if core is not None:
            check_core(core, audit)
        if not args.core_only:
            try:
                import validation
                audit.check("Import validation package", True)
            except Exception as exc:
                audit.check("Import validation package", False, repr(exc))
            notebooks = inspect_notebooks(repo, audit)
            check_embedded_05(notebooks, core, repo, audit)
            if args.execute:
                execute_notebooks(repo, args.notebooks, outdir, args.timeout, audit)
            else:
                audit.note("Notebook execution", "not attempted; add --execute to run in isolated workspace")
    except Exception as exc:
        audit.check("Unexpected exception", False, traceback.format_exc())
    failures = audit.save(outdir / "reproducibility_report.json")
    raise SystemExit(1 if failures else 0)

if __name__ == "__main__":
    main()
