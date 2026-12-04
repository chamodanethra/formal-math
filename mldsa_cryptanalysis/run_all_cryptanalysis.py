"""
Unified runner executing all ML-DSA (FIPS 204) cryptanalysis modules and saving results/summary.json.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))

import mldsa_core
s01 = importlib.import_module("01_lattice_security_estimator")
s02 = importlib.import_module("02_honest_signature_t0_and_bias_audit")
s03 = importlib.import_module("03_algebraic_and_subfield_attacks")
s04 = importlib.import_module("04_implementation_invariants_and_fragility")
s05 = importlib.import_module("05_migration_risk_and_hybrid_analysis")


def main() -> None:
    t_start = time.perf_counter()

    print("[0/5] Running mldsa_core FIPS 204 self-test...", flush=True)
    t0 = time.perf_counter()
    core_res = mldsa_core.run_self_test()
    core_res["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    print("[1/5] Running 01_lattice_security_estimator...", flush=True)
    t0 = time.perf_counter()
    res1 = s01.run()
    res1["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    print("[2/5] Running 02_honest_signature_t0_and_bias_audit...", flush=True)
    res2 = s02.run()

    print("[3/5] Running 03_algebraic_and_subfield_attacks...", flush=True)
    res3 = s03.run()

    print("[4/5] Running 04_implementation_invariants_and_fragility...", flush=True)
    res4 = s04.run()

    print("[5/5] Running 05_migration_risk_and_hybrid_analysis...", flush=True)
    t0 = time.perf_counter()
    res5 = s05.run(res1, res2, res3, res4)
    res5["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    total_sec = round(time.perf_counter() - t_start, 3)
    summary = {
        "status": "ALL_PASSED",
        "total_elapsed_sec": total_sec,
        "modules": {
            "mldsa_core_self_test": core_res,
            "script_01_lattice_security_estimator": res1,
            "script_02_honest_signature_t0_and_bias_audit": res2,
            "script_03_algebraic_and_subfield_attacks": res3,
            "script_04_implementation_invariants_and_fragility": res4,
            "script_05_migration_risk_and_hybrid_analysis": res5,
        },
    }

    out_dir = os.path.join(BASE_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"ALL_PASSED in {total_sec}s -> {out_path}")


if __name__ == "__main__":
    main()
