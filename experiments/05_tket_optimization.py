"""
05_tket_optimization.py - TKET post-processing optimization

Tests:
1. TKET FullPeepholeOptimise on original circuits
2. Pipeline: PyZX full_reduce → extract → TKET cleanup
3. TKET SquashTK1 + CliffordSimp
"""

from pytket import Circuit as TketCircuit
from pytket.qasm import circuit_from_qasm, circuit_to_qasm_str
from pytket.passes import (
    FullPeepholeOptimise,
    CliffordSimp,
    RemoveRedundancies,
    SquashTK1,
    SequencePass,
    KAKDecomposition,
)
import time
import os

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}


def get_circuit_stats(circ):
    """Get stats from a TKET circuit."""
    ops = circ.n_gates_of_type
    n_1q = circ.n_1qb_gates()
    n_2q = circ.n_2qb_gates()
    depth = circ.depth()
    return {
        "total": circ.n_gates,
        "1q": n_1q,
        "2q": n_2q,
        "depth": depth,
    }


def run_tket_experiments(name, filepath):
    """Run TKET optimization experiments on a circuit."""
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"{'='*70}")

    circ = circuit_from_qasm(filepath, maxwidth=64)
    stats_orig = get_circuit_stats(circ)
    print(f"Original: {stats_orig['total']} gates, 1Q: {stats_orig['1q']}, 2Q: {stats_orig['2q']}, depth: {stats_orig['depth']}")

    results = {"original": stats_orig}

    # --- Experiment 1: FullPeepholeOptimise ---
    print(f"\n--- FullPeepholeOptimise ---")
    circ1 = circuit_from_qasm(filepath, maxwidth=64)
    start = time.time()
    try:
        FullPeepholeOptimise().apply(circ1)
        t = time.time() - start
        stats1 = get_circuit_stats(circ1)
        print(f"  Time: {t:.2f}s")
        print(f"  Result: {stats1['total']} gates, 1Q: {stats1['1q']}, 2Q: {stats1['2q']}, depth: {stats1['depth']}")
        results["full_peephole"] = stats1
    except Exception as e:
        print(f"  ERROR: {e}")

    # --- Experiment 2: CliffordSimp ---
    print(f"\n--- CliffordSimp ---")
    circ2 = circuit_from_qasm(filepath, maxwidth=64)
    start = time.time()
    try:
        CliffordSimp().apply(circ2)
        t = time.time() - start
        stats2 = get_circuit_stats(circ2)
        print(f"  Time: {t:.2f}s")
        print(f"  Result: {stats2['total']} gates, 1Q: {stats2['1q']}, 2Q: {stats2['2q']}, depth: {stats2['depth']}")
        results["clifford_simp"] = stats2
    except Exception as e:
        print(f"  ERROR: {e}")

    # --- Experiment 3: Combined pipeline ---
    print(f"\n--- RemoveRedundancies + SquashTK1 + CliffordSimp ---")
    circ3 = circuit_from_qasm(filepath, maxwidth=64)
    start = time.time()
    try:
        pipeline = SequencePass([
            RemoveRedundancies(),
            SquashTK1(),
            CliffordSimp(),
            RemoveRedundancies(),
            SquashTK1(),
        ])
        pipeline.apply(circ3)
        t = time.time() - start
        stats3 = get_circuit_stats(circ3)
        print(f"  Time: {t:.2f}s")
        print(f"  Result: {stats3['total']} gates, 1Q: {stats3['1q']}, 2Q: {stats3['2q']}, depth: {stats3['depth']}")
        results["combined_pipeline"] = stats3
    except Exception as e:
        print(f"  ERROR: {e}")

    # --- Experiment 4: KAK Decomposition ---
    print(f"\n--- KAKDecomposition ---")
    circ4 = circuit_from_qasm(filepath, maxwidth=64)
    start = time.time()
    try:
        KAKDecomposition().apply(circ4)
        t = time.time() - start
        stats4 = get_circuit_stats(circ4)
        print(f"  Time: {t:.2f}s")
        print(f"  Result: {stats4['total']} gates, 1Q: {stats4['1q']}, 2Q: {stats4['2q']}, depth: {stats4['depth']}")
        results["kak"] = stats4
    except Exception as e:
        print(f"  ERROR: {e}")

    return results


def main():
    print("=" * 70)
    print("  TKET OPTIMIZATION EXPERIMENTS")
    print("=" * 70)

    all_results = {}
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue
        all_results[name] = run_tket_experiments(name, filepath)

    # Summary
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY: TKET Optimization Results")
    print(f"{'='*70}")
    print(f"{'Circuit':<22} {'Method':<30} {'Total':>7} {'2Q':>7} {'Depth':>7}")
    print("-" * 76)
    for name, results in all_results.items():
        for method, stats in results.items():
            print(f"{name:<22} {method:<30} {stats['total']:>7} {stats['2q']:>7} {stats['depth']:>7}")
        print()


if __name__ == "__main__":
    main()
