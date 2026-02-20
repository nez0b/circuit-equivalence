"""
02_pyzx_optimization.py - Test PyZX optimization strategies

Tests the following strategies on peaked circuits:
1. teleport_reduce — preserves circuit structure, recommended for TN pipeline
2. full_reduce — aggressive, reduces T-count but inflates CNOTs
3. clifford_simp — Clifford-only simplification
4. interior_clifford_simp — less aggressive variant

Compares: gate counts, vertex reduction, extracted circuit quality
"""

import pyzx as zx
import time
import copy
import os

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}


def get_graph_stats(g):
    """Get basic stats from a ZX graph."""
    return {
        "vertices": g.num_vertices(),
        "edges": g.num_edges(),
    }


def try_extract(g, name, strategy_name):
    """Try to extract a circuit from a ZX graph."""
    try:
        g_copy = g.copy()
        circ = zx.extract_circuit(g_copy)
        circ_opt = circ.to_basic_gates()
        gate_types = {}
        for gate in circ_opt.gates:
            gtype = type(gate).__name__
            gate_types[gtype] = gate_types.get(gtype, 0) + 1

        return {
            "gates": len(circ_opt.gates),
            "2q_gates": circ_opt.twoqubitcount(),
            "gate_types": gate_types,
            "success": True,
        }
    except Exception as e:
        return {
            "error": str(e),
            "success": False,
        }


def run_strategy(circ, strategy_name, strategy_fn):
    """Run a PyZX strategy and return results."""
    g = circ.to_graph()
    stats_before = get_graph_stats(g)

    start = time.time()
    try:
        strategy_fn(g)
        elapsed = time.time() - start
        stats_after = get_graph_stats(g)

        vert_reduction = 1 - stats_after["vertices"] / max(stats_before["vertices"], 1)

        result = {
            "strategy": strategy_name,
            "time_s": round(elapsed, 3),
            "before": stats_before,
            "after": stats_after,
            "vertex_reduction": f"{vert_reduction:.1%}",
        }

        # Try extraction
        ext = try_extract(g, "", strategy_name)
        result["extraction"] = ext

        return result
    except Exception as e:
        return {
            "strategy": strategy_name,
            "error": str(e),
        }


def main():
    strategies = {
        "teleport_reduce": lambda g: zx.teleport_reduce(g),
        "full_reduce": lambda g: zx.full_reduce(g),
        "clifford_simp": lambda g: zx.simplify.clifford_simp(g),
        "interior_clifford_simp": lambda g: zx.simplify.interior_clifford_simp(g),
        "pivot_simp": lambda g: zx.simplify.pivot_simp(g),
    }

    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue

        print(f"\n{'='*70}")
        print(f"  {name}")
        print(f"{'='*70}")

        circ = zx.Circuit.load(filepath)
        g_orig = circ.to_graph()
        print(f"Original: {g_orig.num_vertices()} vertices, {g_orig.num_edges()} edges, {len(circ.gates)} gates, {circ.twoqubitcount()} 2q-gates")

        for strategy_name, strategy_fn in strategies.items():
            print(f"\n--- {strategy_name} ---")
            result = run_strategy(circ, strategy_name, strategy_fn)

            if "error" in result and "before" not in result:
                print(f"  ERROR: {result['error']}")
                continue

            print(f"  Time: {result['time_s']}s")
            print(f"  Vertices: {result['before']['vertices']} → {result['after']['vertices']} ({result['vertex_reduction']})")
            print(f"  Edges: {result['before']['edges']} → {result['after']['edges']}")

            ext = result.get("extraction", {})
            if ext.get("success"):
                print(f"  Extracted gates: {ext['gates']} (2q: {ext['2q_gates']})")
                print(f"  Gate types: {ext['gate_types']}")
            elif "error" in ext:
                print(f"  Extraction FAILED: {ext['error']}")

    # Summary comparison table
    print(f"\n\n{'='*70}")
    print(f"  COMPARISON SUMMARY")
    print(f"{'='*70}")
    print(f"{'Circuit':<20} {'Strategy':<25} {'Verts':<15} {'Extracted 2Q':>12} {'Time':>8}")
    print("-" * 82)

    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            continue

        circ = zx.Circuit.load(filepath)
        for strategy_name, strategy_fn in strategies.items():
            result = run_strategy(circ, strategy_name, strategy_fn)
            if "error" in result and "before" not in result:
                print(f"{name:<20} {strategy_name:<25} {'ERROR':<15} {'N/A':>12} {'N/A':>8}")
                continue

            verts = f"{result['before']['vertices']}→{result['after']['vertices']}"
            ext = result.get("extraction", {})
            ext_2q = str(ext.get("2q_gates", "FAIL")) if ext.get("success") else "FAIL"
            t = f"{result['time_s']:.2f}s"
            print(f"{name:<20} {strategy_name:<25} {verts:<15} {ext_2q:>12} {t:>8}")


if __name__ == "__main__":
    main()
