"""
04_tcount_pauli_analysis.py - T-count and Pauli-path branching analysis

Analyzes:
1. Non-Clifford gate content when decomposed to Clifford+T
2. T-count estimation
3. Pauli-path branching factor estimation
4. T-gate distribution analysis (where in the circuit are non-Clifford gates?)
5. Strategies for T-gate minimization/delay
"""

import pyzx as zx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.compiler import transpile
import os
import math

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")
CIRCUITS = {
    "P6_low_hill": "P6_low_hill.qasm",
    "P9_grand_summit": "P9_grand_summit.qasm",
    "P10_eternal_mountain": "P10_eternal_mountain.qasm",
}


def is_clifford_angle(theta, tol=1e-6):
    """Check if angle is a Clifford angle (multiple of pi/2)."""
    # Clifford angles: 0, pi/2, pi, 3pi/2 (mod 2pi)
    normalized = theta % (2 * math.pi)
    clifford_angles = [0, math.pi / 2, math.pi, 3 * math.pi / 2]
    return any(abs(normalized - a) < tol or abs(normalized - a - 2 * math.pi) < tol for a in clifford_angles)


def is_t_angle(theta, tol=1e-6):
    """Check if angle is a T-gate angle (multiple of pi/4 but not pi/2)."""
    normalized = theta % (2 * math.pi)
    t_angles = [math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4]
    return any(abs(normalized - a) < tol for a in t_angles)


def analyze_rotation_angles(name, filepath):
    """Analyze the rotation angles in a circuit, classify Clifford vs non-Clifford."""
    print(f"\n{'='*70}")
    print(f"  {name} — Rotation Angle Analysis")
    print(f"{'='*70}")

    qc = QuantumCircuit.from_qasm_file(filepath)

    # Collect all rotation angles
    angles = []
    clifford_count = 0
    t_count = 0
    non_clifford_count = 0
    gate_analysis = []

    for instruction in qc.data:
        gate = instruction.operation
        params = gate.params
        if params:
            for p in params:
                angles.append(float(p))
                if is_clifford_angle(float(p)):
                    clifford_count += 1
                elif is_t_angle(float(p)):
                    t_count += 1
                else:
                    non_clifford_count += 1

    print(f"\nTotal rotation parameters: {len(angles)}")
    print(f"  Clifford angles (k*π/2): {clifford_count} ({clifford_count/max(len(angles),1)*100:.1f}%)")
    print(f"  T-gate angles (k*π/4):   {t_count} ({t_count/max(len(angles),1)*100:.1f}%)")
    print(f"  Non-Clifford angles:     {non_clifford_count} ({non_clifford_count/max(len(angles),1)*100:.1f}%)")

    return {
        "total_params": len(angles),
        "clifford": clifford_count,
        "t_angles": t_count,
        "non_clifford": non_clifford_count,
        "angles": angles,
    }


def analyze_pyzx_tcount(name, filepath):
    """Use PyZX to estimate T-count after Clifford+T decomposition."""
    print(f"\n--- PyZX T-count Analysis for {name} ---")

    circ = zx.Circuit.load(filepath)
    print(f"Original PyZX gates: {len(circ.gates)}, 2q: {circ.twoqubitcount()}")

    # Try full_reduce which is designed for T-count minimization
    g = circ.to_graph()
    zx.full_reduce(g)
    print(f"After full_reduce: {g.num_vertices()} vertices, {g.num_edges()} edges")

    # Count T-like phases (non-Clifford phases in the ZX graph)
    t_phases = 0
    non_clifford_phases = 0
    total_phases = 0
    for v in g.vertices():
        phase = g.phase(v)
        if phase != 0:
            total_phases += 1
            # In ZX, phases are stored as fractions of pi
            # Clifford phases: 0, 1/2, 1, 3/2 (in units of pi)
            # T phases: 1/4, 3/4, 5/4, 7/4
            phase_float = float(phase)
            if phase_float % 0.5 == 0:
                pass  # Clifford
            elif phase_float % 0.25 == 0:
                t_phases += 1
            else:
                non_clifford_phases += 1

    print(f"After full_reduce:")
    print(f"  Total phases: {total_phases}")
    print(f"  T-like phases: {t_phases}")
    print(f"  Other non-Clifford: {non_clifford_phases}")

    return {
        "t_phases_after_reduce": t_phases,
        "non_clifford_after_reduce": non_clifford_phases,
        "total_phases": total_phases,
    }


def estimate_pauli_path_cost(non_clifford_count):
    """Estimate Pauli-path simulation cost."""
    # Each non-Clifford gate causes branching in Pauli propagation
    # Cost ~ 2^(alpha * t) where alpha depends on the method
    # For exact: alpha = 1 (each T doubles paths)
    # For approximate: alpha ~ 0.228 (Bravyi & Gosset stabilizer rank)
    print(f"\n--- Pauli-Path Cost Estimation ---")
    print(f"Non-Clifford gates: {non_clifford_count}")
    print(f"  Exact Pauli propagation:  2^{non_clifford_count} = {2**min(non_clifford_count, 40):.2e} paths" if non_clifford_count <= 40 else f"  Exact: 2^{non_clifford_count} paths (astronomically large)")
    print(f"  Stabilizer rank (α=0.228): 2^{0.228*non_clifford_count:.0f} ≈ {2**(0.228*min(non_clifford_count,100)):.2e}")
    print(f"  Stabilizer rank (α=0.396): 2^{0.396*non_clifford_count:.0f} ≈ {2**(0.396*min(non_clifford_count,100)):.2e}")


def analyze_tgate_distribution(name, filepath):
    """Analyze where in the circuit non-Clifford gates appear (early vs late)."""
    print(f"\n--- T-gate Distribution for {name} ---")

    qc = QuantumCircuit.from_qasm_file(filepath)
    total_ops = len(qc.data)

    # Divide circuit into 4 quarters
    quarter = total_ops // 4
    quarter_non_cliff = [0, 0, 0, 0]

    for i, instruction in enumerate(qc.data):
        gate = instruction.operation
        params = gate.params
        has_non_clifford = False
        if params:
            for p in params:
                if not is_clifford_angle(float(p)):
                    has_non_clifford = True
        if has_non_clifford:
            q = min(i // max(quarter, 1), 3)
            quarter_non_cliff[q] += 1

    total_nc = sum(quarter_non_cliff)
    print(f"Non-Clifford gate distribution across circuit quarters:")
    labels = ["Q1 (start)", "Q2", "Q3", "Q4 (end)"]
    for i, (label, count) in enumerate(zip(labels, quarter_non_cliff)):
        pct = count / max(total_nc, 1) * 100
        bar = "█" * int(pct / 2)
        print(f"  {label:12s}: {count:5d} ({pct:5.1f}%) {bar}")

    return quarter_non_cliff


def brainstorm_pauli_strategies():
    """Print brainstorming analysis for Pauli-path optimization."""
    print(f"\n\n{'='*70}")
    print(f"  BRAINSTORM: T-Gate Reduction for Pauli Propagation")
    print(f"{'='*70}")

    strategies = [
        ("1. ZX full_reduce T-count minimization",
         "Use PyZX full_reduce which is specifically designed to minimize T-count.\n"
         "   This fuses phase gadgets sharing same parity — if phases sum to Clifford, T is removed.\n"
         "   Risk: Increases CNOT count, but this doesn't affect Pauli path branching."),

        ("2. Phase merging via teleport_reduce",
         "teleport_reduce pushes phases through Clifford network.\n"
         "   Two Rz(α) and Rz(β) separated by Cliffords can merge to Rz(α+β).\n"
         "   If α+β becomes Clifford, one non-Clifford gate is eliminated."),

        ("3. T-gate delay (push to circuit end)",
         "For Pauli propagation, we propagate Pauli strings forward through the circuit.\n"
         "   Non-Clifford gates cause branching. If we can push them to the end,\n"
         "   more of the circuit is Clifford (free propagation) before branching occurs.\n"
         "   Gate commutation rules: Rz commutes through CZ if on the same qubit.\n"
         "   NOTE: This changes WHERE branching happens, not the total branching."),

        ("4. Approximate decomposition (drop small non-Clifford rotations)",
         "If a rotation angle θ is close to a Clifford angle, approximate it:\n"
         "   Rz(π/2 + ε) ≈ S gate (Clifford, zero branching) for small ε.\n"
         "   This trades fidelity for reduced Pauli-path cost.\n"
         "   For peaked circuits, small amplitude errors may not affect the peak."),

        ("5. Clifford frame optimization",
         "Choose Clifford decomposition to minimize the non-Clifford residual.\n"
         "   U3(θ,φ,λ) = Rz(λ)·Ry(θ)·Rz(φ) — already decomposed into rotations.\n"
         "   If any of λ, θ, φ are near-Clifford, snap them to Clifford values."),

        ("6. Pauli-path truncation for peaked circuits",
         "For peaked outputs, low-weight Pauli paths contribute negligibly.\n"
         "   Prune paths whose accumulated weight falls below a threshold.\n"
         "   Cost becomes O(paths_above_threshold) instead of O(2^t).\n"
         "   This exploits peaked structure specifically."),

        ("7. Gate synthesis with fewer T-gates",
         "Use optimal T-count decomposition algorithms (e.g., Ross-Selinger, Gridsynth)\n"
         "   to decompose each Rz(θ) with minimal T-count at given precision.\n"
         "   Combined with ZX T-count reduction, this minimizes total branching."),

        ("8. Stabilizer rank decomposition",
         "Instead of Pauli paths, use stabilizer decomposition of the magic state.\n"
         "   Cost scales as 2^{0.228t} instead of 2^t (Bravyi-Gosset).\n"
         "   Can be combined with ZX T-count reduction."),
    ]

    for title, desc in strategies:
        print(f"\n{title}")
        for line in desc.split("\n"):
            print(f"   {line}")


def main():
    print("=" * 70)
    print("  T-COUNT AND PAULI-PATH ANALYSIS")
    print("=" * 70)

    all_results = {}
    for name, filename in CIRCUITS.items():
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue

        rotation_info = analyze_rotation_angles(name, filepath)
        pyzx_info = analyze_pyzx_tcount(name, filepath)
        distribution = analyze_tgate_distribution(name, filepath)

        estimate_pauli_path_cost(rotation_info["non_clifford"])

        all_results[name] = {
            "rotation": rotation_info,
            "pyzx": pyzx_info,
            "distribution": distribution,
        }

    brainstorm_pauli_strategies()

    # Summary
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY: Non-Clifford Content")
    print(f"{'='*70}")
    print(f"{'Circuit':<22} {'Total Params':>12} {'Clifford':>10} {'Non-Cliff':>10} {'% NC':>8}")
    print("-" * 66)
    for name, data in all_results.items():
        r = data["rotation"]
        nc_pct = r["non_clifford"] / max(r["total_params"], 1) * 100
        print(f"{name:<22} {r['total_params']:>12} {r['clifford']:>10} {r['non_clifford']:>10} {nc_pct:>7.1f}%")


if __name__ == "__main__":
    main()
