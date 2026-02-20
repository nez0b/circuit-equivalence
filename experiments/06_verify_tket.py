"""
06_verify_tket.py - Verify TKET FullPeepholeOptimise results

The P9 and P10 circuits both reduced to exactly 224 gates, 56 2Q gates.
This is suspicious — verify by inspecting the output directly.
"""

from pytket import Circuit as TketCircuit
from pytket.qasm import circuit_from_qasm
from pytket.passes import FullPeepholeOptimise
import os

CIRCUIT_DIR = os.path.join(os.path.dirname(__file__), "..")


def verify_circuit(name, filepath):
    print(f"\n{'='*70}")
    print(f"  Verifying {name}")
    print(f"{'='*70}")

    circ = circuit_from_qasm(filepath, maxwidth=64)
    n_qubits = circ.n_qubits
    print(f"Original: {circ.n_gates} gates, 1Q: {circ.n_1qb_gates()}, 2Q: {circ.n_2qb_gates()}, qubits: {n_qubits}")

    # Check: 224 = 4 * 56 = 4 gates per qubit
    # 56 2Q gates = 1 per qubit
    # This looks like each qubit gets: 1Q, 2Q, 1Q, 1Q or similar
    print(f"  224 / {n_qubits} qubits = {224/n_qubits:.1f} gates/qubit")
    print(f"  56 / {n_qubits} qubits = {56/n_qubits:.1f} 2Q-gates/qubit")

    # Apply FullPeepholeOptimise
    circ_opt = circuit_from_qasm(filepath, maxwidth=64)
    FullPeepholeOptimise().apply(circ_opt)
    print(f"\nAfter FullPeepholeOptimise: {circ_opt.n_gates} gates, 1Q: {circ_opt.n_1qb_gates()}, 2Q: {circ_opt.n_2qb_gates()}")
    print(f"Depth: {circ_opt.depth()}")

    # Count gate types
    gate_counts = {}
    for cmd in circ_opt:
        gate_name = cmd.op.type.name
        gate_counts[gate_name] = gate_counts.get(gate_name, 0) + 1
    print(f"Gate type breakdown: {gate_counts}")

    # Print first 30 commands
    print(f"\nFirst 30 commands:")
    for i, cmd in enumerate(circ_opt):
        if i >= 30:
            print(f"  ... ({circ_opt.n_gates - 30} more)")
            break
        qubits = [q.index[0] for q in cmd.qubits]
        params = cmd.op.params
        print(f"  {cmd.op.type.name:10s} q{qubits} params={params}")

    # Print last 10 commands
    cmds = list(circ_opt)
    print(f"\nLast 10 commands:")
    for cmd in cmds[-10:]:
        qubits = [q.index[0] for q in cmd.qubits]
        params = cmd.op.params
        print(f"  {cmd.op.type.name:10s} q{qubits} params={params}")


def main():
    for name, filename in [
        ("P9_grand_summit", "P9_grand_summit.qasm"),
        ("P10_eternal_mountain", "P10_eternal_mountain.qasm"),
    ]:
        filepath = os.path.join(CIRCUIT_DIR, filename)
        if os.path.exists(filepath):
            verify_circuit(name, filepath)


if __name__ == "__main__":
    main()
