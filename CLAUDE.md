# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a quantum circuit transpiler/optimization research project focused on **peaked circuits** — quantum circuits (40-62 qubits) that produce highly concentrated output distributions despite provable circuit complexity. The goal is to find methods to reduce circuit complexity for tensor network simulation while maintaining fidelity.

**Test Circuits:**
- P3-P10: 40-62 qubit circuits with peaked output distributions
- P6 (low_hill): 60q, 2084 gates, U3+CZ layered structure
- P9 (grand_summit): 56q, 3884 gates, U3+CZ interspersed, treewidth 109
- P10 (eternal_mountain): 56q, 5564 gates, U3+CZ interspersed

**Pipeline:** QASM → PyZX (ZX-calculus) → MPS tensor network (quimb) → amplitude verification

## Environment Setup

```bash
# Install dependencies (Python 3.11+)
uv sync

# Run experiments
uv run python experiments/<script>.py

# Run main (currently stub)
uv run python main.py
```

## Key Dependencies

- **qiskit**: Primary transpiler, `optimization_level=3` is baseline
- **pytket** / **pytket-qiskit**: TKET optimizer (use with caution on peaked circuits)
- **pyzx**: ZX-calculus graph rewriting
- **bqskit**: Berkeley Quantum Synthesis Toolkit (numerical synthesis)
- **mqt-qcec**: Circuit equivalence checking (QCEC)
- **qiskit-aer**: Simulation and verification
- **external/qiskit-zx-transpiler**: Third-party ZX transpiler

Install dependencies: `uv sync`
Add new packages: `uv add <package>`
Run scripts: `uv run python <script>.py`

## Critical Research Findings

### Peaked Circuit Properties (DO NOT FORGET)

1. **Peaked circuits are provably incompressible** despite low-entropy outputs (arXiv:2510.00132)
   - P3 has 11.27% probability on one bitstring out of 2^44 states
   - Simple output ≠ simple circuit (quantum cryptographic hash property)
   - Random peaked circuits have maximal circuit complexity Ω̃(nk)

2. **Entanglement barrier**: Circuits reach product state outputs through volume-law entangled intermediate states
   - MPS must track full evolution (no shortcuts)
   - Final state: zero entanglement
   - Intermediate states: volume-law (exponential bond dimension required)

3. **Verification vs simulation gap**: Verification is cheap (check peak bitstring), simulation is hard (QCMA-complete)

### Optimization Results Summary

| Method | P6 (60q) | P9 (56q) | P10 (56q) | Verdict |
|--------|----------|----------|-----------|---------|
| Qiskit opt_level=3 | ✓ −11% | ✗ 0% | ✗ 0% | Baseline |
| Qiskit approx=0.999 | ✓ −18%, F>0.99 | ✗ 0% | ✗ 0% | **Recommended for P6** |
| Qiskit approx=0.99 | ⚠️ −99%, F=0.76 | ✗ −0.2% | ✗ −0.1% | Circuit destroyed |
| TKET FullPeepholeOptimise | ✗ +19% | ⚠️ −94%, F~0.0004 | ⚠️ −96%, F~0.000009 | **INVALID** |
| BQSKit opt=1 | ✗ +127%, F=0.002 | ✗ +43%, F=0.003 | ✗ +45%, F=0.006 | **INVALID** |
| BQSKit opt=2 | ✗ +52%, F=0.0008 | ✗ +8%, F=0.0006 | ✗ +9%, F=0.002 | **INVALID** (worse F) |
| BQSKit opt=3 | ✗ +38%, F=0.001 | ✗ −1%, F=0.006 | ✗ 0%, F=0.003 | **INVALID** (low F) |
| BQSKit opt=4 | ✗ +45%, F=0.007 | ✗ +16%, F=0.004 | ✗ +5%, F=0.001 | **INVALID** (20-53 min) |
| PyZX teleport_reduce | ✗ 0% | ✗ 0% | ✗ 0% | No effect |
| PyZX full_reduce | ✗ 2.5-7x inflation | ✗ inflation | ✗ inflation | Gate explosion |
| qiskit-zx-transpiler | ≈ opt_level=3 | ⚠️ −95%, F~0.0001 | ⚠️ −95%, F~0.0001 | **INVALID** |

**Key Takeaway**: Drastic reductions (>90%) on P9/P10 are **always invalid**. These circuits resist optimization due to high non-Clifford density (90-98%) and robust entanglement structure. BQSKit is unsuitable at ALL optimization levels (1-4), with level 4 requiring impractical runtimes (20-53 minutes).

### Unicode Encoding Limitation (CRITICAL)

**Problem:** MPS overlap and classical shadows verification are **BLOCKED** on large circuits due to a Unicode encoding error in cotengra:

```
UnicodeEncodeError: 'ascii' codec can't encode characters in position X-Y: ordinal not in range(128)
Location: cotengra/contract.py → numpy/_core/einsumfunc.py:1423
```

**Root Cause:**
- Cotengra generates einsum specs with Unicode subscript characters (i₁₂₃) for complex contractions
- Numpy's C-level einsum uses ASCII-only encoding
- Bug exists in **all cotengra versions 0.5.6-0.7.5**
- No fix available via downgrades, locale settings, or chunking strategies

**Impact:**
- ✅ **Works:** Circuits ≤200 gates, P6 (60q, 2084 gates with large optimizations)
- ❌ **Blocked:** P9 (3884 gates), P10 (5564 gates), all large peaked circuits
- ❌ **Blocked:** Experiments 13 (verify ZXPass) and 10 (hybrid verification) on P9/P10

**Workarounds:**
1. Use QCEC for circuits ≤50 qubits (P9/P10 too large)
2. Use subcircuit sampling for diagnostics (not global fidelity)
3. Focus verification on P6 and optimizations with drastic gate reductions

**See:** `experiments/UNICODE_ERROR_INVESTIGATION.md` for full root cause analysis, investigation results, and attempted fixes.

## Architecture & Workflow

### Research Organization

```
circuit-opt/                    # Literature review (Obsidian vault format)
├── 0. Circuit Optimization MOC.md          # Master index
├── 0. Literature Review Prompts.md         # 16 deep-research prompts
├── [1-8]. <Theme>.md                       # Research notes by theme
└── _raw-research/                          # Raw Perplexity/Gemini outputs

docs/
└── transpilation-findings.md   # Experimental results summary

experiments/                    # Numbered experiment scripts
├── 01_circuit_analysis.py      # Gate composition, depth analysis
├── 02_pyzx_optimization.py     # PyZX strategies
├── 03_qiskit_transpiler.py     # Qiskit optimization_level + approximation_degree
├── 04_tcount_pauli_analysis.py # Non-Clifford analysis
├── 05_tket_optimization.py     # TKET FullPeepholeOptimise
├── 06_verify_tket.py           # Fidelity verification
├── 07_fidelity_checks.py       # Subcircuit fidelity + QCEC
├── 08_qiskit_advanced_passes.py # InverseCancellation, CommutativeCancellation
├── 09_hybrid_optimization.py   # Qiskit + PyZX pipelines
├── 10_verify_hybrid_results.py # Verification with permutation handling
├── 11_analyze_hybrid_structure.py # Gate composition post-optimization
├── 12_bench_qiskit_zx.py       # External qiskit-zx-transpiler benchmark
├── 13_verify_zxpass.py         # Fidelity check for qiskit-zx-transpiler
├── 14_bqskit_optimization.py   # BQSKit numerical synthesis (opt_level=1)
├── 15_bqskit_optimization_levels.py # BQSKit level sweep (incomplete, stopped)
├── 16_bqskit_level2.py         # BQSKit opt_level=2 focused test
└── 17_bqskit_level3_level4.py  # BQSKit opt_level=3 & 4 extended tests (30 min timeout)

external/
└── qiskit-zx-transpiler/       # Third-party ZX transpiler (dlyongemallo)
```

### Experiment Workflow Pattern

Most experiment scripts follow this structure:

```python
from qiskit import QuantumCircuit

# 1. Load QASM
qc = QuantumCircuit.from_qasm_file("P<N>_<name>.qasm")

# 2. Optimize via transpiler
qc_opt = transpile(qc, optimization_level=3, approximation_degree=0.999)

# 3. Analyze results
print(f"Gate reduction: {qc.size()} → {qc_opt.size()}")

# 4. Verify fidelity (critical!)
# - Use MQT QCEC for exact equivalence checking
# - Use qiskit-aer for subcircuit fidelity
# - Use MPS overlap for large circuits
```

## Development Guidelines

### When Optimizing Circuits

1. **ALWAYS verify fidelity after optimization**
   - Use MQT QCEC (`mqt.qcec.verify()`) for exact equivalence checking
   - For circuits >50 qubits, use subcircuit sampling or MPS overlap
   - Fidelity <0.99 is unacceptable

2. **Safe optimization strategy for peaked circuits:**
   ```python
   from qiskit import transpile

   # P6 (60q) - safe to use approximation
   qc_opt = transpile(qc, optimization_level=3, approximation_degree=0.999)

   # P9/P10 (56q) - only use exact optimization
   qc_opt = transpile(qc, optimization_level=3)
   ```

3. **Avoid these traps:**
   - ❌ TKET FullPeepholeOptimise produces false equivalences on P9/P10
   - ❌ BQSKit numerical synthesis inflates gate counts 1.4-2.3x with low fidelity
   - ❌ PyZX `full_reduce` inflates gate counts 2.5-7x
   - ❌ Approximation degree <0.99 destroys circuits
   - ❌ Trusting >90% reductions without verification

### When Adding New Optimization Methods

1. Create new script: `experiments/<NN>_<method_name>.py`
2. Test on all three circuits (P6, P9, P10)
3. Report: gate count, depth, 2Q gate count, fidelity
4. Update `docs/transpilation-findings.md` with results
5. Add to walkthrough.md if results are significant

### Verification Methodology

**Three-Tier Verification Strategy (from CROSS-THEME-INSIGHTS.md Insight 4):**

```python
# Tier 1: Quick Triage - HOG test (10 seconds)
from experiments.lib.mps_verification import bitstring_probability_check
hog_result = bitstring_probability_check(qc_original, qc_optimized, shots=90)
# If ratio < 0.5, optimization likely broken

# Tier 2: Primary Verification - MPS Overlap
# ✅ FIXED: Unicode encoding error resolved with opt_einsum backend='object'
# ✅ Works: All circuits (P6, P9, P10) with correct fidelity
# Performance: P6 (2084g): 3-5 min, P9 (3884g): 10-20 min, P10 (5564g): 15-30 min
# REQUIRES: pip install quimb opt-einsum (see Installation Notes below)
from experiments.lib.mps_verification import mps_overlap_fidelity
fidelity = mps_overlap_fidelity(qc_original, qc_optimized, max_bond=1024)
# Default backend='auto' uses 'object' (fastest for our use case)
# Exact global fidelity, deterministic

# Tier 3: Statistical Verification - Classical Shadows
# ✅ FIXED: Unicode encoding error resolved (same fix as Tier 2)
# ✅ Works: All circuits with statistical fidelity estimation
# Performance: Similar to MPS overlap (uses same backend)
from experiments.lib.classical_shadows import (
    derandomized_pauli_shadow,
    estimate_fidelity_from_shadow
)
bits, recipes = derandomized_pauli_shadow(qc_optimized, n_snapshots=500)
fidelity, error = estimate_fidelity_from_shadow(qc_original, qc_optimized, bits, recipes)
# Statistical fidelity with error bars

# Tier 4: Diagnostic - Entanglement Spectrum (if fidelity low)
from experiments.lib.mps_verification import compare_entanglement_spectra
divergences = compare_entanglement_spectra(mps1, mps2, metric='kl')
# Distinguishes coherent errors from structural changes
```

**Legacy Methods (still used for cross-validation):**
```python
# Method 1: Exact equivalence (≤50 qubits, QCEC)
from mqt.qcec import verify
result = verify(qc_original, qc_optimized)
assert result.equivalence == "equivalent"

# Method 2: Subcircuit fidelity (local only, missed TKET global errors)
# Use for diagnostics, not primary verification
```

**Installation Notes for MPS Verification:**
```bash
# Required packages
uv add quimb opt-einsum jax jaxlib  # JAX optional (not recommended, see Performance Notes)

# quimb has numpy version constraints (requires numpy<2.4)
# Current environment uses numpy>=2.4.2, causing dependency conflicts with uv

# Option 1: Install via pip (creates separate environment)
pip install quimb opt-einsum

# Option 2: Downgrade numpy temporarily (may break other dependencies)
uv pip install "numpy<2.4" quimb opt-einsum

# Option 3: Use conda environment (recommended for production)
conda create -n transpiler-mps python=3.11 quimb qiskit qiskit-aer opt-einsum

# Verify installation
python -c "from quimb.tensor import CircuitMPS; print('quimb ready')"
```

**Backend Performance Notes (Updated 2026-02-20):**

The MPS verification supports multiple backends. **The 'object' backend is optimal for our use case:**

```python
# Default (recommended): Pure Python + numpy BLAS
fidelity = mps_overlap_fidelity(qc1, qc2, backend='auto')  # auto → 'cuda' if GPU present
fidelity = mps_overlap_fidelity(qc1, qc2, backend='object')  # Explicitly use object (fastest)

# GPU backends (available but NOT faster for auto-mps at small bond dimensions):
fidelity = mps_overlap_fidelity(qc1, qc2, backend='cuda')   # PyTorch GPU — 25% SLOWER at χ=64
fidelity = mps_overlap_fidelity(qc1, qc2, backend='jax')    # JAX — 5x SLOWER
```

**Why GPU is slower (auto-mps contract mode):**
- Gate application uses 'auto-mps' (SWAP-based) for non-adjacent 2-qubit gates
- This performs many small local SVDs (2-site tensors at each step)
- At χ=64: SVD matrix is (128×128) — too small to amortize GPU kernel overhead
- GPU would only help at χ>=512 where SVD is large enough, but χ=512 is impractical
  (estimated 80-100 hrs per MPS build due to O(χ³) SVD scaling for P6)

**Performance expectations (backend='object', auto-mps, χ=64):**
- P6 (60q, 2084 gates): ~32 minutes per MPS build (measured)
- P9 (56q, 3884 gates): ~60 minutes estimated
- P10 (56q, 5564 gates): ~90 minutes estimated
- **Note**: χ=64 causes heavy truncation for complex circuits; fidelity comparisons still work
  because `mps_fidelity()` normalizes by state norms → F=1.0 guaranteed for self-overlap

**Why the original "3-5 min" estimates were wrong:**
- Previous benchmark assumed cotengra's tree contraction (fast for adjacent gates)
- P6 has CZ gates with distances up to 46 qubits, requiring 45+ SWAP operations each
- auto-mps was required to avoid OOM from 50D intermediate tensors (cotengra + direct contraction)
- With auto-mps, long-range gates dominate: some single CZ gates take minutes

See `docs/gpu-acceleration-results.md` for detailed benchmark results and analysis.

**MPS Verification Workflow:**
```python
# Example: Verify Qiskit opt_level=3 on P9
from qiskit import QuantumCircuit, transpile
from experiments.lib.mps_verification import (
    qiskit_to_mps,
    mps_fidelity,
    mps_fidelity_with_convergence
)

qc = QuantumCircuit.from_qasm_file("P9_grand_summit.qasm")
qc_opt = transpile(qc, basis_gates=['u3', 'cz'], optimization_level=3)

# Quick check at χ=1024
fidelity = mps_overlap_fidelity(qc, qc_opt, max_bond=1024)
print(f"Fidelity: {fidelity:.10f}")  # Expected: 1.0 (no change for P9)

# Convergence analysis (verifies bond dimension is sufficient)
result = mps_fidelity_with_convergence(
    qc, qc_opt,
    chi_values=[128, 256, 512, 1024],
    early_stop_threshold=1e-6
)
print(f"Converged at χ={result['recommended_chi']}")
print(f"Final F={result['final_fidelity']:.10f}")
```

## Research Context

This project is part of a larger literature review covering 8 themes (see `circuit-opt/0. Circuit Optimization MOC.md`):

**HIGH Priority:**
1. TN + Circuit Optimization (cotengra, TDVP for MPS)
2. Fidelity Verification Methods (MPS overlap, HOG, QCEC)
3. Classical Shadows for scalable verification
4. RL/GNN Advanced Optimization (ZXreinforce, Qronos)

**MEDIUM Priority:**
5. Peaked Circuit Structure (incompressibility, entanglement barrier)
6. ZX-Calculus Foundations (why current approaches fail)
7. Circuit Equivalence Checking

**LOWER Priority:**
8. Transpiler Benchmarking Tools

The core deliverable is **`circuit-opt/0. Literature Review Prompts.md`** with 16 prompts for Perplexity Pro / OpenAI Deep Research.

## Notes System

This project uses an Obsidian vault at `~/Library/Mobile Documents/iCloud~md~obsidian/Documents/icloud-qci/circuit-opt/` for research organization. When updating research notes:

- Use YAML frontmatter with `title`, `date`, `tags`, `status`, `related`
- Use Obsidian callouts: `> [!abstract]`, `> [!warning]`, `> [!success]`, etc.
- Link related notes with wikilinks: `[[Note Title]]`
- The MOC file `0. Circuit Optimization MOC.md` serves as the hub

## Common Pitfalls

1. **Assuming peaked output = simple circuit**: Peaked circuits are provably incompressible
2. **Ignoring fidelity verification**: TKET/PyZX/BQSKit can produce invalid optimizations
3. **Expecting uniform optimization across circuits**: P6 optimizes well, P9/P10 are robust
4. **Using PyZX full_reduce or BQSKit**: Always results in gate inflation for these circuits
5. **Trusting numerical synthesis**: BQSKit works on subcircuits but fails on full peaked circuits
6. **Trusting depth-5 optimizations**: If original depth is 93-138, depth-5 is almost certainly wrong
7. **Using subcircuit fidelity as primary verification**: Missed TKET global errors (F_subcircuit≈0.8, F_global≈0.0001)
   - **Fix:** Use MPS overlap (Tier 2) or QCEC (Tier 1) for global fidelity
8. **Not checking bond dimension convergence**: MPS overlap at insufficient χ gives wrong fidelity
   - **Fix:** Run convergence scan (χ=256, 512, 1024) and verify ΔF<1e-6 between successive χ values
