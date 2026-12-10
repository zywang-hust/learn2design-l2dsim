# L2DSim: Designing Gravitational-Wave Detectors with Thousandfold Faster Simulation

**3rd Place of 110 Participants — [Learn2Design 2026](https://www.learn2design2026.com/) (NeurIPS 2026 Competition Workshop)**

*Zhiyao Wang ([wangzhiyao2004@gmail.com](mailto:wangzhiyao2004@gmail.com)), Yuchen Yu*

**[Technical Report (PDF)](report/main.pdf)** · **[LaTeX Source](report/main.tex)** · **[Donor Library (`v0.1.0`)](https://github.com/zywang-hust/learn2design-l2dsim/releases/tag/v0.1.0)** *(arXiv preprint forthcoming)*

---

## Overview

Learn2Design 2026 asks for an algorithm that designs a $3\times 3$ gravitational-wave interferometer on an unseen topology within 4 hours on a single NVIDIA H100 GPU. The official JAX/Differometor objective evaluates one design in ~299 ms, limiting sequential search to ~50,000 evaluations per task.

**L2DSim** exploits the fact that the topology fixes the sparsity pattern of every carrier and signal linear system:
1. **Symbolic Reduction** (`l2dsim/core.py`, `l2dsim/sparse_lu.py`): Eliminates auxiliary unknowns (e.g., suspension forces) symbolically once per topology, shrinking the carrier system from ~286 to ~112 unknowns and the signal system from ~747 to ~224 unknowns, followed by a level-scheduled parallel elimination order leaving a small dense block (~34 unknowns) for partial-pivoting LU. One adjoint solve $w = A^{-H} c_s$ per frequency yields the strain signal, both laser-noise responses, and quantum noise simultaneously.
2. **Fused Double-Precision CUDA XLA FFI Kernels** (`l2dsim/fused/`, `l2dsim/fused_aux/`): Double-precision (`float64` / split `complex128`) CUDA C++ kernels registered in JAX via XLA FFI with `custom_vjp`. Each `(design, frequency)` system runs in one thread block in on-chip shared memory, and the reverse-mode gradient reuses the forward LU factorisation.
3. **Three-Stage Search Pipeline** (`pipeline/`, `l2dopt/`):
   - **Stage 1 — Library Transfer**: Maps an offline re-optimised library of 11,569 designs onto the unseen target topology under all 8 $D_4$ grid symmetries (plus beamsplitter gauge invariance), rescaling laser powers to the power-limit boundary, and selects 8,192 starting points (CPU, ~15 s).
   - **Stage 2 — Scale-Aware Screening**: Bisects per-coordinate sensitivity scales $\delta_i$ (step size raising loss by 0.01) on GPU and runs scale-aware Adam with successive halving down to 6 distinct endpoints (GPU, ~3.5 min).
   - **Stage 3 — Trust-Region Newton Population Refinement**: Forms batched central-difference Hessians over free coordinates with fixed-point power-boundary rescaling, solves bound-aware Moré–Sorensen trust-region subproblems across multiple radii in one batch, and runs a go-with-the-winners population with adaptive basin hopping for the remaining budget. A background watcher periodically verifies and logs incumbents on the official objective.

---

## Highlights & Results

### Simulator Performance (Single H100 GPU, Batch 1, Median over 10 Round-3 Topologies)

| Implementation | Loss (ms) | Speed-up | Loss + Grad (ms) | Speed-up | Kernels / Call |
|---|---:|---:|---:|---:|---:|
| Official objective (JAX/Differometor) | 299 | 1× | 248 | 1× | 1,241 |
| Reduced system, XLA kernels | 0.570 | 526× | 1.35 | 183× | 343 |
| **L2DSim (reduced system, fused CUDA kernels)** | **0.237** | **1,262×** | **0.494** | **502×** | **41** |

- **Numerical Exactness**: Across 540 points on 30 topologies, L2DSim matches the official objective to a median absolute loss error of **$7 \times 10^{-12}$** (99th percentile $6 \times 10^{-8}$) and a median relative gradient error of **$3 \times 10^{-11}$**, with 100% agreement on feasibility verdicts.

### Official Round-4 Final Evaluation (4 h / task, 1× H100 GPU, 110 Participants)

| Benchmark | Rank | Mean Best Feasible Loss (± s.e.m.) | Success / Feasible Evals | Official Calls / Task |
|---|---:|---:|---:|---:|
| 10 Official Hidden Topologies | **3rd / 110** | **−0.904 ± 0.012** (median −0.892, best −0.998) | 10/10 · 99.99% | 4,934 |
| 50-Topology Top-10 Benchmark | **3rd / 10** | **−0.894 ± 0.005** | 50/50 · 99.996% | 5,120 |

For full methodology, ablations, and latency analysis, see the **[technical report (PDF)](report/main.pdf)** ([LaTeX source](report/main.tex)).

---

## Installation & Building the CUDA Kernels

### Prerequisites

- Python ≥ 3.10
- NVIDIA GPU with CUDA Toolkit (`nvcc`)
- JAX with CUDA support (`jax[cuda12]`, `jax >= 0.4.30` for XLA FFI) and NumPy

```bash
pip install -e .
```

### Build the Fused CUDA XLA FFI Libraries

L2DSim requires compiling two shared libraries (`l2dsim/fused/libl2dsig.so` and `l2dsim/fused_aux/libl2daux.so`) against your installed JAX XLA FFI headers and CUDA toolkit:

```bash
./scripts/build_kernels.sh
```

By default, `build.sh` compiles for Hopper (`sm_90`, H100) and Blackwell (`sm_100`, B200). To target another GPU architecture (e.g., A100 `sm_80` or Ada `sm_89`), override `CUDA_GENCODE`:

```bash
CUDA_GENCODE="-gencode arch=compute_80,code=sm_80" ./scripts/build_kernels.sh
```

---

## Donor Library & Problem Specs

Large binary artifacts (donor libraries and competition problem specs) are excluded from git:

- **Donor Library (`data/donors/l2dsim-donors-11569.npz`)**: Our compact offline re-optimised library contains 11,569 designs (one best design below loss 0.1 per topology across the public $3\times 3$ corpus and bootstrapped topologies). Download it from the [`v0.1.0` GitHub Release](https://github.com/zywang-hust/learn2design-l2dsim/releases/tag/v0.1.0) and place it at `data/donors/l2dsim-donors-11569.npz` (or pass `--lib /path/to/l2dsim-donors-11569.npz` to `pipeline/pipeline.py`):
  ```bash
  mkdir -p data/donors
  curl -L -o data/donors/l2dsim-donors-11569.npz \
    https://github.com/zywang-hust/learn2design-l2dsim/releases/download/v0.1.0/l2dsim-donors-11569.npz
  ```
  - Expected flat `.npz` schema (see `l2dopt/donors.py`):
    - `topo`: `(N,)` array of topology strings (`"<9 inner chars>-<12 boundary chars>"`)
    - `loss`: `(N,)` float64 source objective losses
    - `off`: `(N + 1,)` int64 CSR offsets into `key_id` and `value`
    - `key_id`: `(M,)` int indices into `keys`
    - `value`: `(M,)` float64 parameter values in physical bounds
    - `keys`: `(K,)` strings of the form `"<component>.<property>"` or `"coupled:<first>.<property>"`
- **Problem Specs (`data/specs/<tid>.json`)**: JSON files containing `id`, `problem_spec`, `pairs`, and `bounds` (as exported from `dfbench.Objective` in `submission/submission.py`).

---

## Usage

### 1. Using `l2dsim` Directly

```python
import jax
import l2dsim

jax.config.update("jax_enable_x64", True)

# problem_spec and optimization_pairs from a dfbench Objective or spec JSON
sim = l2dsim.build(problem_spec, optimization_pairs)
loss_and_grad = jax.jit(jax.value_and_grad(sim.loss))
loss, grad = loss_and_grad(x)
```

### 2. Running the End-to-End Search Pipeline

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=/tmp/l2d-jax-cache

python pipeline/pipeline.py <tid> \
  --lib data/donors/l2dsim-donors-11569.npz \
  --budget 14400 \
  --out results/<tid>.json
```

### 3. Competition Submission Entrypoint & Packaging

`submission/submission.py` implements `dfbench.OptimizationAlgorithm` (`L2DPipeline`), invoking the pipeline in-process while a background thread periodically verifies and logs improving candidates on the official `Objective`.

To build a standalone competition ZIP archive (after building the CUDA `.so` files and placing `data/donors/l2dsim-donors-11569.npz`):

```bash
python submission/build.py --out dist/l2d.zip --lib data/donors/l2dsim-donors-11569.npz
```

### 4. Tests & Benchmarks

```bash
# CPU-only unit tests for D4 grid symmetry, port isomorphism, and gauge invariance
pytest tests/test_symmetry.py

# GPU validation of fused CUDA kernels against plain-JAX / XLA references
python -m tests.validate_aux <tid> --voyager
python -m tests.validate_fused <tid> --batch 32
python -m tests.validate_batching <tid>

# Microbenchmark fused signal op (forward & VJP)
python -m benchmarks.bench_fused <tid> --batch 32 --iters 50
```

---

## Repository Layout

```text
.
├── l2dsim/                 # Fast differentiable interferometer simulator
│   ├── api.py              # Public entry point: l2dsim.build(...)
│   ├── core.py             # Symbolic system compilation & reduction
│   ├── model.py            # Carrier, signal, quantum noise, and loss model
│   ├── netlist.py          # UIFO 3x3 grid and Voyager netlist builders
│   ├── reference.py        # Plain-JAX reference implementation of aux ops
│   ├── sparse_lu.py        # Static-pattern level-scheduled sparse LU planner
│   ├── fused/              # Fused CUDA XLA FFI signal solver (sigkern.cu)
│   └── fused_aux/          # Fused CUDA XLA FFI carrier & slot solver (auxkern.cu)
├── l2dopt/                 # Optimization utilities & symmetry
│   ├── space.py            # Order-one parameter transforms (periodic/logit/log/linear)
│   ├── symmetry.py         # Exact D4 grid symmetries & beamsplitter gauge flips
│   ├── donors.py           # Flat .npz donor library loader
│   └── guards.py           # OOM batch shrinking, degenerate-slot & checkpoint guards
├── pipeline/               # End-to-end search pipeline
│   ├── pipeline.py         # Library transfer + scale-aware Adam successive halving
│   ├── probe.py            # GPU-side per-coordinate sensitivity bisection & tracking
│   ├── refine.py           # Trust-region Newton + go-with-the-winners population refiner
│   ├── verify.py           # Re-scoring against the official dfbench objective
│   └── cmp.py              # Paired wall-clock comparison utility
├── submission/             # Learn2Design 2026 submission interface & packager
│   ├── submission.py       # L2DPipeline(OptimizationAlgorithm)
│   ├── config.json         # Frozen Round-4 submission hyperparameters
│   ├── build.py            # Submission ZIP builder
│   └── requirements.txt
├── scripts/
│   └── build_kernels.sh    # Convenience script to compile both CUDA XLA FFI .so files
├── tests/                  # Unit tests and numerical/FFI validation scripts
├── benchmarks/             # Fused kernel microbenchmarks
└── report/                 # Technical report PDF, LaTeX source, and figures
```

---

## Citation

If you find this code or technical report useful, please cite:

```bibtex
@misc{wang2026l2dsim,
  title  = {{L2DSim}: Designing Gravitational-Wave Detectors with Thousandfold Faster Simulation},
  author = {Zhiyao Wang and Yuchen Yu},
  year   = {2026},
  note   = {Learn2Design 2026 (NeurIPS 2026 Competition Workshop), 3rd Place Technical Report}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
