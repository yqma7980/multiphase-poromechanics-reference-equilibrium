# Reference-State Equilibrium Consistency in Multiphase Poromechanics (`v1.0.0`)

Public processed benchmark datasets, standalone single-cell five-stage diagnostic verifier, quantitative Chain-of-Evidence metric auditor, and pure-vector figure reproduction scripts accompanying the manuscript:

> **Reference-state equilibrium consistency for equivalent pore pressure coupling in multiphase poromechanics: Variational analysis, diagnostics, and monolithic convergence**  
> Yangqi Ma, Weiji Sun*, Bing Liang, Shi He, Bo Liang  
> Submitted to *Computer Methods in Applied Mechanics and Engineering* (*CMAME*).  
> **Zenodo DOI (`v1.0.0`)**: [10.5281/zenodo.25387068](https://doi.org/10.5281/zenodo.25387068) | **GitHub**: https://github.com/yqma7980/multiphase-poromechanics-reference-equilibrium

---

## Repository Scope & Structure

To support transparent verification of Propositions 1–3, Corollary 1, Benchmarks V1–V3, and Experiments 1–10 while protecting core multi-dimensional coupled finite-element and user-element solver engines under active follow-up development, this archive provides:

1. **`results/`** — Complete processed quantitative CSV and JSON benchmark datasets (`48` files) across all **three external validation benchmarks (`Benchmarks V1–V3`)** and **ten progressive diagnostic and poromechanical experiments (`Experiments 1–10`)**:
   - `exp11a_*`, `exp11b_*`, `exp11c_*`, `exp11_external_validation_summary.json`: 1D Terzaghi analytical consolidation (`0.84%` max $L^2$ error), McWhorter–Sunada counter-current two-phase capillary imbibition (`0.38%–1.23%`), and Liakopoulos experimental unsaturated sand-column drainage (`4.67%` outflow `NRMSE`);
   - `exp1_*`–`exp4_*`: Nine-block analytical vs. central finite-difference Jacobian audit ($e_K < 10^{-6}$, $\|\mathbf{K}^{\mathrm{BC}} - \mathbf{K}^{\mathrm{OF}}\|_F = 0$), frozen-displacement probing, three-channel residual source split, and 80-case Brooks–Corey (`BrC`) / van Genuchten (`vG`) parametric master-scaling collapse;
   - `exp5_*`–`exp7c_*`: Six-decade $\Delta t$-invariance and conservative backward-Euler mass balance, 2D Split-DOF Extended-$P_c^{\mathrm{tot}}$ versus naive $C^0$-$S_n$ caprock trapping (`5,453` DOFs), mixture-buoyancy hydrostatic–capillary equilibrium, sequential fixed-stress splitting, and normalized Killough drainage–imbibition capillary hysteresis scanning loops;
   - `exp8_*`–`exp9_*`: Inf-sup stable Taylor–Hood $Q_2\text{–}Q_1\text{–}Q_1$ manufactured-solution ($L^2/H^1$) spatial convergence and strictly incompressible ($c_w = c_n = 0$) saddle-point limit, plus $60^\circ$-faulted four-component 3D-invariant associative and non-associative Drucker–Prager elastoplasticity (`4,384` DOFs);
   - `exp10_*`: Three-mesh 3D $H_8$ hexahedral quadrant-injection benchmark up to `35,721` DOFs (`20×20×15`) with $h$-independent outer fixed-stress block-LDU GMRES Krylov iteration counts (`4.0` GMRES/Newton iteration).
2. **`scripts/`** — Non-core diagnostic, verification, and pure-vector figure reproduction scripts:
   - `unit_cell_diagnostic_demo.py`: Standalone 16-DOF single-unit-cell ($1.0\ \mathrm{m}\times 1.0\ \mathrm{m}$) five-stage residual-bias diagnostic and Propositions 1–2 analytical scaling verifier;
   - `verify_benchmark_metrics.py`: Quantitative benchmark auditor checking all CSV/JSON datasets against the manuscript tables and figures;
   - `generate_cmame_figures.py`: Pure-vector Matplotlib (`Times New Roman` + `STIX`, `pdf.fonttype = 42`, zero raster, zero Type 3) generator reproducing `Fig1` through `Fig10` directly from `results/`.
3. **`figures/`** — All 10 publication-grade vector PDF figures (`Fig1_Diagnosis_Framework.pdf` – `Fig10_3D_Hexahedral_Benchmark.pdf`).
4. **`SHA256SUMS.txt`** — Full 64-character SHA-256 integrity manifest for all archived files.

---

## Quick Reproduction

Requirements: Python >= 3.10 with `numpy` and `matplotlib`.

```bash
# 1. Run standalone single-cell five-stage diagnostic & 80-case scaling verifier
python scripts/unit_cell_diagnostic_demo.py

# 2. Audit all processed CSV/JSON benchmark metrics (Benchmarks V1-V3 & Experiments 1-10)
python scripts/verify_benchmark_metrics.py

# 3. Regenerate all 10 pure-vector PDF figures from results/
python scripts/generate_cmame_figures.py
```

---

## License

- **Code (`scripts/*.py`)**: MIT License (see `LICENSE`).
- **Datasets & Figures (`results/*`, `figures/*`)**: Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
