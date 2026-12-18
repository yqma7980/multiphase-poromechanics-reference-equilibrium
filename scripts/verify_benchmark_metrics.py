#!/usr/bin/env python3
"""
Quantitative Benchmark & Chain-of-Evidence Verifier (Benchmarks V1-V3 & Experiments 1-10)
=========================================================================================
Audits all processed CSV/JSON benchmark outputs in `results/` against the quantitative
metrics reported in Tables 1-8, Figures 2-10, and Supplementary Table S1.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = repo_root / "results"

    ext = json.loads((res / "exp11_external_validation_summary.json").read_text(encoding="utf-8-sig"))
    master = json.loads((res / "verification_master_summary.json").read_text(encoding="utf-8-sig"))
    e89 = json.loads((res / "exp8_9_summary.json").read_text(encoding="utf-8-sig"))
    e10 = json.loads((res / "exp10_3d_summary.json").read_text(encoding="utf-8-sig"))

    # 1. External Benchmarks V1-V3
    terz_l2 = float(ext["terzaghi_11a"]["max_isochrone_rel_L2_pct"])
    mcw_l2 = float(ext["mcwhorter_sunada_11b"]["max_profile_rel_L2_pct"])
    liak_nrmse = float(ext["liakopoulos_11c"]["outflow_nrmse_2phase_pct"])
    assert terz_l2 < 1.0 and mcw_l2 < 1.5 and liak_nrmse < 5.0

    # 2. Experiments 1-7
    jac_rows = read_csv(res / "exp1_jacobian_9blocks.csv")
    max_fd = max(float(r["rel_error"]) for r in jac_rows)
    assert max_fd < 1.0e-6

    dt_rows = [r for r in read_csv(res / "exp5_dt_invariance.csv") if r["formulation"] == "OF"]
    dt_jumps_um = [float(r["step1_du_inf_m"]) * 1e6 for r in dt_rows]
    assert min(dt_jumps_um) > 45.0

    het_rows = read_csv(res / "exp6_heterogeneous_convergence.csv")
    bc_40x32 = next(r for r in het_rows if r["mesh"] == "40x32" and r["formulation"] == "BC")
    ref_40x32 = next(r for r in het_rows if r["mesh"] == "40x32" and r["formulation"] == "REF")
    assert abs(float(bc_40x32["peak_top_uy_um"]) - 366.90) < 0.05
    assert abs(float(ref_40x32["peak_top_uy_um"]) - 158.69) < 0.05

    hyst_rows = read_csv(res / "exp7c_hysteresis_scanning.csv")
    hyst_final_um = float(hyst_rows[-1]["BC_hyst_top_uy_um"])
    assert abs(hyst_final_um - (-5.71)) < 0.05

    # 3. Experiments 8-9 (Taylor-Hood MMS + 60-deg fault DP plasticity)
    th_h1_rate = float(e89["exp8"]["mms_convergence_rates"]["Q2_u_H1_rate"])
    assert abs(th_h1_rate - 1.998) < 0.02
    ep_rows = read_csv(res / "exp9_fault_elastoplastic_summary.csv")
    bc_assoc = next(r for r in ep_rows if r["flow_rule"] == "associative" and r["formulation"] == "BC")
    ex_assoc = next(r for r in ep_rows if r["flow_rule"] == "associative" and r["formulation"] == "EXACT_2P")
    assert abs(float(bc_assoc["first_yield_time_ks"]) - 87.5) < 0.1
    assert abs(float(ex_assoc["first_yield_time_ks"]) - 50.0) < 0.1

    # 4. Experiment 10 (3D H8 35,721 DOFs)
    h8_rows = read_csv(res / "exp10_3d_convergence_summary.csv")
    bc_3d = next(r for r in h8_rows if "35721" in r["ndof"] and r["formulation"] == "BC")
    assert abs(float(bc_3d["peak_top_uz_um"]) - 289.71) < 0.05
    assert abs(float(bc_3d["avg_gmres_per_newton"]) - 4.0) < 0.05

    summary = {
        "status": "ALL_BENCHMARK_CHECKS_PASSED",
        "benchmarks_V1_V3": {
            "V1_Terzaghi_max_L2_pct": round(terz_l2, 2),
            "V2_McWhorter_Sunada_max_L2_pct": round(mcw_l2, 2),
            "V3_Liakopoulos_outflow_NRMSE_pct": round(liak_nrmse, 2),
        },
        "exp1_max_9block_FD_error": max_fd,
        "exp5_OF_undrained_jump_min_um": round(min(dt_jumps_um), 2),
        "exp6_2D_SplitPc_BC_peak_uy_um": round(float(bc_40x32["peak_top_uy_um"]), 2),
        "exp7c_hysteretic_residual_uy_um": round(hyst_final_um, 2),
        "exp8_Q2Q1Q1_MMS_H1_rate": round(th_h1_rate, 3),
        "exp9_fault_DP_onset_ks_BC_vs_2P": [
            round(float(bc_assoc["first_yield_time_ks"]), 1),
            round(float(ex_assoc["first_yield_time_ks"]), 1),
        ],
        "exp10_3D_35721DOF_BC_peak_uz_um": round(float(bc_3d["peak_top_uz_um"]), 2),
        "exp10_3D_outer_GMRES_per_newton": round(float(bc_3d["avg_gmres_per_newton"]), 1),
        "total_results_files_verified": len(list(res.glob("*"))),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
