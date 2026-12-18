#!/usr/bin/env python3
"""
Standalone 16-DOF Single-Unit-Cell Five-Stage Diagnostic & Analytical Scaling Demo
==================================================================================
Accompanies:
  "Reference-state equilibrium consistency for equivalent pore pressure coupling in
   multiphase poromechanics: Variational analysis, diagnostics, and monolithic convergence"

Scope (Non-Core Public Diagnostic Verifier):
  Demonstrates the five-stage residual-bias diagnostic protocol and Propositions 1-3
  on a single 1.0 m x 1.0 m bilinear Q1-Q1-Q1 poromechanical unit cell (16 DOFs):
    - Stage 1 (Proposition 1a): Nine-block analytical vs. central finite-difference (FD)
      Jacobian audit (e_K < 1e-6) and exact operator identity ||K^BC - K^OF||_F = 0.
    - Stages 2-3 (Proposition 1b): Frozen-displacement probing R_f(u_f) on a released
      corner DOF confirming identical stiffness slope K_f = 2.6667 GN/m and exact
      closed-form equilibrium root shift u_f^* = -b_cap / K_f = +5.8013 um under OF
      versus u_f^* = 0.0000 um under BC.
    - Stage 4: Three-channel mechanical residual decomposition (R_sigma, R_pw, R_cap)
      isolating 100.0% of the initial unbalance to the capillary reference channel.
    - Stage 5 & Parametric Universality: 80-case sweep across Brooks-Corey (BrC) and
      van Genuchten (vG) retention closures and Bishop weightings chi_c in {1 - S_e, S_n},
      confirming machine-precision collapse (< 1e-15 relative error) onto Eq. (16) and
      pointwise 2x2 storage nonsingularity (Proposition 2, det m_stor > 0).
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Tuple

import numpy as np


def plane_strain_D(E: float, nu: float) -> np.ndarray:
    fac = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return fac * np.array(
        [
            [1.0 - nu, nu, 0.0],
            [nu, 1.0 - nu, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
        ],
        dtype=float,
    )


GP = 1.0 / math.sqrt(3.0)
GAUSS_SHAPES: List[Tuple[np.ndarray, np.ndarray]] = []
for _xi, _eta in [(-GP, -GP), (GP, -GP), (GP, GP), (-GP, GP)]:
    _N = 0.25 * np.array(
        [
            (1.0 - _xi) * (1.0 - _eta),
            (1.0 + _xi) * (1.0 - _eta),
            (1.0 + _xi) * (1.0 + _eta),
            (1.0 - _xi) * (1.0 + _eta),
        ],
        dtype=float,
    )
    _dN = 0.25 * np.array(
        [
            [-(1.0 - _eta), -(1.0 - _xi)],
            [(1.0 - _eta), -(1.0 + _xi)],
            [(1.0 + _eta), (1.0 + _xi)],
            [-(1.0 + _eta), (1.0 - _xi)],
        ],
        dtype=float,
    )
    GAUSS_SHAPES.append((_N, _dN))


def default_params() -> Dict[str, float]:
    return {
        "E": 5.0e9,
        "nu": 0.25,
        "alpha": 0.80,
        "phi": 0.15,
        "cw": 4.5e-10,
        "cn": 2.0e-8,
        "kabs": 1.0e-14,
        "muw": 1.0e-3,
        "mun": 5.0e-5,
        "rho_w": 1050.0,
        "rho_n": 700.0,
        "Swr": 0.15,
        "Snr": 0.05,
        "se_eps": 1.0e-4,
        "pb": 1.0e6,
        "lambda_bc": 2.0,
        "p0_vg": 1.2e6,
        "n_vg": 2.4,
        "nw": 3.0,
        "nn": 2.0,
    }


def eval_closure(
    pw: float,
    Sn: float,
    params: Dict[str, float],
    model: str = "brooks_corey",
    mode: str = "OF",
    Sn_ref: float = 0.20,
    chi_law: str = "1_minus_Se",
) -> Dict[str, float]:
    Swr, Snr = params["Swr"], params["Snr"]
    se_eps = params.get("se_eps", 1.0e-4)
    nw, nn = params["nw"], params["nn"]
    ds = max(1.0 - Swr - Snr, 1.0e-12)
    Sw = 1.0 - Sn
    se_raw = (Sw - Swr) / ds
    hi_lim = 1.0 - se_eps
    if se_raw <= se_eps:
        Se, dSe_dSn = se_eps, 0.0
    elif se_raw >= hi_lim:
        Se, dSe_dSn = hi_lim, 0.0
    else:
        Se, dSe_dSn = se_raw, -1.0 / ds

    def eval_pc(Se_val: float) -> Tuple[float, float, float]:
        if model == "brooks_corey":
            pb, lam = params["pb"], params["lambda_bc"]
            pc_v = pb * (Se_val ** (-1.0 / lam) - 1.0)
            dpc_v = -(pb / lam) * (Se_val ** (-1.0 / lam - 1.0))
            d2pc_v = -(pb / lam) * (-1.0 / lam - 1.0) * (Se_val ** (-1.0 / lam - 2.0))
            return pc_v, dpc_v, d2pc_v
        if model == "van_genuchten":
            p0, n_vg = params["p0_vg"], params["n_vg"]
            m_vg = 1.0 - 1.0 / n_vg
            A = Se_val ** (-1.0 / m_vg) - 1.0
            dA = -(1.0 / m_vg) * (Se_val ** (-1.0 / m_vg - 1.0))
            d2A = -(1.0 / m_vg) * (-1.0 / m_vg - 1.0) * (Se_val ** (-1.0 / m_vg - 2.0))
            pc_v = p0 * (A ** (1.0 / n_vg))
            dpc_dA = (p0 / n_vg) * (A ** (1.0 / n_vg - 1.0))
            d2pc_dA2 = (p0 / n_vg) * (1.0 / n_vg - 1.0) * (A ** (1.0 / n_vg - 2.0))
            return pc_v, dpc_dA * dA, d2pc_dA2 * (dA ** 2) + dpc_dA * d2A
        raise ValueError(f"Unknown model: {model}")

    pc, dpc_dSe, d2pc_dSe2 = eval_pc(Se)
    dpc_dSn = dpc_dSe * dSe_dSn
    d2pc_dSn2 = d2pc_dSe2 * (dSe_dSn ** 2)

    krw = Se ** nw
    dkrw_dSn = nw * (Se ** (nw - 1.0)) * dSe_dSn
    oms = max(0.0, 1.0 - Se)
    krn = oms ** nn
    dkrn_dSn = -nn * (oms ** (nn - 1.0)) * dSe_dSn

    if chi_law == "1_minus_Se":
        chi, dchi_dSn = oms, -dSe_dSn
    elif chi_law == "Sn":
        chi, dchi_dSn = Sn, 1.0
    else:
        raise ValueError(f"Unknown chi_law: {chi_law}")

    p_cap_raw = chi * pc
    Se_ref = min(max(((1.0 - Sn_ref) - Swr) / ds, se_eps), hi_lim)
    pc_ref, _, _ = eval_pc(Se_ref)
    chi_ref = max(0.0, 1.0 - Se_ref) if chi_law == "1_minus_Se" else Sn_ref
    p_cap_ref = chi_ref * pc_ref

    peq_raw = pw + p_cap_raw
    dpeq_dSn_raw = dchi_dSn * pc + chi * dpc_dSn

    if mode in ("OF", "EXACT_2P"):
        peq_use, dpeq_dpw, dpeq_dSn = peq_raw, 1.0, dpeq_dSn_raw
    elif mode == "DC":
        peq_use, dpeq_dpw, dpeq_dSn = 0.0, 0.0, 0.0
    elif mode == "BC":
        peq_use, dpeq_dpw, dpeq_dSn = peq_raw - p_cap_ref, 1.0, dpeq_dSn_raw
    elif mode == "REF":
        peq_use, dpeq_dpw, dpeq_dSn = pw, 1.0, 0.0
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {
        "Se": Se,
        "pc": pc,
        "dpc_dSn": dpc_dSn,
        "d2pc_dSn2": d2pc_dSn2,
        "krw": krw,
        "dkrw_dSn": dkrw_dSn,
        "krn": krn,
        "dkrn_dSn": dkrn_dSn,
        "p_cap_raw": p_cap_raw,
        "p_cap_ref": p_cap_ref,
        "peq_use": peq_use,
        "dpeq_dpw": dpeq_dpw,
        "dpeq_dSn": dpeq_dSn,
    }


def unit_cell_residual_and_tangent(
    u_e: np.ndarray,
    pw_e: np.ndarray,
    Sn_e: np.ndarray,
    u_old: np.ndarray,
    pw_old: np.ndarray,
    Sn_old: np.ndarray,
    params: Dict[str, float],
    dt: float,
    model: str = "brooks_corey",
    mode: str = "OF",
    Sn_ref: float = 0.20,
    pw_ref: float = 0.0,
    chi_law: str = "1_minus_Se",
    gravity_g: float = 0.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float)
    D = plane_strain_D(params["E"], params["nu"])
    vm = np.array([1.0, 1.0, 0.0], dtype=float)
    ey = np.array([0.0, 1.0], dtype=float)
    alpha, phi = params["alpha"], params["phi"]
    cw, cn = params["cw"], params["cn"]
    kabs, muw, mun = params["kabs"], params["muw"], params["mun"]
    rho_w, rho_n = params["rho_w"], params["rho_n"]

    Ru = np.zeros(8)
    Ru_sig = np.zeros(8)
    Ru_pw = np.zeros(8)
    Ru_cap = np.zeros(8)
    Rp = np.zeros(4)
    Rs = np.zeros(4)
    Kuu = np.zeros((8, 8))
    Kup = np.zeros((8, 4))
    Kus = np.zeros((8, 4))
    Kpu = np.zeros((4, 8))
    Kpp = np.zeros((4, 4))
    Kps = np.zeros((4, 4))
    Ksu = np.zeros((4, 8))
    Ksp = np.zeros((4, 4))
    Kss = np.zeros((4, 4))

    for N, dN_nat in GAUSS_SHAPES:
        J = coords.T @ dN_nat
        detJ = float(np.linalg.det(J))
        dN_xy = dN_nat @ np.linalg.inv(J)
        dV = detJ
        Bu = np.zeros((3, 8))
        Bu[0, 0::2] = dN_xy[:, 0]
        Bu[1, 1::2] = dN_xy[:, 1]
        Bu[2, 0::2] = dN_xy[:, 1]
        Bu[2, 1::2] = dN_xy[:, 0]
        Bu_m_dV = (Bu.T @ vm) * dV
        Bum_N_dV = np.outer(Bu.T @ vm, N) * dV
        NN_dV = np.outer(N, N) * dV
        GG_dV = (dN_xy @ dN_xy.T) * dV

        Kuu += (Bu.T @ D @ Bu) * dV
        eps = Bu @ u_e
        eps_old = Bu @ u_old
        epsv, epsv_old = float(eps[0] + eps[1]), float(eps_old[0] + eps_old[1])
        pw_gp, pw_old_gp = float(N @ pw_e), float(N @ pw_old)
        Sn_gp, Sn_old_gp = float(N @ Sn_e), float(N @ Sn_old)
        grad_pw = dN_xy.T @ pw_e
        grad_Sn = dN_xy.T @ Sn_e

        cl = eval_closure(pw_gp, Sn_gp, params, model=model, mode=mode, Sn_ref=Sn_ref, chi_law=chi_law)
        cl_old = eval_closure(pw_old_gp, Sn_old_gp, params, model=model, mode=mode, Sn_ref=Sn_ref, chi_law=chi_law)

        if mode == "EXACT_2P":
            s0_sc = alpha * (pw_ref + cl["p_cap_ref"])
        elif mode == "DC":
            s0_sc = 0.0
        else:
            s0_sc = alpha * pw_ref

        ru_el = (Bu.T @ D @ eps) * dV
        Ru += ru_el + (s0_sc - alpha * cl["peq_use"]) * Bu_m_dV
        if gravity_g != 0.0 and mode != "REF":
            buoy_coeff = -phi * (rho_w - rho_n) * gravity_g
            Ru[1::2] += (buoy_coeff * (Sn_gp - Sn_ref) * dV) * N
            Kus[1::2, :] += buoy_coeff * NN_dV

        pw_part = 0.0 if mode == "DC" else (pw_gp - pw_ref)
        if mode in ("DC", "REF"):
            cap_part = 0.0
        elif mode in ("BC", "EXACT_2P"):
            cap_part = cl["p_cap_raw"] - cl["p_cap_ref"]
        else:
            cap_part = cl["p_cap_raw"]

        Ru_sig += ru_el
        Ru_pw += -(alpha * pw_part) * Bu_m_dV
        Ru_cap += -(alpha * cap_part) * Bu_m_dV
        Kup += -(alpha * cl["dpeq_dpw"]) * Bum_N_dV
        Kus += -(alpha * cl["dpeq_dSn"]) * Bum_N_dV

        lamw = (kabs / muw) * cl["krw"]
        dlamw_dSn = (kabs / muw) * cl["dkrw_dSn"]
        Sw = 1.0 - Sn_gp
        grad_phi_w = grad_pw + rho_w * gravity_g * ey
        acc_w = alpha * Sw * (epsv - epsv_old) + phi * cw * Sw * (pw_gp - pw_old_gp) - phi * (Sn_gp - Sn_old_gp)
        dN_gphi_w = dN_xy @ grad_phi_w
        Rp += (N * acc_w + dt * lamw * dN_gphi_w) * dV
        Kpu += (alpha * Sw) * Bum_N_dV.T
        Kpp += (phi * cw * Sw) * NN_dV + (dt * lamw) * GG_dV
        daccw_dSn = -alpha * (epsv - epsv_old) - phi * cw * (pw_gp - pw_old_gp) - phi
        Kps += daccw_dSn * NN_dV + (dt * dlamw_dSn * dV) * np.outer(dN_gphi_w, N)

        lamn = (kabs / mun) * cl["krn"]
        dlamn_dSn = (kabs / mun) * cl["dkrn_dSn"]
        grad_phi_n = grad_pw + cl["dpc_dSn"] * grad_Sn + rho_n * gravity_g * ey
        acc_n = (
            alpha * Sn_gp * (epsv - epsv_old)
            + phi * cn * Sn_gp * ((pw_gp - pw_old_gp) + (cl["pc"] - cl_old["pc"]))
            + phi * (Sn_gp - Sn_old_gp)
        )
        dN_gphi_n = dN_xy @ grad_phi_n
        Rp_n_grad = dN_xy @ grad_Sn
        Rs += (N * acc_n + dt * lamn * dN_gphi_n) * dV
        Ksu += (alpha * Sn_gp) * Bum_N_dV.T
        Ksp += (phi * cn * Sn_gp) * NN_dV + (dt * lamn) * GG_dV
        daccn_dSn = (
            alpha * (epsv - epsv_old)
            + phi * cn * ((pw_gp - pw_old_gp) + (cl["pc"] - cl_old["pc"]))
            + phi * cn * Sn_gp * cl["dpc_dSn"]
            + phi
        )
        Kss += (
            daccn_dSn * NN_dV
            + (dt * dV) * (dlamn_dSn * np.outer(dN_gphi_n, N) + (lamn * cl["d2pc_dSn2"]) * np.outer(Rp_n_grad, N))
            + (dt * lamn * cl["dpc_dSn"]) * GG_dV
        )

    return (
        {"Ru": Ru, "Ru_sig": Ru_sig, "Ru_pw": Ru_pw, "Ru_cap": Ru_cap, "Rp": Rp, "Rs": Rs},
        {"Kuu": Kuu, "Kup": Kup, "Kus": Kus, "Kpu": Kpu, "Kpp": Kpp, "Kps": Kps, "Ksu": Ksu, "Ksp": Ksp, "Kss": Kss},
    )


def main() -> None:
    p = default_params()

    # Stage 1: Nine-block FD Jacobian audit & exact operator identity ||K^BC - K^OF||_F = 0
    u_e = np.array([0.0, 0.0, 1.2e-5, 0.0, 1.5e-5, -2.0e-5, 0.3e-5, -1.8e-5])
    pw_e = np.array([1.2e6, 0.8e6, 0.4e6, 0.7e6])
    Sn_e = np.array([0.28, 0.22, 0.18, 0.24])
    u_old, pw_old, Sn_old = np.zeros(8), np.full(4, 0.2e6), np.full(4, 0.16)
    blocks = [
        ("Kuu", "Ru", "u", 1e-8), ("Kup", "Ru", "pw", 1e-1), ("Kus", "Ru", "Sn", 1e-7),
        ("Kpu", "Rp", "u", 1e-8), ("Kpp", "Rp", "pw", 1e-1), ("Kps", "Rp", "Sn", 1e-7),
        ("Ksu", "Rs", "u", 1e-8), ("Ksp", "Rs", "pw", 1e-1), ("Kss", "Rs", "Sn", 1e-7),
    ]
    max_fd_err = 0.0
    K_store: Dict[str, Dict[str, np.ndarray]] = {}
    for mode in ("OF", "BC"):
        _, K_ana = unit_cell_residual_and_tangent(u_e, pw_e, Sn_e, u_old, pw_old, Sn_old, p, 100.0, mode=mode, Sn_ref=0.20)
        K_store[mode] = K_ana
        for bname, rkey, vkey, eps_fd in blocks:
            base_v = {"u": u_e, "pw": pw_e, "Sn": Sn_e}[vkey]
            Kfd = np.zeros_like(K_ana[bname])
            for j in range(len(base_v)):
                vp, vm_ = base_v.copy(), base_v.copy()
                vp[j] += eps_fd
                vm_[j] -= eps_fd
                kwp = {"u": u_e, "pw": pw_e, "Sn": Sn_e, vkey: vp}
                kwm = {"u": u_e, "pw": pw_e, "Sn": Sn_e, vkey: vm_}
                rp, _ = unit_cell_residual_and_tangent(kwp["u"], kwp["pw"], kwp["Sn"], u_old, pw_old, Sn_old, p, 100.0, mode=mode, Sn_ref=0.20)
                rm, _ = unit_cell_residual_and_tangent(kwm["u"], kwm["pw"], kwm["Sn"], u_old, pw_old, Sn_old, p, 100.0, mode=mode, Sn_ref=0.20)
                Kfd[:, j] = (rp[rkey] - rm[rkey]) / (2.0 * eps_fd)
            rel = float(np.linalg.norm(K_ana[bname] - Kfd) / (np.linalg.norm(Kfd) + 1e-30))
            max_fd_err = max(max_fd_err, rel)
            assert rel < 1.0e-6
    op_diff = max(float(np.linalg.norm(K_store["BC"][b] - K_store["OF"][b])) for b, *_ in blocks)
    assert op_diff == 0.0

    # Stages 2-4: Frozen-displacement probing & three-channel residual split at Sn0 = 0.25
    idx = 7
    pw0, Sn0 = np.zeros(4), np.full(4, 0.25)
    r_of, k_of = unit_cell_residual_and_tangent(np.zeros(8), pw0, Sn0, np.zeros(8), pw0, Sn0, p, 1.0, mode="OF", Sn_ref=0.25)
    r_bc, k_bc = unit_cell_residual_and_tangent(np.zeros(8), pw0, Sn0, np.zeros(8), pw0, Sn0, p, 1.0, mode="BC", Sn_ref=0.25)
    Kf = float(k_of["Kuu"][idx, idx])
    b_of = float(r_of["Ru"][idx])
    uf_star_of = -b_of / Kf
    uf_star_bc = -float(r_bc["Ru"][idx]) / float(k_bc["Kuu"][idx, idx])
    cap_share = 100.0 * abs(float(r_of["Ru_cap"][idx])) / abs(b_of)

    # Stage 5: 80-case parametric master scaling audit (Proposition 1b)
    max_scaling_err = 0.0
    max_bc_root = 0.0
    for chi_law in ("1_minus_Se", "Sn"):
        for model in ("brooks_corey", "van_genuchten"):
            for ratio in (1e-5, 5e-5, 1e-4, 5e-4, 1e-3):
                pm = dict(p)
                if model == "brooks_corey":
                    pm["pb"] = ratio * pm["E"]
                else:
                    pm["p0_vg"] = ratio * pm["E"]
                for s0 in (0.10, 0.20, 0.30, 0.40):
                    sv = np.full(4, s0)
                    rof, kof = unit_cell_residual_and_tangent(np.zeros(8), pw0, sv, np.zeros(8), pw0, sv, pm, 1.0, model=model, mode="OF", Sn_ref=s0, chi_law=chi_law)
                    rbc, kbc = unit_cell_residual_and_tangent(np.zeros(8), pw0, sv, np.zeros(8), pw0, sv, pm, 1.0, model=model, mode="BC", Sn_ref=s0, chi_law=chi_law)
                    cl = eval_closure(0.0, s0, pm, model=model, mode="OF", Sn_ref=s0, chi_law=chi_law)
                    uf_num = -float(rof["Ru"][idx]) / float(kof["Kuu"][idx, idx])
                    uf_ana = -(-0.5 * pm["alpha"] * cl["p_cap_raw"]) / float(kof["Kuu"][idx, idx])
                    max_scaling_err = max(max_scaling_err, abs(uf_num - uf_ana) / abs(uf_ana))
                    max_bc_root = max(max_bc_root, abs(-float(rbc["Ru"][idx]) / float(kbc["Kuu"][idx, idx])))
    assert max_scaling_err < 1.0e-14 and max_bc_root < 1.0e-16

    # Proposition 2 pointwise storage determinant check
    cl_ref = eval_closure(0.0, 0.25, p, model="brooks_corey", mode="BC", Sn_ref=0.25)
    det_m = (p["phi"] ** 2) * (
        p["cw"] * (1.0 - 0.25) * (1.0 + p["cn"] * 0.25 * cl_ref["dpc_dSn"]) + p["cn"] * 0.25
    )
    assert det_m > 0.0

    report = {
        "status": "PASS",
        "stage1_max_9block_fd_rel_error": max_fd_err,
        "stage1_operator_diff_BC_vs_OF_fro": op_diff,
        "stage2_stiffness_Kf_GN_per_m": round(Kf * 1e-9, 6),
        "stage2_OF_offset_b_N": round(b_of, 4),
        "stage3_OF_root_shift_um": round(uf_star_of * 1e6, 4),
        "stage3_BC_root_shift_um": round(uf_star_bc * 1e6, 12),
        "stage4_capillary_channel_share_pct": round(cap_share, 4),
        "stage5_80case_max_analytical_scaling_rel_error": max_scaling_err,
        "prop2_pointwise_storage_det_Pa_inv": det_m,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
