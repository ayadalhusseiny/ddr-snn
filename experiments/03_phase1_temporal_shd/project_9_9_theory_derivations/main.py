"""
Project 9.9: Automated Symbolic (SymPy) and Numerical / Monte-Carlo Theory Verification
=======================================================================================
Cross-checks every derivation, inequality, ODE bound, and constant in Sections 3-4
and Appendices B.1-B.7 of the DDR manuscript:
  1. Section 3 update mechanics: EMA vs. Heavy-Ball mapping, RowNorm_c first-order tangent,
     smooth NMDA gate vs. proximity gate, and recurrent Frobenius bound.
  2. Proposition 1 (Appendix B.1): Algebraic circularity counterexample vs. DDR sign-preserving
     feedback and FA forward crossing time t_c.
  3. Theorem 1 (Appendix B.2): Non-circular alignment drift dP/dt via Gaussian conditioning,
     Stein integration by parts, softmax 1^perp subspace invariance, and 4x10^6-sample Monte Carlo.
  4. Lemma 1 (Appendix B.3): Spherical tangent projector, linearized stability f'(0), f'(pi),
     exact ln(tan(theta/2)) rate identity, and nonlinear ODE comparison bound.
  5. Lemma 2 (Appendix B.4): Heavy-Ball / EMA induction unrolling, Cauchy-Schwarz open-hemisphere
     contraction bound eta_max, softmax sqrt(2) bound, and exact safety-margin constants.
  6. Lemma 3 (Appendix B.5): Lockout manifold under prox, multiplicative & subtractive reset
     LIF geometric membrane excursion bounds, uniform psi_min > 0 floor, and trajectory check.
  7. Lemma 4 (Appendix B.6): Symbolic 4x3 Oja Gram Riccati ODE & Frobenius Lyapunov identity,
     Gaussian local attraction near G=I_K, RowNorm_c trace infeasibility in 9.2/9.3, and anchor unrolling.
  8. Theorem 2 & Corollary 1 (Appendix B.7): Spike-covariant tangent drift lower bound, eta_B-independent
     P_cov^* basin expansion, (B-1)/B finite-batch Bessel centering, polar dead-zones, Monte Carlo,
     and live DDRRecurrentSNN PyTorch adversarial negative-alignment sign-flip checks.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import integrate
import sympy as sp
import torch

from ddr_lab.neurons.lif import lif_step, proximity_gate, smooth_nmda_gate
from ddr_lab.plasticity.ddr import DDRv4RecurrentSNN, row_normalize


OUT_JSON = Path(__file__).resolve().parent / "results_9_9_theory.json"


@dataclass
class VerificationSuite:
    """Collects symbolic, algebraic, and numerical checks with strict failure tracking."""

    records: list[dict] = field(default_factory=list)
    passed: int = 0
    failed: int = 0

    def _record(self, section: str, name: str, ok: bool, detail: str, metrics: dict | None = None) -> None:
        status = "PASS" if ok else "FAIL"
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        entry = {"section": section, "name": name, "status": status, "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        self.records.append(entry)
        print(f"  [{status}] {section} :: {name} -- {detail}")

    def check_symbolic(self, section: str, name: str, expr: sp.Expr | sp.MatrixBase, detail: str) -> None:
        if isinstance(expr, sp.MatrixBase):
            simplified = expr.applyfunc(lambda x: sp.simplify(sp.trigsimp(sp.expand(x))))
            ok = simplified.equals(sp.zeros(*simplified.shape)) is True
            residual_str = str(simplified) if not ok else "0_matrix"
        else:
            simplified = sp.simplify(sp.trigsimp(sp.expand(expr)))
            ok = simplified == 0 or (simplified.equals(0) is True)
            residual_str = str(simplified)
        self._record(section, name, bool(ok), f"{detail} (residual={residual_str})")

    def check_bool(self, section: str, name: str, cond: bool, detail: str, metrics: dict | None = None) -> None:
        self._record(section, name, bool(cond), detail, metrics=metrics)

    def check_close(
        self,
        section: str,
        name: str,
        actual: float,
        expected: float,
        tol: float,
        detail: str,
        metrics: dict | None = None,
    ) -> None:
        diff = abs(float(actual) - float(expected))
        ok = diff <= tol
        full_metrics = {"actual": float(actual), "expected": float(expected), "abs_err": diff, "tol": float(tol)}
        if metrics:
            full_metrics.update(metrics)
        self._record(
            section,
            name,
            ok,
            f"{detail} (actual={actual:.6g}, expected={expected:.6g}, err={diff:.3e} <= {tol:.1e})",
            metrics=full_metrics,
        )


def _gauss_hermite_kappa(variance_u: float) -> float:
    """Exact high-precision Gaussian expectation E[sech^2(u)] for u ~ N(0, variance_u)."""
    if variance_u <= 0.0:
        return 1.0
    sd = math.sqrt(variance_u)
    val, _ = integrate.quad(
        lambda x: (1.0 / math.cosh(min(abs(sd * x), 20.0)) ** 2) * math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi),
        -12.0,
        12.0,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    return float(val)


def verify_section3_mechanics(suite: VerificationSuite) -> dict:
    """Verify Section 3 EMA-to-HB scaling, RowNorm tangent, NMDA gate monotonicity, and rho_max clamp."""
    sec = "Sec3_Mechanics"
    beta, c_sym, e_max = sp.symbols("beta c e_max", positive=True)

    # 1. EMA vs Heavy-Ball unrolling ratio
    deltas = [sp.Symbol(f"d_{i}") for i in range(6)]
    v_hb = sp.Integer(0)
    v_ema = sp.Integer(0)
    for idx, d_t in enumerate(deltas):
        v_hb = beta * v_hb + d_t
        v_ema = beta * v_ema + (1 - beta) * d_t
        suite.check_symbolic(sec, f"ema_hb_equivalence_step_{idx}", v_ema - (1 - beta) * v_hb, "v_EMA == (1-beta) v_HB")

    eta_max_hb = c_sym * (1 - beta) / e_max
    eta_max_ema = eta_max_hb / (1 - beta)
    suite.check_symbolic(sec, "ema_threshold_cancellation", eta_max_ema - c_sym / e_max, "eta_max^EMA == c / e_max")

    # 2. RowNorm_c first-order Taylor tangent projection in R^3 (spherical unit parameterization)
    d1, d2, d3 = sp.symbols("d1 d2 d3", real=True)
    eps = sp.Symbol("eps", real=True)
    d_vec = sp.Matrix([d1, d2, d3])
    th, ph = sp.symbols("theta phi", real=True)
    b_hat_sph = sp.Matrix([sp.cos(th), sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph)])
    b_sph = c_sym * b_hat_sph
    pert_sph = b_sph + eps * d_vec
    renorm_sph = c_sym * pert_sph / sp.sqrt(pert_sph.dot(pert_sph))
    first_deriv_sph = sp.diff(renorm_sph, eps).subs(eps, 0)
    pi_b_sph = sp.eye(3) - b_hat_sph * b_hat_sph.T
    suite.check_symbolic(
        sec,
        "rownorm_first_order_tangent",
        first_deriv_sph - pi_b_sph * d_vec,
        "d/deps RowNorm_c(B + eps*d)|_0 == Pi_B d",
    )

    # 3. NMDA rational gate strictly positive and monotonically decreasing in dist = |v - thr|
    dist, g0, kap = sp.symbols("dist gamma_0 kappa", positive=True)
    psi_v4 = g0 / (1 + kap * dist) ** 2
    dpsi_ddist = sp.simplify(sp.diff(psi_v4, dist))
    expected_dpsi = -2 * g0 * kap / (1 + kap * dist) ** 3
    suite.check_symbolic(sec, "nmda_gate_derivative", dpsi_ddist - expected_dpsi, "d(psi_v4)/d(dist) < 0 strictly")

    torch.manual_seed(2026)
    d_grid = torch.tensor([0.0, 0.5, 1.0, 2.0, 10.0])
    vals_v4 = smooth_nmda_gate(1.0 + d_grid, 1.0, gain=0.35, steepness=1.2)
    vals_prox = proximity_gate(1.0 + d_grid, 1.0, v_th_scale=1.0, gain=0.3)
    suite.check_bool(
        sec,
        "nmda_vs_prox_positivity",
        bool((vals_v4 > 0).all().item() and (vals_prox[2:] == 0.0).all().item()),
        f"psi_v4(d=10)={vals_v4[-1].item():.6f} > 0 vs prox(d>=1)={vals_prox[2:].tolist()}",
        metrics={"psi_v4_vals": vals_v4.tolist(), "prox_vals": vals_prox.tolist()},
    )

    # 4. Recurrent Frobenius norm clamp verification
    w_small = torch.randn(16, 16) * 0.1
    w_large = torch.randn(16, 16) * 1.0
    rho_max = 2.5
    c_small = w_small * min(1.0, rho_max / float(w_small.norm()))
    c_large = w_large * min(1.0, rho_max / float(w_large.norm()))
    suite.check_close(sec, "rec_norm_below_threshold", float((c_small - w_small).norm()), 0.0, 1e-6, "No shrink when ||W||_F <= rho_max")
    suite.check_close(sec, "rec_norm_above_threshold", float(c_large.norm()), rho_max, 1e-6, "Clamped exactly to rho_max when ||W||_F > rho_max")
    return {"psi_v4_at_d10": float(vals_v4[-1].item())}


def verify_prop1_circularity(suite: VerificationSuite) -> dict:
    """Verify Proposition 1 (Appendix B.1) circular vs. exogenous DDR and crossing time t_c."""
    sec = "Prop1_B1"
    eta_B, eta_W, alpha_eff, psi = sp.symbols("eta_B eta_W alpha_eff psi", positive=True)
    t, b, e_out, w_hat = sp.symbols("t b e_out w_hat", real=True)

    # Circular feedback rule: Delta b^circ = eta_B * (b * e_out) * e_out
    delta_b_circ = eta_B * (b * e_out) * e_out
    delta_p_circ = sp.expand(w_hat * delta_b_circ)
    p = sp.Symbol("p", real=True)
    suite.check_symbolic(sec, "circular_proxy_drift", delta_p_circ.subs(w_hat * b, p) - eta_B * e_out**2 * p, "Delta p^circ = eta_B (e^out)^2 p")
    circ_anti = delta_p_circ.subs({w_hat: 1, b: -1, e_out: 1})
    suite.check_symbolic(sec, "circular_anti_aligned_sign", circ_anti + eta_B, "At w=+1, b=-1, e^out=+1: Delta p^circ = -eta_B < 0")

    # Exogenous DDR feedback rule: w_hat * Delta b^DDR = eta_B * psi * tanh(b * e_out) * e_out * w_hat
    delta_b_ddr = eta_B * psi * sp.tanh(b * e_out) * e_out
    ddr_align = delta_b_ddr.subs({w_hat: 1, b: -1, e_out: 1}) * 1
    suite.check_symbolic(sec, "ddr_anti_aligned_sign", ddr_align + eta_B * psi * sp.tanh(1), "w_hat * Delta b^DDR(b=-1) = -eta_B psi tanh(1)")
    tanh1_num = float(sp.N(sp.tanh(1)))
    suite.check_close(sec, "tanh_1_numeric", tanh1_num, 0.761594156, 1e-8, "tanh(1) approx 0.762")

    # Forward adaptation crossing time t_c under A3
    w_fn = sp.Function("w")(t)
    ode_w = sp.Eq(w_fn.diff(t), eta_W * alpha_eff * psi * (-1) * (+1))  # b=-1, e_out=+1 => dw/dt = -eta_W*alpha_eff*psi
    sol_w = sp.dsolve(ode_w, w_fn, ics={w_fn.subs(t, 0): 1})
    t_cross = sp.solve(sol_w.rhs, t)[0]
    expected_tc = 1 / (eta_W * alpha_eff * psi)
    suite.check_symbolic(sec, "forward_crossing_time", t_cross - expected_tc, "t_c = 1 / (eta_W alpha_eff psi)")
    return {"tanh_1": tanh1_num, "t_cross_symbolic": str(t_cross)}


def verify_thm1_alignment(suite: VerificationSuite) -> dict:
    """Verify Theorem 1 (Appendix B.2) vector calculus, Stein IBP, 1^perp invariance, and 4M Monte Carlo."""
    sec = "Thm1_B2"
    t, r_sym, c_sym = sp.symbols("t r c", positive=True)
    theta, phi = sp.symbols("theta phi", real=True)
    sigma0, sigmas, eta_W, eta_B, alpha_eff, psi, kappa_bar = sp.symbols(
        "sigma_0 sigma_s eta_W eta_B alpha_eff psi kappa_bar", positive=True
    )

    # 1. Quotient rule for W_hat(t) and Leibniz rule for P(t) = <B(t), W_hat(t)>
    W1, W2, W3 = [sp.Function(f"W{k}")(t) for k in (1, 2, 3)]
    B1, B2, B3 = [sp.Function(f"B{k}")(t) for k in (1, 2, 3)]
    W_vec = sp.Matrix([W1, W2, W3])
    B_vec = sp.Matrix([B1, B2, B3])
    r_expr = sp.sqrt(W_vec.dot(W_vec))
    W_hat = W_vec / r_expr
    W_dot = W_vec.diff(t)
    dWhat_lhs = W_hat.diff(t)
    dWhat_rhs = (sp.eye(3) - W_hat * W_hat.T) * W_dot / r_expr
    suite.check_symbolic(sec, "quotient_rule_What", dWhat_lhs - dWhat_rhs, "d(W_hat)/dt == (I - W_hat W_hat^T) W_dot / r")

    P_t = B_vec.dot(W_hat)
    dP_leibniz = B_vec.diff(t).dot(W_hat) + B_vec.dot(W_hat.diff(t))
    suite.check_symbolic(sec, "leibniz_product_rule", P_t.diff(t) - dP_leibniz, "dP/dt == <B_dot, W_hat> + <B, W_hat_dot>")

    # 2. Forward and feedback terms in spherical frame aligned with W_hat = [1, 0, 0]
    W_hat_e1 = sp.Matrix([1, 0, 0])
    B_sph = c_sym * sp.Matrix([sp.cos(theta), sp.sin(theta) * sp.cos(phi), sp.sin(theta) * sp.sin(phi)])
    B_hat_sph = B_sph / c_sym
    P_sph = B_sph.dot(W_hat_e1)
    B_perp = B_sph - P_sph * W_hat_e1
    Sigma_e = sigma0**2 * sp.eye(3) + sigmas**2 * (W_hat_e1 * W_hat_e1.T)
    suite.check_symbolic(sec, "B_perp_norm_sq", B_perp.dot(B_perp) - c_sym**2 * sp.sin(theta) ** 2, "||B_perp||^2 == c^2 sin^2(theta)")
    suite.check_symbolic(
        sec,
        "Sigma_e_B_decomposition",
        Sigma_e * B_sph - ((sigma0**2 + sigmas**2) * P_sph * W_hat_e1 + sigma0**2 * B_perp),
        "Sigma_e B == (sigma_0^2 + sigma_s^2) P W_hat + sigma_0^2 B_perp",
    )
    proj_Sigma_B = (sp.eye(3) - W_hat_e1 * W_hat_e1.T) * (Sigma_e * B_sph)
    suite.check_symbolic(sec, "proj_W_Sigma_e_B", proj_Sigma_B - sigma0**2 * B_perp, "(I - W_hat W_hat^T) Sigma_e B == sigma_0^2 B_perp")

    A_sym = eta_W * alpha_eff * sigma0**2 * c_sym**2 / r_sym
    forward_term = (eta_W * alpha_eff * psi / r_sym) * B_sph.dot(proj_Sigma_B)
    suite.check_symbolic(sec, "forward_drift_term", forward_term - psi * A_sym * sp.sin(theta) ** 2, "E<B, dW_hat/dt> == psi A sin^2(theta)")

    # Feedback term with Pi_B = I - B_hat B_hat^T
    Pi_B = sp.eye(3) - B_hat_sph * B_hat_sph.T
    feedback_vec = eta_B * psi * kappa_bar * (Pi_B * Sigma_e * B_sph)
    suite.check_symbolic(sec, "feedback_sigma0_cancellation", Pi_B * (sigma0**2 * B_sph), "Pi_B (sigma_0^2 B) == 0")
    feedback_term = feedback_vec.dot(W_hat_e1)
    suite.check_symbolic(
        sec,
        "feedback_drift_term",
        feedback_term - eta_B * psi * kappa_bar * sigmas**2 * sp.sin(theta) ** 2 * P_sph,
        "E<dB/dt, W_hat> == eta_B psi kappa_bar sigma_s^2 sin^2(theta) P",
    )

    total_drift = forward_term + feedback_term
    expected_drift = psi * sp.sin(theta) ** 2 * (A_sym + eta_B * kappa_bar * sigmas**2 * P_sph)
    suite.check_symbolic(sec, "total_drift_eq15", total_drift - expected_drift, "Eq. (15) exact match")

    # Basin threshold P > P^* = -A / (eta_B * kappa_bar * sigma_s^2)
    P_var = sp.Symbol("P", real=True)
    P_star = sp.solve(sp.Eq(A_sym + eta_B * kappa_bar * sigmas**2 * P_var, 0), P_var)[0]
    global_basin_cond = sp.simplify(sp.solve(sp.Eq(P_star, -c_sym), eta_W)[0] * (alpha_eff * sigma0**2 * c_sym) - r_sym * eta_B * kappa_bar * sigmas**2)
    suite.check_symbolic(sec, "global_basin_threshold", global_basin_cond, "P^* <= -c iff eta_W alpha_eff sigma_0^2 c >= r eta_B kappa_bar sigma_s^2")

    # 3. Symbolic Stein Gaussian IBP on polynomial basis u^3 & exp(-u^2/(2 v)) and quadrature on tanh(u)
    u_var = sp.Symbol("u", real=True)
    v_u = sp.Symbol("v_u", positive=True)
    gauss_pdf = sp.exp(-(u_var**2) / (2 * v_u)) / sp.sqrt(2 * sp.pi * v_u)
    poly_test = u_var**3 + 2 * u_var
    lhs_ibp = sp.integrate(u_var * poly_test * gauss_pdf, (u_var, -sp.oo, sp.oo))
    rhs_ibp = v_u * sp.integrate(sp.diff(poly_test, u_var) * gauss_pdf, (u_var, -sp.oo, sp.oo))
    suite.check_symbolic(sec, "stein_ibp_polynomial", lhs_ibp - rhs_ibp, "E[u f(u)] == v_u E[f'(u)]")

    # Adaptive quadrature Stein identity check for f(u) = tanh(u) across multiple variances
    max_stein_err = 0.0
    norm_c = 1.0 / math.sqrt(2.0 * math.pi)
    for var_val in (0.1, 0.5, 1.5, 3.0):
        sd = math.sqrt(var_val)
        e_uf, _ = integrate.quad(
            lambda x: (sd * x) * math.tanh(sd * x) * norm_c * math.exp(-0.5 * x * x),
            -12.0,
            12.0,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        e_vfp = var_val * _gauss_hermite_kappa(var_val)
        max_stein_err = max(max_stein_err, abs(e_uf - e_vfp))
    suite.check_close(sec, "stein_ibp_tanh_quadrature", max_stein_err, 0.0, 1e-11, "Adaptive Gaussian Stein identity for tanh(u)")

    # 4. Softmax centered hyperplane 1^perp invariance (K=3)
    ones3 = sp.Matrix([1, 1, 1])
    Pi_perp = sp.eye(3) - (sp.Rational(1, 3)) * (ones3 * ones3.T)
    suite.check_symbolic(sec, "softmax_subspace_projector_idempotent", Pi_perp * Pi_perp - Pi_perp, "Pi_{1^perp}^2 == Pi_{1^perp}")
    # Concrete zero-sum orthonormal frame inside 1^perp
    w_zero = sp.Matrix([1, -1, 0]) / sp.sqrt(2)
    u_zero = sp.Matrix([1, 1, -2]) / sp.sqrt(6)
    b_zero = c_sym * (sp.cos(theta) * w_zero + sp.sin(theta) * u_zero)
    Sigma_zero = sigma0**2 * Pi_perp + sigmas**2 * (w_zero * w_zero.T)
    b_zero_perp = b_zero - b_zero.dot(w_zero) * w_zero
    suite.check_symbolic(sec, "softmax_zero_sum_B_perp", Pi_perp * b_zero_perp - b_zero_perp, "Pi_{1^perp} B_perp == B_perp")
    suite.check_symbolic(sec, "softmax_zero_sum_Sigma_B", Pi_perp * (Sigma_zero * b_zero) - (Sigma_zero * b_zero), "Pi_{1^perp} Sigma_e B == Sigma_e B")

    # 5. Reproducible N = 4,000,000 Monte Carlo cross-check matching Appendix B.2 parameters
    rng = np.random.default_rng(2026)
    n_total = 4_000_000
    chunk = 500_000
    c_val = 0.35
    sig0_val = 0.5
    sigs_val = 1.0
    eta_b_val = eta_w_val = alpha_val = r_val = psi_val = 1.0
    a_val = eta_w_val * alpha_val * (sig0_val**2) * (c_val**2) / r_val
    w_hat_np = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    mc_rows = []
    max_abs_err = 0.0
    for deg in (20, 60, 90, 120, 160):
        rad = math.radians(deg)
        b_np = c_val * np.array([math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)
        b_hat_np = b_np / c_val
        p_val = float(np.dot(b_np, w_hat_np))
        v_u_val = (sig0_val**2) * (c_val**2) + (sigs_val**2) * (p_val**2)
        kappa_exact = _gauss_hermite_kappa(v_u_val)
        drift_closed = psi_val * (math.sin(rad) ** 2) * (a_val + eta_b_val * kappa_exact * (sigs_val**2) * p_val)
        fb_closed = eta_b_val * psi_val * kappa_exact * (sigs_val**2) * (math.sin(rad) ** 2) * p_val

        sum_w = 0.0
        sum_b = 0.0
        n_chunks = n_total // chunk
        for _ in range(n_chunks):
            z = rng.standard_normal((chunk, 3), dtype=np.float64)
            # e = sigma_0 * z + sigma_s * z_extra * w_hat (using z[:,0]*sigs + sig0*z0 => exact var sig0^2 + sigs^2 on axis 0!)
            # Cleaner exact Sigma_e: independent standard normal e_iso and independent signal component along w_hat
            e = sig0_val * z
            e[:, 0] += sigs_val * rng.standard_normal(chunk)
            u = e @ b_np  # [chunk]
            # Forward inner product: <B, (I - w_hat w_hat^T) (u e)> * eta_W * alpha * psi / r
            ue = u[:, None] * e
            w_hat_dot = ue.copy()
            w_hat_dot[:, 0] = 0.0  # (I - w_hat w_hat^T)
            sum_w += float(np.sum((eta_w_val * alpha_val * psi_val / r_val) * (w_hat_dot @ b_np)))
            # Feedback inner product: <(I - b_hat b_hat^T) (tanh(u) e), w_hat>
            th_e = np.tanh(u)[:, None] * e
            b_dot = th_e - np.outer(th_e @ b_hat_np, b_hat_np)
            sum_b += float(np.sum(eta_b_val * psi_val * (b_dot @ w_hat_np)))

        mc_w = sum_w / n_total
        mc_b = sum_b / n_total
        mc_tot = mc_w + mc_b
        err = abs(mc_tot - drift_closed)
        max_abs_err = max(max_abs_err, err)
        mc_rows.append(
            {
                "theta_deg": deg,
                "mc_total": mc_tot,
                "closed_total": drift_closed,
                "mc_feedback": mc_b,
                "closed_feedback": fb_closed,
                "mc_forward": mc_w,
                "kappa_bar": kappa_exact,
                "abs_err": err,
            }
        )

    suite.check_close(
        sec,
        "monte_carlo_4M_max_error",
        max_abs_err,
        0.0,
        5e-4,
        f"4x10^6 MC across 5 angles (20 deg: {mc_rows[0]['mc_total']:.5f} vs {mc_rows[0]['closed_total']:.5f}; "
        f"120 deg: {mc_rows[3]['mc_total']:.5f} vs {mc_rows[3]['closed_total']:.5f})",
        metrics={"rows": mc_rows},
    )
    return {"mc_rows": mc_rows, "max_abs_err": max_abs_err}


def verify_thm2_lyapunov(suite: VerificationSuite) -> dict:
    """Verify Theorem 2 (Appendix B.3) tangent projector, flow derivatives, and tan(theta/2) decay."""
    sec = "Thm2_B3"
    t, c_sym, A_sym, eta_B, kappa_bar, sigmas, psi = sp.symbols("t c A eta_B kappa_bar sigma_s psi", positive=True)
    theta, phi = sp.symbols("theta phi", real=True)

    # 1. Orthogonal projector Pi_B properties and c d(B_hat)/dt = Pi_B B_dot_raw
    b_hat = sp.Matrix([sp.cos(theta), sp.sin(theta) * sp.cos(phi), sp.sin(theta) * sp.sin(phi)])
    Pi_B = sp.eye(3) - b_hat * b_hat.T
    suite.check_symbolic(sec, "pi_b_symmetry", Pi_B.T - Pi_B, "Pi_B^T == Pi_B")
    suite.check_symbolic(sec, "pi_b_idempotency", Pi_B * Pi_B - Pi_B, "Pi_B^2 == Pi_B")
    suite.check_symbolic(sec, "pi_b_kernel", b_hat.T * Pi_B, "B_hat^T Pi_B == 0")

    # 2. V(theta) = 1 - P/c and flow equilibrium linearization
    V_th = 1 - sp.cos(theta)
    suite.check_symbolic(sec, "dV_dtheta", sp.diff(V_th, theta) - sp.sin(theta), "dV/dtheta == sin(theta)")

    g_th = (psi / c_sym) * (A_sym + eta_B * kappa_bar * sigmas**2 * c_sym * sp.cos(theta))
    f_th = -g_th * sp.sin(theta)
    df_dth = sp.diff(f_th, theta)
    suite.check_symbolic(
        sec,
        "equilibrium_deriv_zero",
        df_dth.subs(theta, 0) + (psi / c_sym) * (A_sym + eta_B * kappa_bar * sigmas**2 * c_sym),
        "f'(0) == -(psi/c)(A + eta_B kappa_bar sigma_s^2 c) < 0",
    )
    suite.check_symbolic(
        sec,
        "equilibrium_deriv_pi",
        df_dth.subs(theta, sp.pi) - (psi / c_sym) * (A_sym - eta_B * kappa_bar * sigmas**2 * c_sym),
        "f'(pi) == +(psi/c)(A - eta_B kappa_bar sigma_s^2 c)",
    )

    # 3. Exact derivative of ln(tan(theta/2))
    d_lntan = sp.diff(sp.ln(sp.tan(theta / 2)), theta)
    # Use half-angle identity symbolically via rewrite(sin/cos)
    suite.check_symbolic(sec, "ln_tan_half_deriv", sp.simplify(d_lntan - 1 / sp.sin(theta)), "d/dtheta ln(tan(theta/2)) == 1/sin(theta)")

    # 4. RK4 integration of full nonlinear ODE vs analytical comparison envelope
    psi_v, c_v, A_v, eb_v, kb_v, ss_v = 0.35, 0.35, 0.08, 0.15, 0.85, 1.0
    th0 = 2.4  # ~137.5 deg inside basin since P* = -0.08/(0.15*0.85) = -0.627 < P0 = 0.35*cos(2.4) = -0.258
    P0 = c_v * math.cos(th0)
    P_star = -A_v / (eb_v * kb_v * ss_v**2)
    g_min = (psi_v / c_v) * (A_v + eb_v * kb_v * ss_v**2 * P0)
    dt = 0.05
    th_curr = th0
    max_envelope_violation = -1.0
    for step in range(2500):
        t_curr = step * dt
        bound = math.tan(th0 / 2.0) * math.exp(-g_min * t_curr)
        actual = math.tan(th_curr / 2.0)
        max_envelope_violation = max(max_envelope_violation, actual - bound - 1e-12)
        def rhs(th_x: float) -> float:
            return -(psi_v / c_v) * (A_v + eb_v * kb_v * ss_v**2 * c_v * math.cos(th_x)) * math.sin(th_x)
        k1 = rhs(th_curr)
        k2 = rhs(th_curr + 0.5 * dt * k1)
        k3 = rhs(th_curr + 0.5 * dt * k2)
        k4 = rhs(th_curr + dt * k3)
        th_curr += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    suite.check_bool(
        sec,
        "rk4_comparison_envelope",
        P0 > P_star and g_min > 0.0 and max_envelope_violation <= 0.0 and th_curr < 1e-3,
        f"P0={P0:.4f} > P*={P_star:.4f}, final theta={th_curr:.3e} rad, max bound excess={max_envelope_violation:.3e}",
        metrics={"P0": P0, "P_star": P_star, "g_min": g_min, "final_theta": th_curr},
    )
    return {"g_min_demo": g_min, "final_theta": th_curr}


def verify_thm3_momentum(suite: VerificationSuite) -> dict:
    """Verify Theorem 3 (Appendix B.4) induction unrolling, contraction threshold, and softmax safety margin."""
    sec = "Thm3_B4"
    beta, t_sym, c_sym, eta_B, e_max = sp.symbols("beta t c eta_B e_max", positive=True)
    # 1. Exact geometric sum and infinite limit
    k = sp.Symbol("k", integer=True, nonnegative=True)
    n_int = sp.Symbol("n", integer=True, positive=True)
    geom_sum = sp.summation(beta**k, (k, 0, n_int - 1))
    geom_nondegenerate = geom_sum.args[-1][0] if isinstance(geom_sum, sp.Piecewise) else geom_sum
    suite.check_symbolic(sec, "finite_geometric_sum", (1 - beta) * sp.simplify(geom_nondegenerate) - (1 - beta**n_int), "sum beta^k == (1-beta^n)/(1-beta) for beta < 1")

    beta_lt1 = sp.Symbol("beta_lt1", positive=True)
    # Numerically check Cauchy-Schwarz threshold & exact Theorem 3 constants
    p1, p2, p3 = sp.symbols("p1 p2 p3", nonnegative=True)
    # Cross-entropy error wrt target e_1 = [1, 0, 0]: ||p - e_1||^2 = (1 - p1)^2 + p2^2 + p3^2
    # Subject to p1 = 1 - p2 - p3 => 2(1 - p1)^2 - ||p - e_1||^2 = 2 p2 p3 >= 0!
    err_sq = (p1 - 1) ** 2 + p2**2 + p3**2
    gap_bound = sp.expand((2 * (1 - p1) ** 2 - err_sq).subs(p1, 1 - p2 - p3))
    suite.check_symbolic(sec, "softmax_gradient_l2_bound_algebra", gap_bound - 2 * p2 * p3, "2(1-p1)^2 - ||p - e1||^2 == 2*p2*p3 >= 0")

    # Numerical check across exact paper constants
    eta_max_v3 = 0.10 * (1.0 - 0.85) / 0.10
    eta_max_ema_c01 = 0.10 / 0.10
    eta_max_ema_c04 = 0.40 / 0.10
    gamma0 = 0.35
    e_max_ce = gamma0 * math.sqrt(2.0)
    eta_max_ema_ce = 0.40 / e_max_ce
    safety_margin_91 = eta_max_ema_ce / 0.15

    suite.check_close(sec, "v3_eta_max", eta_max_v3, 0.15, 1e-12, "Canonical v3 eta_max = 0.15 (30x above 0.005)")
    suite.check_close(sec, "v3_margin_30x", eta_max_v3 / 0.005, 30.0, 1e-12, "Canonical v3 margin = 30.0x")
    suite.check_close(sec, "ema_c01_c04", eta_max_ema_c01, 1.0, 1e-12, "EMA c=0.10 threshold = 1.0")
    suite.check_close(sec, "ema_c04", eta_max_ema_c04, 4.0, 1e-12, "EMA c=0.40 threshold = 4.0")
    suite.check_close(sec, "worst_case_ce_emax", e_max_ce, 0.4949747468, 1e-9, "gamma_0 * sqrt(2) approx 0.495")
    suite.check_close(sec, "worst_case_ema_threshold", eta_max_ema_ce, 0.8081220356, 1e-9, "c / (gamma_0 * sqrt(2)) approx 0.808")
    suite.check_bool(
        sec,
        "safety_margin_91_gt_5_3x",
        safety_margin_91 > 5.3,
        f"project_9_1 safety margin = {safety_margin_91:.4f}x > 5.3x",
        metrics={"safety_margin_91": safety_margin_91, "e_max_ce": e_max_ce, "eta_max_ema_ce": eta_max_ema_ce},
    )
    return {"e_max_ce": e_max_ce, "eta_max_ema_ce": eta_max_ema_ce, "safety_margin_91": safety_margin_91}


def verify_thm4_anti_lockout(suite: VerificationSuite) -> dict:
    """Verify Theorem 4 (Appendix B.5) LIF geometric excursion bounds (multiplicative & subtractive) & uniform psi_min."""
    sec = "Thm4_B5"
    alpha_m, I_max, thr = sp.symbols("alpha_m I_max thr", positive=True)
    # 1. Subtractive reset algebra check (Remark in Appendix B.5 line 276)
    sub_asymp_v = ((1 - alpha_m) * I_max + thr) / (1 - alpha_m)
    sub_v_minus_thr = sp.simplify(sub_asymp_v + thr)
    expected_sub_bound = I_max + ((2 - alpha_m) / (1 - alpha_m)) * thr
    suite.check_symbolic(sec, "subtractive_lif_excursion_bound", sub_v_minus_thr - expected_sub_bound, "I_max + ((2-alpha_m)/(1-alpha_m))*thr")

    # 2. Adversarial random simulation of BOTH multiplicative lif_step and subtractive LIF over 200 trials x T=50
    rng = np.random.default_rng(2026)
    max_mult_ratio = 0.0
    max_sub_ratio = 0.0
    min_psi_ratio = 1e9
    gamma0, kappa = 0.35, 1.2
    alpha_val = 0.90
    rho_max = 2.5

    for _ in range(200):
        n_in, n_h = 12, 16
        w_in = torch.randn(n_h, n_in) * 0.4
        w_rec = torch.randn(n_h, n_h) * 0.6
        w_rec = w_rec * min(1.0, rho_max / float(w_rec.norm()))
        thr_vec = torch.empty(n_h).uniform_(0.6, 1.5)
        x_seq = (torch.rand(1, 50, n_in) > 0.4).float()
        x_max = math.sqrt(n_in)
        i_max = float(w_in.norm()) * x_max + rho_max * math.sqrt(n_h)
        v_max_mult = i_max / (1.0 - alpha_val) + float(thr_vec.max())
        psi_min_theory = gamma0 / (1.0 + kappa * v_max_mult) ** 2

        v_m = torch.zeros(1, n_h)
        z_m = torch.zeros(1, n_h)
        v_s = torch.zeros(1, n_h)
        z_s = torch.zeros(1, n_h)
        v_max_sub_max = i_max + ((2.0 - alpha_val) / (1.0 - alpha_val)) * float(thr_vec.max())

        for t_step in range(50):
            cur_m = x_seq[:, t_step, :] @ w_in.t() + z_m @ w_rec.t()
            v_m, z_m = lif_step(v_m, z_m, cur_m, alpha_val, thr_vec)
            psi_m = smooth_nmda_gate(v_m, thr_vec, gain=gamma0, steepness=kappa)
            dev_m = float((v_m - thr_vec).abs().max())
            max_mult_ratio = max(max_mult_ratio, dev_m / v_max_mult)
            min_psi_ratio = min(min_psi_ratio, float(psi_m.min()) / psi_min_theory)

            cur_s = x_seq[:, t_step, :] @ w_in.t() + z_s @ w_rec.t()
            v_s = alpha_val * v_s + (1.0 - alpha_val) * cur_s - thr_vec * z_s
            z_s = (v_s >= thr_vec).float()
            dev_s = float((v_s - thr_vec).abs().max())
            max_sub_ratio = max(max_sub_ratio, dev_s / v_max_sub_max)

    suite.check_bool(
        sec,
        "adversarial_mult_lif_bound",
        max_mult_ratio <= 1.0 and min_psi_ratio >= 1.0,
        f"max(|v-thr|/V_max)={max_mult_ratio:.4f} <= 1, min(psi_v4/psi_min)={min_psi_ratio:.4f} >= 1",
        metrics={"max_mult_ratio": max_mult_ratio, "min_psi_ratio": min_psi_ratio},
    )
    suite.check_bool(
        sec,
        "adversarial_subtractive_lif_bound",
        max_sub_ratio <= 1.0,
        f"max(|v_sub-thr|/V_max_sub)={max_sub_ratio:.4f} <= 1",
        metrics={"max_sub_ratio": max_sub_ratio},
    )
    return {"max_mult_ratio": max_mult_ratio, "min_psi_ratio": min_psi_ratio, "max_sub_ratio": max_sub_ratio}


def verify_prop2_oja_anchor(suite: VerificationSuite) -> dict:
    """Verify Proposition 2 (Appendix B.6) 4x3 Riccati ODE, Lyapunov trace identity, RowNorm infeasibility, and anchor."""
    sec = "Prop2_B6"
    # 1. Exact symbolic 4x3 matrix calculus check
    n_rows, k_cols = 4, 3
    B = sp.Matrix(n_rows, k_cols, lambda i, j: sp.Symbol(f"b_{i}_{j}", real=True))
    D = sp.Matrix(n_rows, k_cols, lambda i, j: sp.Symbol(f"d_{i}_{j}", real=True))
    G = B.T * B
    S = B.T * D
    B_dot = D - B * (D.T * B)
    G_dot = B_dot.T * B + B.T * B_dot
    riccati_rhs = S * (sp.eye(k_cols) - G) + (sp.eye(k_cols) - G) * S.T
    suite.check_symbolic(sec, "oja_riccati_ode_4x3", G_dot - riccati_rhs, "dG/dt == S(I_K - G) + (I_K - G) S^T (exact 4x3)")

    E = sp.eye(k_cols) - G
    dL_dt = (E * (-G_dot)).trace()  # d/dt (1/2 Tr(E^2)) = Tr(E * (-G_dot)) because E is symmetric!
    expected_dL = -(E * (S + S.T) * E).trace()
    suite.check_symbolic(sec, "oja_frobenius_lyapunov_4x3", dL_dt - expected_dL, "dL_Oja/dt == -Tr(E (S + S^T) E) (exact 4x3)")

    # 2. Numerical Gaussian unconstrained Oja ODE local attraction check near G = I_3
    rng = np.random.default_rng(2026)
    Sigma_e = np.array([[0.8, 0.2, 0.0], [0.2, 0.5, 0.1], [0.0, 0.1, 0.4]])
    q_orth, _ = np.linalg.qr(rng.standard_normal((6, 3)))
    B_num = q_orth + 0.15 * rng.standard_normal((6, 3))
    losses = []
    for _ in range(600):
        G_n = B_num.T @ B_num
        E_n = np.eye(3) - G_n
        losses.append(0.5 * float(np.sum(E_n**2)))
        # Expected unconstrained Oja drift using Gaussian mean field kappa=0.6, psi=0.35
        Delta_exp = 0.35 * 0.6 * (B_num @ Sigma_e)
        B_dot_num = Delta_exp - B_num @ (Delta_exp.T @ B_num)
        B_num = B_num + 0.08 * B_dot_num
    suite.check_bool(
        sec,
        "unconstrained_oja_local_attraction",
        losses[-1] < 1e-6 and losses[-1] < losses[0],
        f"Unconstrained Oja L_Oja drops from {losses[0]:.4f} to {losses[-1]:.2e}",
        metrics={"L_init": losses[0], "L_final": losses[-1]},
    )

    # 3. Exact RowNorm_c Gram trace values in 9.2 (K=10) and 9.3 (K=20)
    traces_92 = [n * (0.12**2) for n in (128, 96, 64)]
    traces_93 = [n * (0.12**2) for n in (128, 64)]
    suite.check_close(sec, "trace_9_2_max", traces_92[0], 1.8432, 1e-12, "9.2 L=3 traces [1.8432, 1.3824, 0.9216] << K=10")
    suite.check_close(sec, "trace_9_2_min", traces_92[2], 0.9216, 1e-12, "9.2 final trace 0.9216")
    suite.check_close(sec, "trace_9_3_0", traces_93[0], 1.8432, 1e-12, "9.3 L=2 trace[0] = 1.8432 << K=20")

    # 4. Exact elastic anchor T-step unrolling & fixed-point relation
    lam_a, eta_B_s, B0_s, v_bar_s = sp.symbols("lambda_a eta_B B_0 v_bar", real=True)
    v_seq = [sp.Symbol(f"v_{tau}") for tau in range(5)]
    B_curr = B0_s
    for tau, v_tau in enumerate(v_seq):
        B_tilde = (1 - lam_a) * (B_curr + eta_B_s * v_tau) + lam_a * B0_s
        T_step = tau + 1
        closed_unroll = B0_s + sum(((1 - lam_a) ** (T_step - k_tau)) * eta_B_s * v_seq[k_tau] for k_tau in range(T_step))
        suite.check_symbolic(sec, f"anchor_unroll_T_{T_step}", B_tilde - closed_unroll, "Exact linear impulse-response unrolling")
        B_curr = B_tilde

    B_star = B0_s + ((1 - lam_a) / lam_a) * eta_B_s * v_bar_s
    step_at_star = (1 - lam_a) * (B_star + eta_B_s * v_bar_s) + lam_a * B0_s
    suite.check_symbolic(sec, "anchor_fixed_point", step_at_star - B_star, "Fixed point B_* satisfies anchor update")

    # 5. Trace-normalized Oja (oja_scale_mode="tr_norm": I_K - G / Tr(G)) guarantees PSD non-inversion across ANY (n_l, c, K)
    eigs_tr_norm = {}
    max_neg_legacy = 0.0
    min_tr_norm_eig = 1.0
    for tag, (nl_t, k_t, c_t) in [("SCFD_128x20", (128, 20, 0.12)), ("K2_SHD_256x20", (256, 20, 0.35)), ("XOR_20x2", (20, 2, 0.40))]:
        B_t = row_normalize(torch.randn(nl_t, k_t, generator=torch.Generator().manual_seed(42)), c_t)
        G_t = (B_t.t() @ B_t).numpy()
        lams = np.linalg.eigvalsh(G_t)
        tr_t = float(nl_t * (c_t ** 2))
        tr_norm_mults = 1.0 - lams / tr_t
        legacy_mults = 1.0 - lams
        min_tr_norm_eig = min(min_tr_norm_eig, float(tr_norm_mults.min()))
        max_neg_legacy = min(max_neg_legacy, float(legacy_mults.min()))
        eigs_tr_norm[tag] = {"tr_G": tr_t, "legacy_min_mult": float(legacy_mults.min()), "tr_norm_min_mult": float(tr_norm_mults.min())}
    suite.check_bool(
        sec,
        "oja_tr_norm_psd_guarantee",
        min_tr_norm_eig >= 0.0 and max_neg_legacy < -0.5,
        f"tr_norm guarantees min(1 - lam/Tr(G)) = {min_tr_norm_eig:.4f} >= 0 across wide/binary regimes (legacy hits {max_neg_legacy:.3f} on wide K2)",
        metrics=eigs_tr_norm,
    )
    return {"traces_92": traces_92, "traces_93": traces_93, "oja_L_final": losses[-1], "eigs_tr_norm": eigs_tr_norm}


def verify_thm5_covariant(suite: VerificationSuite) -> dict:
    """Verify Theorem 2 (Appendix B.7) symbolic lower bound, P_cov^*, Bessel centering, MC, and live PyTorch sign-flip."""
    sec = "Thm5_B7"
    c_sym, r_sym, theta, phi = sp.symbols("c r theta phi", real=True)
    alpha_cov, s_cov, sigz2, eta_B, psi, kappa_bar, sigmas, A_sym = sp.symbols(
        "alpha_cov s_cov sigma_z2 eta_B psi kappa_bar sigma_s A", positive=True
    )

    # 1. Spherical tangent inner products with arbitrary off-diagonal vector c_vec in R^3
    W_hat = sp.Matrix([1, 0, 0])
    B_hat = sp.Matrix([sp.cos(theta), sp.sin(theta) * sp.cos(phi), sp.sin(theta) * sp.sin(phi)])
    Pi_B = sp.eye(3) - B_hat * B_hat.T
    c1, c2, c3 = sp.symbols("c1 c2 c3", real=True)
    c_vec = sp.Matrix([c1, c2, c3])

    pi_W_hat = Pi_B * W_hat
    suite.check_symbolic(sec, "cov_tangent_norm_sq", pi_W_hat.dot(pi_W_hat) - sp.sin(theta) ** 2, "||Pi_B W_hat||^2 == sin^2(theta)")
    suite.check_symbolic(sec, "cov_tangent_dot_What", pi_W_hat.dot(W_hat) - sp.sin(theta) ** 2, "<Pi_B W_hat, W_hat> == sin^2(theta)")

    # Expanded basin P_cov^* with c_vec = 0
    P_var = sp.Symbol("P", real=True)
    drift_eq_cov = psi * A_sym + eta_B * alpha_cov * s_cov * sigz2 * r_sym + eta_B * psi * kappa_bar * sigmas**2 * P_var
    P_cov_star = sp.solve(sp.Eq(drift_eq_cov, 0), P_var)[0]
    P_star = -A_sym / (eta_B * kappa_bar * sigmas**2)
    expected_shift = -(alpha_cov * s_cov * sigz2 * r_sym) / (psi * kappa_bar * sigmas**2)
    suite.check_symbolic(sec, "p_cov_star_eta_independent_shift", (P_cov_star - P_star) - expected_shift, "P_cov^* - P^* independent of eta_B")

    # 2. Finite-batch centering Bessel factor (B-1)/B when only y is centered (uncentered z_tilde)
    z_list = [sp.Symbol(f"z_{b}") for b in range(4)]
    y_list = [sp.Symbol(f"y_{b}") for b in range(4)]
    y_mean = sum(y_list) / 4
    cov_sample = sum(z_list[b] * (y_list[b] - y_mean) for b in range(4)) / 4
    z_mean = sum(z_list) / 4
    cov_centered_both = sum((z_list[b] - z_mean) * (y_list[b] - y_mean) for b in range(4)) / 4
    suite.check_symbolic(sec, "bessel_uncentered_z_equivalence", cov_sample - cov_centered_both, "1/B sum z_b (y_b - y_bar) == sample Cov(z, y) identically")

    # 3. Monte Carlo check of Theorem 2 covariant drift (zero c_j vs nonzero c_j dead-zone, plus finite B=16 Bessel)
    rng = np.random.default_rng(2026)
    c_val, r_val, sigz2_val = 0.35, 1.4, 0.8
    s_cov_val = 0.9
    eta_b_val, alpha_cov_val = 0.15, 0.25
    psi_cov = 0.35
    w_eff_j = r_val * np.array([1.0, 0.0, 0.0])

    # Part A: c_j = 0 across hemispheres including negative alignment theta = 120 deg, 160 deg
    n_mc = 409_600  # divisible by both 256 and 16
    cov_mc_rows = []
    max_cov_err = 0.0
    for deg in (20, 60, 90, 120, 140, 160):
        rad = math.radians(deg)
        b_hat_np = np.array([math.cos(rad), math.sin(rad), 0.0])
        # Simulate z_tilde = psi_cov * dz with mean offset mu_z = 0.3 (testing centering invariance!)
        dz = 0.3 + rng.standard_normal(n_mc) * math.sqrt(sigz2_val / psi_cov)
        ztilde = psi_cov * dz
        eta_perp = rng.standard_normal((n_mc, 3)) * 0.4
        dy = dz[:, None] * w_eff_j[None, :] + eta_perp
        # Process in chunks of B=256 and B=16 to confirm (B-1)/B Bessel factor
        dy_256 = dy.reshape(-1, 256, 3)
        dy_256 = dy_256 - dy_256.mean(axis=1, keepdims=True)
        zt_256 = ztilde.reshape(-1, 256, 1)
        mean_cov_vec = np.mean(zt_256 * dy_256, axis=(0, 1))
        tangent_proj = mean_cov_vec - np.dot(mean_cov_vec, b_hat_np) * b_hat_np
        actual_drift = eta_b_val * alpha_cov_val * s_cov_val * float(tangent_proj[0])  # dot w_hat=[1,0,0]
        bessel_256 = 255.0 / 256.0
        expected_drift = eta_b_val * alpha_cov_val * s_cov_val * bessel_256 * sigz2_val * r_val * (math.sin(rad) ** 2)
        err = abs(actual_drift - expected_drift)
        max_cov_err = max(max_cov_err, err)

        # Also check B=16 Bessel scaling ratio
        dy_16 = dy.reshape(-1, 16, 3)
        dy_16 = dy_16 - dy_16.mean(axis=1, keepdims=True)
        mean_cov_16 = np.mean(ztilde.reshape(-1, 16, 1) * dy_16, axis=(0, 1))
        tan_16 = mean_cov_16 - np.dot(mean_cov_16, b_hat_np) * b_hat_np
        actual_16 = eta_b_val * alpha_cov_val * s_cov_val * float(tan_16[0])
        expected_16 = eta_b_val * alpha_cov_val * s_cov_val * (15.0 / 16.0) * sigz2_val * r_val * (math.sin(rad) ** 2)

        cov_mc_rows.append(
            {
                "theta_deg": deg,
                "actual_drift_B256": actual_drift,
                "expected_drift_B256": expected_drift,
                "actual_drift_B16": actual_16,
                "expected_drift_B16": expected_16,
            }
        )

    suite.check_close(
        sec,
        "mc_covariant_decorrelated_b256",
        max_cov_err,
        0.0,
        2e-3,
        f"Decorrelated MC covariant drift strictly >0 at theta=160 deg ({cov_mc_rows[-1]['actual_drift_B256']:.5f} vs {cov_mc_rows[-1]['expected_drift_B256']:.5f})",
        metrics={"rows": cov_mc_rows},
    )
    max_cov_err_16 = max(abs(r["actual_drift_B16"] - r["expected_drift_B16"]) for r in cov_mc_rows)
    suite.check_close(
        sec,
        "mc_covariant_bessel_b16",
        max_cov_err_16,
        0.0,
        2e-3,
        f"Finite-batch B=16 Bessel (15/16) covariant scaling (max err={max_cov_err_16:.4e})",
    )

    # Part B: Non-zero adverse off-diagonal c_j proving Cauchy-Schwarz lower bound and polar dead-zone
    # Set c_vec = [0, -c_mag, 0] so Pi_B W_hat = sin(theta)*[-cos(theta), 1, 0]? Check dot(Pi_B W_hat, c_vec) at phi=0:
    # At B_hat = [cos, sin, 0], W_hat = [1, 0, 0]: Pi_B W_hat = [1 - cos^2, -cos*sin, 0] = sin(theta)*[sin(theta), -cos(theta), 0].
    # Thus adversarial c_vec in tangent plane at theta=160 deg points opposite Pi_B W_hat: sin(160) = 0.342 < 0.50!
    c_ratio = 0.50  # dead zone when sin(theta) < 0.50 (theta < 30 deg or theta > 150 deg)
    c_mag = c_ratio * sigz2_val * r_val
    max_bound_fail = 0
    for deg in (20, 120, 160):
        rad = math.radians(deg)
        b_hat_np = np.array([math.cos(rad), math.sin(rad), 0.0])
        tan_dir = np.array([math.sin(rad), -math.cos(rad), 0.0])  # unit tangent vector along Pi_B W_hat
        c_vec_adv = -c_mag * tan_dir  # maximally opposes Pi_B W_hat
        cov_vec = sigz2_val * r_val * np.array([1.0, 0.0, 0.0]) + c_vec_adv
        tangent_val = float(np.dot(cov_vec - np.dot(cov_vec, b_hat_np) * b_hat_np, np.array([1.0, 0.0, 0.0])))
        cs_lower = math.sin(rad) * (sigz2_val * r_val * math.sin(rad) - c_mag)
        if abs(tangent_val - cs_lower) > 1e-12:
            max_bound_fail += 1
        if deg in (20, 160):
            suite.check_bool(
                sec,
                f"polar_deadzone_{deg}deg",
                tangent_val < 0.0 and cs_lower < 0.0,
                f"Inside polar dead-zone (sin={math.sin(rad):.3f} < {c_ratio}), adversarial drift={tangent_val:.4f} < 0",
            )
        else:
            suite.check_bool(
                sec,
                f"outside_deadzone_{deg}deg",
                tangent_val > 0.0 and cs_lower > 0.0,
                f"Outside polar dead-zone (sin={math.sin(rad):.3f} > {c_ratio}), drift={tangent_val:.4f} > 0",
            )
    suite.check_bool(
        sec,
        "cs_lower_bound_exact_equality",
        max_bound_fail == 0,
        "Adversarial tangent vector achieves exact Cauchy-Schwarz lower bound sin(theta)(sigma_z^2 r sin(theta) - ||c||_2)",
    )

    # 4. Live DDRv4RecurrentSNN PyTorch adversarial anti-aligned feedback test (frozen W, eta_W=0)
    def run_live_snn(err_b_weight: float, cov_weight: float) -> tuple[float, float]:
        torch.manual_seed(2026)
        net = DDRv4RecurrentSNN(
            n_in=8,
            hidden_dims=[16],
            n_out=4,
            alpha=0.85,
            feedback_radius=0.35,
            use_leaky_readout=False,
            threshold_lr=0.0,
            seed=2026,
        )
        # Adversarial anti-aligned feedback: B_0 = -row_normalize(W_out^T) + small orthogonal noise (avoid exact unstable antipode pi)
        with torch.no_grad():
            noise_orth = torch.randn_like(net.B_0) * 0.25
            b_adv = row_normalize(-row_normalize(net.w_out.t(), 0.35) + noise_orth, 0.35)
            net.B_0.copy_(b_adv)
            net.B0_0.copy_(b_adv)
        cos_init = net.get_alignment_cosines()[0]
        # Zero-learning-rate optimizer keeps W strictly frozen to isolate B dynamics cleanly!
        frozen_opt = torch.optim.SGD(net.parameters(), lr=0.0)
        gen = torch.Generator().manual_seed(77)
        for _ in range(60):
            # Bursty temporal spikes inducing clear non-stationary innovations
            x = torch.zeros(32, 16, 8)
            y = torch.randint(0, 4, (32,), generator=gen)
            for b_i in range(32):
                # Class-correlated firing burst in t=3..11
                x[b_i, 3:12, (2 * int(y[b_i])) : (2 * int(y[b_i]) + 2)] = 1.0
            x = (x + 0.15 * (torch.rand(32, 16, 8, generator=gen) > 0.7).float()).clamp(0.0, 1.0)
            net.local_train_step(
                x,
                y,
                frozen_opt,
                decision_start=8,
                eta_B=0.20,
                beta=0.85,
                oja_decorrelate=False,
                anchor_decay=0.0,
                use_readout_trace=False,
                depth_scale_lr=False,
                cov_weight=cov_weight,
                err_b_weight=err_b_weight,
            )
        cos_final = net.get_alignment_cosines()[0]
        return cos_init, cos_final

    err_init, err_final = run_live_snn(err_b_weight=1.0, cov_weight=0.0)
    cov_init, cov_final = run_live_snn(err_b_weight=0.0, cov_weight=0.35)
    both_init, both_final = run_live_snn(err_b_weight=1.0, cov_weight=0.35)

    suite.check_bool(
        sec,
        "live_pytorch_err_only_trapped_negative",
        err_init < -0.5 and err_final < 0.0,
        f"Frozen-W err-only DDR stays negative: cos {err_init:+.4f} -> {err_final:+.4f}",
        metrics={"cos_init": err_init, "cos_final": err_final},
    )
    suite.check_bool(
        sec,
        "live_pytorch_cov_only_flips_positive",
        cov_init < -0.5 and cov_final > 0.25,
        f"Frozen-W cov-only flips negative cos to positive: {cov_init:+.4f} -> {cov_final:+.4f}",
        metrics={"cos_init": cov_init, "cos_final": cov_final},
    )
    suite.check_bool(
        sec,
        "live_pytorch_ddr_cov_flips_positive",
        both_init < -0.5 and both_final > 0.25,
        f"Frozen-W DDR v4-Cov flips negative cos to positive: {both_init:+.4f} -> {both_final:+.4f}",
        metrics={"cos_init": both_init, "cos_final": both_final},
    )

    # 5. Multi-layer L=2 live DDRv4RecurrentSNN PyTorch adversarial negative-alignment check
    def run_live_snn_l2(
        err_b_weight: float, cov_weight: float, v_th: float = 0.5
    ) -> tuple[list[float], list[float]]:
        torch.manual_seed(2026)
        net = DDRv4RecurrentSNN(
            n_in=8,
            hidden_dims=[16, 12],
            n_out=4,
            alpha=0.85,
            v_th=v_th,
            feedback_radius=0.35,
            rec_init_scale=0.25,
            use_leaky_readout=False,
            threshold_lr=0.0,
            seed=2026,
        )
        with torch.no_grad():
            w_eff = net.w_out.detach()
            for l_i in range(net.depth - 1, -1, -1):
                b_buf = getattr(net, f"B_{l_i}")
                b0_buf = getattr(net, f"B0_{l_i}")
                noise_orth = torch.randn_like(b_buf) * 0.22
                b_adv = row_normalize(-row_normalize(w_eff.t(), 0.35) + noise_orth, 0.35)
                b_buf.copy_(b_adv)
                b0_buf.copy_(b_adv)
                if l_i > 0:
                    w_eff = w_eff @ net.w_ff[l_i].detach()
        cos_init_l2 = [float(x) for x in net.get_alignment_cosines()]
        frozen_opt = torch.optim.SGD(net.parameters(), lr=0.0)
        gen = torch.Generator().manual_seed(177)
        for _ in range(120):
            x = torch.zeros(32, 16, 8)
            y = torch.randint(0, 4, (32,), generator=gen)
            for b_i in range(32):
                x[b_i, 3:12, (2 * int(y[b_i])) : (2 * int(y[b_i]) + 2)] = 1.0
            x = (x + 0.15 * (torch.rand(32, 16, 8, generator=gen) > 0.7).float()).clamp(0.0, 1.0)
            net.local_train_step(
                x,
                y,
                frozen_opt,
                decision_start=8,
                eta_B=0.25,
                beta=0.85,
                oja_decorrelate=False,
                anchor_decay=0.0,
                use_readout_trace=False,
                depth_scale_lr=False,
                cov_weight=cov_weight,
                err_b_weight=err_b_weight,
            )
        cos_final_l2 = [float(x) for x in net.get_alignment_cosines()]
        return cos_init_l2, cos_final_l2

    l2_err_i, l2_err_f = run_live_snn_l2(err_b_weight=1.0, cov_weight=0.0, v_th=0.5)
    l2_cov_i, l2_cov_f = run_live_snn_l2(err_b_weight=1.0, cov_weight=1.0, v_th=0.5)
    l2_sparse_err_i, l2_sparse_err_f = run_live_snn_l2(err_b_weight=1.0, cov_weight=0.0, v_th=1.0)
    l2_sparse_cov_i, l2_sparse_cov_f = run_live_snn_l2(err_b_weight=1.0, cov_weight=1.0, v_th=1.0)
    suite.check_bool(
        sec,
        "live_pytorch_l2_err_only_trapped_negative",
        all(c < -0.35 for c in l2_err_i) and all(c < 0.0 for c in l2_err_f),
        f"L=2 frozen-W (v_th=0.5) err-only stays negative: L1/L2 {[round(x, 4) for x in l2_err_i]} -> {[round(x, 4) for x in l2_err_f]}",
        metrics={"cos_init": l2_err_i, "cos_final": l2_err_f},
    )
    suite.check_bool(
        sec,
        "live_pytorch_l2_ddr_cov_flips_positive",
        all(c < -0.35 for c in l2_cov_i) and all(c > 0.20 for c in l2_cov_f) and (l2_cov_f[0] < l2_cov_f[1]),
        f"L=2 frozen-W (v_th=0.5) DDR v4-Cov flips L1 & L2 positive (with L1 < L2): {[round(x, 4) for x in l2_cov_i]} -> {[round(x, 4) for x in l2_cov_f]}",
        metrics={"cos_init": l2_cov_i, "cos_final": l2_cov_f},
    )
    suite.check_bool(
        sec,
        "live_pytorch_l2_sparse_recurrent_attenuation",
        (l2_sparse_err_f[0] < -0.35) and (l2_sparse_cov_f[0] < 0.05) and (l2_sparse_cov_f[0] > l2_sparse_err_f[0] + 0.35) and (l2_sparse_cov_f[1] > 0.20),
        f"L=2 sparse frozen-W (v_th=1.0) Thm 5 scope boundary (L1 attenuated near 0 while L2 flips >0.20): err={[round(x, 4) for x in l2_sparse_err_f]}, cov={[round(x, 4) for x in l2_sparse_cov_f]}",
        metrics={"err_final": l2_sparse_err_f, "cov_final": l2_sparse_cov_f},
    )

    return {
        "cov_mc_rows": cov_mc_rows,
        "max_cov_mc_err": max_cov_err,
        "live_pytorch": {
            "err_only": [err_init, err_final],
            "cov_only": [cov_init, cov_final],
            "ddr_v4_cov": [both_init, both_final],
            "l2_err_only": [l2_err_i, l2_err_f],
            "l2_ddr_v4_cov": [l2_cov_i, l2_cov_f],
            "l2_sparse_err_only": [l2_sparse_err_i, l2_sparse_err_f],
            "l2_sparse_ddr_v4_cov": [l2_sparse_cov_i, l2_sparse_cov_f],
        },
    }


def verify_cor1_cancellation(suite: VerificationSuite) -> dict:
    """Verify Corollary 1 (Appendix B.7): zero-mean directional cancellation and 1/sqrt(K) RMS scaling."""
    sec = "Cor1_B7"
    K_sym = 4
    sigW, s0, s1, s2 = sp.symbols("sigma_W s_0 s_1 s_2", positive=True)
    u_syms = sp.symbols("u_0 u_1 u_2 u_3", real=True)
    # Symbolic covariance sum: Cov(c_j) = (s_off^2 * sigW^2 / K) I_K
    s_off_sq = s0**2 + s1**2 + s2**2
    cov_c = (s_off_sq * sigW**2 / K_sym) * sp.eye(K_sym)
    u_vec = sp.Matrix(list(u_syms))
    var_proj = (u_vec.T * cov_c * u_vec)[0, 0]
    exp_norm_sq = sp.trace(cov_c)
    u_norm_sq = sum(u_i**2 for u_i in u_syms)
    expected_var_proj = (s_off_sq * sigW**2 / K_sym) * u_norm_sq
    suite.check_symbolic(
        sec,
        "isotropic_proj_var_ratio",
        var_proj - expected_var_proj,
        "Var(<c_j, u_j>) == (s_off^2 * sigma_W^2 / K) * ||u_j||^2 identically",
    )
    suite.check_symbolic(
        sec,
        "trace_norm_identity",
        exp_norm_sq - s_off_sq * sigW**2,
        "E[||c_j||_2^2] == trace(Cov(c_j)) == s_off^2 * sigma_W^2",
    )

    # Monte Carlo check across K in (2, 10, 20) where conservative gamma = ||c||/(sigz2*r) approx 2.0 > 1
    rng = np.random.default_rng(20260912)
    n_trials = 50_000
    n_off = 32
    sin_th = math.sin(math.radians(110.0))
    sigz2_r = 1.0
    # Choose s_off * sigW = 2.0 * sigz2_r so conservative gamma approx 2.0 > 1 (Cauchy-Schwarz predicts 0% positive)
    target_rms_c = 2.0 * sigz2_r
    cor_rows = []
    for K in (2, 10, 20):
        # 32 isotropic off-diagonal vectors of RMS per-row norm sigma_W
        weights_off = rng.standard_normal((n_trials, n_off, K)) * (1.0 / math.sqrt(K))
        coeff_off = np.full((n_off,), target_rms_c / math.sqrt(n_off))
        c_mat = np.einsum("m,nmk->nk", coeff_off, weights_off)
        u_unit = np.zeros(K)
        u_unit[0] = 1.0
        signed_proj = c_mat @ u_unit * sin_th
        c_norms = np.linalg.norm(c_mat, axis=1)
        rms_c = float(np.sqrt(np.mean(c_norms**2)))
        rms_proj = float(np.sqrt(np.mean((c_mat @ u_unit) ** 2)))
        ratio = rms_proj / rms_c
        expected_ratio = 1.0 / math.sqrt(K)
        mean_ratio = abs(float(np.mean(signed_proj))) / (sin_th * rms_c)
        total_drift = sigz2_r * (sin_th**2) + signed_proj
        frac_cs_pos = float(np.mean((sigz2_r * sin_th - c_norms) > 0.0))
        frac_actual_pos = float(np.mean(total_drift > 0.0))
        suite.check_bool(
            sec,
            f"mean_cancellation_K{K}",
            mean_ratio < 0.015,
            f"K={K}: normalized |E[<c,PiW>]| / (sin*RMS||c||) = {mean_ratio:.4f} < 0.015",
        )
        suite.check_close(
            sec,
            f"rms_inv_sqrtK_{K}",
            ratio,
            expected_ratio,
            0.012,
            f"K={K}: RMS(<c,u>)/RMS||c|| = {ratio:.4f} vs 1/sqrt(K)={expected_ratio:.4f}",
        )
        cor_rows.append(
            {
                "K": K,
                "rms_c": rms_c,
                "rms_proj_u": rms_proj,
                "ratio": ratio,
                "expected_1_sqrt_K": expected_ratio,
                "mean_signed_over_rms": mean_ratio,
                "frac_cs_bound_positive": frac_cs_pos,
                "frac_actual_signed_positive": frac_actual_pos,
            }
        )
    suite.check_bool(
        sec,
        "signed_drift_overcomes_cs_bound_K20",
        cor_rows[-1]["frac_cs_bound_positive"] < 0.05 and cor_rows[-1]["frac_actual_signed_positive"] > 0.95,
        f"K=20, gamma~2.0: CS bound >0 only {100*cor_rows[-1]['frac_cs_bound_positive']:.1f}%, actual signed drift >0 in {100*cor_rows[-1]['frac_actual_signed_positive']:.1f}%",
        metrics={"rows": cor_rows},
    )
    return {"cor_rows": cor_rows}


def main() -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    suite = VerificationSuite()

    print("=== Project 9.9: Symbolic (SymPy) + Monte-Carlo Verification of Paper Theory ===")
    sec3 = verify_section3_mechanics(suite)
    prop1 = verify_prop1_circularity(suite)
    thm1 = verify_thm1_alignment(suite)
    thm2 = verify_thm2_lyapunov(suite)
    thm3 = verify_thm3_momentum(suite)
    thm4 = verify_thm4_anti_lockout(suite)
    prop2 = verify_prop2_oja_anchor(suite)
    thm5 = verify_thm5_covariant(suite)
    cor1 = verify_cor1_cancellation(suite)
    elapsed = time.perf_counter() - t0

    summary = {
        "total_checks": suite.passed + suite.failed,
        "passed": suite.passed,
        "failed": suite.failed,
        "elapsed_sec": elapsed,
        "results": {
            "section3": sec3,
            "prop1": prop1,
            "thm1": thm1,
            "thm2": thm2,
            "thm3": thm3,
            "thm4": thm4,
            "prop2": prop2,
            "thm5": thm5,
            "cor1": cor1,
        },
        "checks": suite.records,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Completed {suite.passed}/{suite.passed + suite.failed} checks (failed={suite.failed}) in {elapsed:.2f}s ===")
    print(f"Saved: {OUT_JSON}")
    return 0 if suite.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
