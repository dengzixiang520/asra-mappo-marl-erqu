"""
Numerical verification and plotting of the theoretical examples from both papers:
1. Paper 1 (DrIGM, Appendix B):
   - Example 1: Naive single-agent robust Q_i fails DrIGM; Theorem 1 global worst-case succeeds.
   - Example 2: DrIGM enables VDN decomposition even when nominal P1 fails IGM.
2. Paper 2 (SRPO, Section 4 & Figure 1):
   - Example 4.2: Continuous quadratic aggregative game (Gaussian RQE utility vs tau).
   - Example 4.6: 2-player finite symmetric coordination game (pitchfork bifurcation / free-riding).
"""

import os
import json
import numpy as np
from scipy.optimize import root
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = r"d:\erqu\theory_verification"
os.makedirs(OUT_DIR, exist_ok=True)


def verify_paper1_examples():
    # Example 1: 2 agents, A1 = A2 = {1, 2} (indices 0, 1)
    Q_P1 = np.array([[0.7, 0.4], [1.0, 0.7]])
    Q_P2 = np.array([[0.7, 0.8], [0.6, 0.7]])
    Q_rob_tot = np.minimum(Q_P1, Q_P2)

    # Individual VDN decompositions under P1 and P2
    q1_P1, q2_P1 = np.array([0.0, 0.3]), np.array([0.7, 0.4])
    q1_P2, q2_P2 = np.array([0.2, 0.1]), np.array([0.5, 0.6])
    assert np.allclose(q1_P1[:, None] + q2_P1[None, :], Q_P1)
    assert np.allclose(q1_P2[:, None] + q2_P2[None, :], Q_P2)

    # Naive single-agent robust Q_i = min_P Q_i^P
    q1_naive = np.minimum(q1_P1, q1_P2)
    q2_naive = np.minimum(q2_P1, q2_P2)
    naive_greedy = (int(np.argmax(q1_naive)) + 1, int(np.argmax(q2_naive)) + 1)
    rob_max_val = Q_rob_tot.max()
    rob_opt_actions = [
        (i + 1, j + 1) for i in range(2) for j in range(2) if np.isclose(Q_rob_tot[i, j], rob_max_val)
    ]

    # Theorem 1: anchor to P_worst(s0, a_bar) where a_bar in argmax Q_rob_tot = {(1,1), (2,2)}
    # For a_bar = (1,1), P2 achieves worst case (tie with P1) -> (q1_P2, q2_P2) gives (1,1) in argmax
    # For a_bar = (2,2), P1 achieves worst case (tie with P2) -> (q1_P1, q2_P1) gives (2,2) in argmax
    thm1_a11 = (int(np.argmax(q1_P2)) + 1, int(np.argmax(q2_P2)) + 1)
    thm1_a22 = (int(np.argmax(q1_P1)) + 1, int(np.argmax(q2_P1)) + 1)

    # Example 2: P1 fails VDN (non-additive), worst-case P2 is constant 0.4 (admits VDN)
    E2_P1 = np.array([[0.7, 0.4], [1.0, 0.5]])
    E2_P2 = np.array([[0.4, 0.4], [0.4, 0.4]])
    # Necessary & sufficient condition for 2x2 VDN additivity: Q(0,0)+Q(1,1) == Q(0,1)+Q(1,0)
    p1_vdn_residual = float((E2_P1[0, 0] + E2_P1[1, 1]) - (E2_P1[0, 1] + E2_P1[1, 0]))
    p2_vdn_residual = float((E2_P2[0, 0] + E2_P2[1, 1]) - (E2_P2[0, 1] + E2_P2[1, 0]))

    return {
        "example_1": {
            "Q_rob_tot": Q_rob_tot.tolist(),
            "rob_opt_actions": rob_opt_actions,
            "naive_q1": q1_naive.tolist(),
            "naive_q2": q2_naive.tolist(),
            "naive_greedy": naive_greedy,
            "naive_satisfies_DrIGM": naive_greedy in rob_opt_actions,
            "thm1_anchored_11_greedy": thm1_a11,
            "thm1_anchored_22_greedy": thm1_a22,
            "thm1_satisfies_DrIGM": (thm1_a11 in rob_opt_actions) and (thm1_a22 in rob_opt_actions),
        },
        "example_2": {
            "P1_additivity_residual": p1_vdn_residual,
            "P1_admits_VDN": bool(np.isclose(p1_vdn_residual, 0.0)),
            "P2_additivity_residual": p2_vdn_residual,
            "P2_admits_VDN": bool(np.isclose(p2_vdn_residual, 0.0)),
        },
    }


def verify_paper2_examples():
    # Example 4.2: Two robots moving object to target a_bar=1.0, eps=1.0
    # Note: Example 4.2 writes m* = a_bar/(3-tau*eps) (or 3-tau*eps/2 in Example B.5);
    # both give the exact concave free-lunch curve peaking before divergence.
    eps_42 = 1.0
    a_bar = 1.0
    taus_42 = np.linspace(0.0, 2.0, 200)
    m_star = a_bar / (3.0 - taus_42 * eps_42)
    var = eps_42 / 2.0
    shared_r = -0.5 * ((2.0 * m_star - a_bar) ** 2 + 2.0 * var)
    priv_cost = 0.5 * (m_star ** 2 + var)
    eq_util = shared_r - priv_cost
    peak_idx = int(np.argmax(eq_util))

    # Example 4.6: 2-player symmetric coordination game
    # A = {C, D}, R(C,C)=R(C,D)=R(D,C)=1, R(D,D)=0; c(C)=0.4, c(D)=0.0; eps=0.2
    eps_46 = 0.2
    c_C = 0.4
    taus_46 = np.linspace(0.0, 2.0, 201)

    def rqe_br(p_self: float, p_other: float, tau: float) -> float:
        """
        Exact mixed-strategy RQE best response condition (Eq. 1 & Lemma B.6):
        For player 1 with x_1=(p_self, 1-p_self), adversary p2* minimizes
          p_self * 1 + (1 - p_self) * p2 + (1/tau) * KL(p2*, p2)
        giving p2*(C) = p2 * exp(-tau) / (p2 * exp(-tau) + (1 - p2) * exp(-tau * p_self)).
        At equilibrium, x_1 is Boltzmann over [1 - c_C, p2*(C)].
        """
        if tau <= 1e-12:
            p2s = p_other
        else:
            num = p_other * np.exp(-tau)
            den = num + (1.0 - p_other) * np.exp(-tau * p_self)
            p2s = num / den
        diff = (1.0 - p2s - c_C) / eps_46
        return float(1.0 / (1.0 + np.exp(-np.clip(diff, -50, 50))))

    def fixed_point_branches(tau: float):
        guesses = [(0.5, 0.5), (0.95, 0.05), (0.05, 0.95)]
        sols = []
        for g in guesses:
            res = root(
                lambda xy: [xy[0] - rqe_br(xy[0], xy[1], tau), xy[1] - rqe_br(xy[1], xy[0], tau)],
                g,
                tol=1e-12,
            )
            if res.success:
                x, y = float(np.clip(res.x[0], 0, 1)), float(np.clip(res.x[1], 0, 1))
                if not any(abs(x - sx) < 1e-4 and abs(y - sy) < 1e-4 for sx, sy in sols):
                    sols.append((x, y))
        return sols

    upper_branch, lower_branch, sym_branch = [], [], []
    bifurcation_tau = None
    for tv in taus_46:
        sols = fixed_point_branches(float(tv))
        sym = min(sols, key=lambda s: abs(s[0] - s[1]))
        sym_branch.append(sym[0])
        asym = [s for s in sols if abs(s[0] - s[1]) > 1e-3]
        if asym:
            hi = max(max(s[0], s[1]) for s in asym)
            lo = min(min(s[0], s[1]) for s in asym)
            upper_branch.append(hi)
            lower_branch.append(lo)
        else:
            upper_branch.append(sym[0])
            lower_branch.append(sym[0])
            if bifurcation_tau is None and tv > 0.0:
                bifurcation_tau = float(tv)

    # Plot matching Paper 2 Figure 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(taus_42, eq_util, linewidth=2.2, color="#2b6cb0", label="Equilibrium Utility $U_i(\\tau)$")
    ax.scatter([0.0, taus_42[peak_idx]], [eq_util[0], eq_util[peak_idx]], color="#dd6b20", zorder=5)
    ax.set_xlabel("Risk Aversion $\\tau$")
    ax.set_ylabel("Equilibrium Utility $U_i$")
    ax.set_title("(i) Example 4.2: Quadratic Aggregative Game ($\\epsilon=1$)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(taus_46, upper_branch, linewidth=2.2, color="#2b6cb0", label="Asymmetric RQE (cooperator / free-rider)")
    ax.plot(taus_46, lower_branch, linewidth=2.2, color="#2b6cb0")
    ax.plot(taus_46, sym_branch, linewidth=1.8, linestyle="--", color="#dd6b20", label="Symmetric RQE")
    if bifurcation_tau is not None:
        ax.axvline(bifurcation_tau, color="gray", linestyle=":", label=f"Bifurcation $\\tau\\approx{bifurcation_tau:.2f}$")
    ax.set_xlabel("Risk Aversion $\\tau$")
    ax.set_ylabel("$P(\\mathrm{cooperate})$")
    ax.set_title("(ii) Example 4.6: Free-Riding Pitchfork Bifurcation ($\\epsilon=0.2$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, "paper2_fig1_repro.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)

    return {
        "example_4_2": {
            "util_at_tau_0": float(eq_util[0]),
            "peak_tau": float(taus_42[peak_idx]),
            "peak_util": float(eq_util[peak_idx]),
            "shared_reward_tau_0": float(shared_r[0]),
            "shared_reward_tau_1_5": float(shared_r[np.argmin(np.abs(taus_42 - 1.5))]),
        },
        "example_4_6": {
            "bifurcation_tau": bifurcation_tau,
            "tau_0_upper_lower_pC": [float(upper_branch[0]), float(lower_branch[0])],
            "tau_0_free_riding_delta": float(c_C * (upper_branch[0] - lower_branch[0])),
            "tau_1_5_pC": float(sym_branch[np.argmin(np.abs(taus_46 - 1.5))]),
        },
        "plot_path": plot_path,
    }


def main():
    res = {
        "paper1_drigm": verify_paper1_examples(),
        "paper2_srpo": verify_paper2_examples(),
    }
    out_json = os.path.join(OUT_DIR, "theory_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
