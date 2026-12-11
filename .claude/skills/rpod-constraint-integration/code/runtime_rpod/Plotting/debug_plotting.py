import numpy as np
import matplotlib.pyplot as plt


def plot_slack_aggregate_diagnostics(log, eps_opt=1e-3, eps_feas=1e-3):
	"""Plot aggregate SCP diagnostics on 6 subplots.

	Subplots:
	  1) total convex slack sum
	  2) total non-convex slack sum
	  3) total cost (L)
	  4) fuel objective (f0)
	  5) feasibility χ = ||g, h+|| with eps_feas threshold line
	  6) optimality |ΔJ| with eps_opt threshold line
	"""
	if not isinstance(log, dict):
		print("plot_slack_aggregate_diagnostics: expected log dict.")
		return

	conv = np.asarray(log.get("convex_slack_sum", []), dtype=float)
	nonconv = np.asarray(log.get("non_convex_slack_sum", []), dtype=float)
	f0 = np.asarray(log.get("f0", []), dtype=float)
	chi = np.asarray(log.get("ϵfeas", []), dtype=float)       # χ stored under ϵfeas key
	dJ = np.abs(np.asarray(log.get("ϵopt", []), dtype=float)) # |ΔJ| stored under ϵopt key

	L_raw = log.get("L", None)
	if L_raw is None or len(L_raw) == 0:
		sol_history = log.get("sol_history", [])
		L = np.asarray([s.get("L", np.nan) for s in sol_history], dtype=float)
	else:
		L = np.asarray(L_raw, dtype=float)

	n = max(len(conv), len(nonconv), len(L), len(f0), len(chi), len(dJ))
	if n == 0:
		print("plot_slack_aggregate_diagnostics: no iteration series found.")
		return

	iters = np.arange(n)

	def _pad(arr, n):
		if len(arr) == n:
			return arr
		out = np.full(n, np.nan, dtype=float)
		out[:len(arr)] = arr
		return out

	conv    = _pad(conv, n)
	nonconv = _pad(nonconv, n)
	L       = _pad(L, n)
	f0      = _pad(f0, n)
	chi     = _pad(chi, n)
	dJ      = _pad(dJ, n)

	fig, axes = plt.subplots(3, 2, figsize=(14, 12), squeeze=False)
	ax1, ax2, ax3, ax4, ax5, ax6 = axes.ravel()

	ax1.plot(iters, conv, linewidth=2.0, color="tab:blue")
	ax1.set_title("Total Convex Slack")
	ax1.set_xlabel("Iteration")
	ax1.set_ylabel("Sum")
	ax1.grid(True, alpha=0.25)

	ax2.plot(iters, nonconv, linewidth=2.0, color="tab:orange")
	ax2.set_title("Total Non-Convex Slack")
	ax2.set_xlabel("Iteration")
	ax2.set_ylabel("Sum")
	ax2.grid(True, alpha=0.25)

	ax3.plot(iters, L, linewidth=2.0, color="tab:green")
	ax3.set_title("Total Cost (L)")
	ax3.set_xlabel("Iteration")
	ax3.set_ylabel("Cost")
	ax3.grid(True, alpha=0.25)

	ax4.plot(iters, f0, linewidth=2.0, color="tab:red")
	ax4.set_title("Fuel Objective (f0)")
	ax4.set_xlabel("Iteration")
	ax4.set_ylabel("Fuel")
	ax4.grid(True, alpha=0.25)

	ax5.semilogy(iters, chi, linewidth=2.0, color="tab:purple")
	ax5.axhline(eps_feas, color="tab:purple", linestyle="--", linewidth=1.2, alpha=0.7, label=f"ϵ_feas = {eps_feas:.0e}")
	ax5.set_title("Feasibility  χ = ‖g, h⁺‖₂  (terminal constraint error)")
	ax5.set_xlabel("Iteration")
	ax5.set_ylabel("χ  (log scale)")
	ax5.legend(fontsize=9)
	ax5.grid(True, alpha=0.25, which="both")

	ax6.semilogy(iters, np.where(dJ == 0, np.nan, dJ), linewidth=2.0, color="tab:brown")
	ax6.axhline(eps_opt, color="tab:brown", linestyle="--", linewidth=1.2, alpha=0.7, label=f"ϵ_opt = {eps_opt:.0e}")
	ax6.set_title("Optimality  |ΔJ|")
	ax6.set_xlabel("Iteration")
	ax6.set_ylabel("|ΔJ|  (log scale)")
	ax6.legend(fontsize=9)
	ax6.grid(True, alpha=0.25, which="both")

	plt.tight_layout()
	plt.show()
