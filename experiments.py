"""Menjalankan semua eksperimen makalah, mencetak tabel dan menyimpan grafik ke folder fig/."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ik import forward, jacobian, svd_2xn, solve, track

os.makedirs("fig", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.1, "savefig.dpi": 300,
                     "legend.fontsize": 7, "legend.frameon": False})
COL = {"JT": "#1f77b4", "PINV": "#d62728", "DLS": "#2ca02c"}
W = 3.3   # lebar satu kolom (inci)

L = np.array([1.0, 0.8, 0.6])
REACH = L.sum()
TH0 = np.array([0.5, 0.5, 0.5])
LAM = 0.3
SCEN = {
    "a": ("Target terjangkau", TH0, np.array([0.6, 1.6])),
    "b": ("Target di luar jangkauan", TH0, np.array([3.0, 1.0])),
    "c": ("Mulai dari pose hampir lurus", np.array([0.0, 0.02, 0.0]), np.array([2.2, 0.3])),
}
CFG = {"JT": {}, "PINV": {}, "DLS": {"lam": LAM}}
out = {}

# --- 0. cek SVD buatan sendiri vs numpy ------------------------------------
rng = np.random.default_rng(0)
md = 0.0
for _ in range(10000):
    n = rng.integers(2, 11)
    th = rng.uniform(-np.pi, np.pi, n)
    J = jacobian(th, rng.uniform(0.3, 1.2, n))
    U, s, V = svd_2xn(J)
    md = max(md, np.abs(U @ np.diag(s) @ V.T - J).max(),
             np.abs(s - np.linalg.svd(J, compute_uv=False)).max())
out["svd_maxdiff"] = md

# --- 1. contoh manual 2 ruas -----------------------------------------------
L2 = np.array([1.0, 1.0]); th2 = np.radians([30, 60]); t2 = np.array([0.8, 1.6])
P = forward(th2, L2); J2 = jacobian(th2, L2); de = t2 - P[-1]; d = np.linalg.solve(J2, de)
out["manual"] = dict(P=P.tolist(), J=J2.tolist(), det=np.linalg.det(J2), de=de.tolist(), dth=d.tolist(),
                     e_new=forward(th2 + d, L2)[-1].tolist(), err0=np.linalg.norm(de),
                     err1=np.linalg.norm(t2 - forward(th2 + d, L2)[-1]))

# --- 2. tiga skenario statis -----------------------------------------------
res = {}
for k, (name, t0, tg) in SCEN.items():
    for m, kw in CFG.items():
        runs = [solve(t0, L, tg, m, **kw) for _ in range(30)]
        r = runs[0]
        r["us_per_iter"] = float(np.median([x["us_per_iter"] for x in runs]))
        res[(k, m)] = r
out["scenarios"] = {f"{k}-{m}": dict(iters=r["iters"], final_err=r["final_err"], max_dth=r["max_dth"],
                                     us=r["us_per_iter"]) for (k, m), r in res.items()}
out["b_optimal"] = float(np.linalg.norm(SCEN["b"][2]) - REACH)
# JT tanpa batas alpha (untuk catatan)
r = solve(TH0, L, SCEN["b"][2], "JT", max_iter=500)  # dengan batas
import ik
r_nocap = ik.solve.__wrapped__ if hasattr(ik.solve, "__wrapped__") else None
_old = ik.METHODS["JT"]
ik.METHODS["JT"] = lambda J, de, **kw: _old(J, de, alpha_max=np.inf)
r_nc = solve(TH0, L, SCEN["b"][2], "JT")
ik.METHODS["JT"] = _old
out["jt_nocap_b"] = dict(max_dth=r_nc["max_dth"], theta=r_nc["theta"].tolist())

# --- 3. variasi lambda -----------------------------------------------------
lam_rows = []
for lam in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]:
    row = {"lam": lam}
    for k, (name, t0, tg) in SCEN.items():
        r = solve(t0, L, tg, "DLS", lam=lam)
        row[k] = dict(iters=r["iters"], final_err=r["final_err"], max_dth=r["max_dth"])
    lam_rows.append(row)
out["lambda"] = lam_rows

# --- 4. variasi jumlah ruas ------------------------------------------------
seg_rows = []
for n in [3, 5, 10, 20]:
    Ln = np.full(n, REACH / n); t0 = np.full(n, 1.5 / n)
    row = {"n": n}
    for m, kw in CFG.items():
        runs = [solve(t0, Ln, SCEN["a"][2], m, **kw) for _ in range(30)]
        row[m] = dict(iters=runs[0]["iters"], final_err=runs[0]["final_err"],
                      us=float(np.median([x["us_per_iter"] for x in runs])))
    seg_rows.append(row)
out["segments"] = seg_rows

# --- 5. target bergerak ----------------------------------------------------
T = np.pi + np.linspace(0, 2 * np.pi, 301)[:-1]
targets = np.stack([1.0 + 1.4 * np.cos(T), 0.3 + 1.4 * np.sin(T)], 1)
dist = np.linalg.norm(targets, axis=1)
best = np.maximum(0, dist - REACH)          # error minimum yang mungkin
th_start = solve(TH0, L, targets[0], "DLS", lam=LAM, eps=1e-6)["theta"]
trk = {}
track_cfg = {"JT": {}, "PINV": {}, "DLS": {"lam": LAM}, "DLS-0.1": {"lam": 0.1}}
for name, kw in track_cfg.items():
    m = name.split("-")[0]
    o = track(th_start, L, targets, m, iters_per_frame=5, **kw)
    o["excess"] = o["err"] - best
    trk[name] = o
out["track"] = {k: dict(mean_err=float(o["excess"].mean()), max_err=float(o["excess"].max()),
                        mean_dth=float(o["dth"].mean()), max_dth=float(o["dth"].max()),
                        mean_jerk=float(o["jerk"].mean()), max_jerk=float(o["jerk"].max()))
                for k, o in trk.items()}
out["track_dist"] = [float(dist.min()), float(dist.max())]
out["track_out_frames"] = int((dist > REACH).sum())

with open("results.json", "w") as f:
    json.dump(out, f, indent=1, default=float)

# ===========================================================================
# GRAFIK
# ===========================================================================
def draw_arm(ax, th, Ls, **kw):
    P = forward(th, Ls)
    ax.plot(P[:, 0], P[:, 1], "-o", ms=kw.pop("ms", 3), **kw)
    return P

# Gambar 1: forward kinematics
fig, ax = plt.subplots(figsize=(W, 2.5))
thf = np.array([0.45, 0.6, 0.7]); P = forward(thf, L)
ax.plot(P[:, 0], P[:, 1], "-", color="k", lw=2.2, zorder=2)
ax.plot(P[:-1, 0], P[:-1, 1], "o", color="white", mec="k", ms=7, zorder=3)
ax.plot(*P[-1], "s", color="#d62728", ms=6, zorder=3)
tgt = np.array([1.95, 1.55]); ax.plot(*tgt, "x", color="#2ca02c", ms=8, mew=2)
ax.annotate("target $\\mathbf{t}$", tgt, xytext=(-22, -14), textcoords="offset points", color="#2ca02c")
ax.annotate("", tgt, P[-1], arrowprops=dict(arrowstyle="->", color="#2ca02c", ls="--"))
ax.text(*(0.5 * (P[-1] + tgt) + [-0.05, 0.08]), "$\\Delta\\mathbf{e}$", color="#2ca02c")
names = ["$\\mathbf{p}_0$ (bahu)", "$\\mathbf{p}_1$ (siku)", "$\\mathbf{p}_2$ (pergelangan)"]
offs = [(-10, -14), (6, -10), (8, -4)]
for i in range(3):
    ax.annotate(names[i], P[i], xytext=offs[i], textcoords="offset points", fontsize=7)
ax.annotate("$\\mathbf{e}=\\mathbf{p}_3$", P[-1], xytext=(-14, 7), textcoords="offset points", color="#d62728")
phi = np.cumsum(thf)
for i in range(3):
    base = P[i]; prev = 0 if i == 0 else phi[i - 1]
    ax.plot([base[0], base[0] + 0.35 * np.cos(prev)], [base[1], base[1] + 0.35 * np.sin(prev)], ":", color="gray", lw=0.8)
    a = np.linspace(prev, phi[i], 30)
    ax.plot(base[0] + 0.22 * np.cos(a), base[1] + 0.22 * np.sin(a), color="#1f77b4", lw=0.9)
    am = 0.5 * (prev + phi[i])
    ax.text(base[0] + 0.3 * np.cos(am) - 0.03, base[1] + 0.3 * np.sin(am) - 0.03, f"$\\theta_{i+1}$", color="#1f77b4")
    mid = 0.5 * (P[i] + P[i + 1]); nrm = np.array([-np.sin(phi[i]), np.cos(phi[i])])
    ax.text(*(mid - 0.13 * nrm - [0.03, 0.03]), f"$l_{i+1}$", fontsize=8)
ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
ax.set_aspect("equal"); ax.set_xlim(-0.4, 2.3); ax.set_ylim(-0.25, 2.1)
ax.set_xlabel("x"); ax.set_ylabel("y")
fig.tight_layout(); fig.savefig("fig/fig1_fk.png"); plt.close(fig)

# Gambar 2: interpretasi kolom Jacobian
fig, ax = plt.subplots(figsize=(W, 2.3))
P = forward(thf, L)
ax.plot(P[:, 0], P[:, 1], "-", color="k", lw=2.2)
ax.plot(P[:-1, 0], P[:-1, 1], "o", color="white", mec="k", ms=7, zorder=3)
ax.plot(*P[-1], "s", color="#d62728", ms=6, zorder=3)
j = 1
r = P[-1] - P[j]
ax.annotate("", P[-1], P[j], arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.2))
ax.text(*(P[j] + 0.5 * r + [-0.55, 0.0]), "$\\mathbf{e}-\\mathbf{p}_1$", color="#ff7f0e")
col = np.array([-r[1], r[0]]) * 0.45
ax.annotate("", P[-1] + col, P[-1], arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.4))
ax.text(*(P[-1] + col + [-0.55, 0.02]), "$\\partial\\mathbf{e}/\\partial\\theta_2$", color="#9467bd")
a = np.linspace(np.arctan2(r[1], r[0]) - 0.7, np.arctan2(r[1], r[0]) + 0.7, 60)
R = np.linalg.norm(r)
ax.plot(P[j][0] + R * np.cos(a), P[j][1] + R * np.sin(a), "--", color="gray", lw=0.7)
ax.text(P[j][0] + 0.05, P[j][1] - 0.18, "sendi 2 (diputar)", fontsize=7)
ax.set_aspect("equal"); ax.set_xlim(-0.4, 1.9); ax.set_ylim(-0.2, 2.3)
ax.set_xlabel("x"); ax.set_ylabel("y")
fig.tight_layout(); fig.savefig("fig/fig2_jacobian.png"); plt.close(fig)

# Gambar 3: faktor DLS
s = np.linspace(0.001, 1.5, 500)
fig, ax = plt.subplots(figsize=(W, 1.9))
ax.plot(s, 1 / s, color=COL["PINV"], label="pseudo-invers: $1/\\sigma$")
for lam, ls in [(0.1, "--"), (0.3, "-")]:
    ax.plot(s, s / (s ** 2 + lam ** 2), ls, color=COL["DLS"], label=f"DLS: $\\sigma/(\\sigma^2+\\lambda^2)$, $\\lambda$={lam}")
ax.set_ylim(0, 8); ax.set_xlim(0, 1.5)
ax.set_xlabel("Nilai singular $\\sigma$"); ax.set_ylabel("Faktor pengali")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig("fig/fig3_dls_factor.png"); plt.close(fig)

# Gambar 4: error vs iterasi (a) dan (c)
fig, axs = plt.subplots(2, 1, figsize=(W, 3.2), sharex=False)
for ax, k in zip(axs, ["a", "c"]):
    for m in CFG:
        e = res[(k, m)]["errs"]
        ax.semilogy(np.arange(len(e)), e, "-", color=COL[m], label=m + (f" ($\\lambda$={LAM})" if m == "DLS" else ""))
    ax.axhline(1e-3, color="gray", ls=":", lw=0.8)
    ax.set_ylabel("Error posisi (satuan)")
    ax.set_title(f"({k}) {SCEN[k][0]}", fontsize=8)
axs[1].set_xlabel("Iterasi")
axs[0].legend(loc="upper right")
fig.tight_layout(); fig.savefig("fig/fig4_error.png"); plt.close(fig)

# Gambar 5: jejak pose skenario (c)
fig, axs = plt.subplots(1, 2, figsize=(W, 1.9), sharey=True)
for ax, m in zip(axs, ["PINV", "DLS"]):
    th = SCEN["c"][1].copy(); tg = SCEN["c"][2]
    hist = [th.copy()]
    r = res[("c", m)]
    # ulang iterasi untuk merekam pose
    step = ik.METHODS[m]
    for _ in range(r["iters"]):
        e = forward(th, L)[-1]
        th = th + step(jacobian(th, L), ik.clamp(tg - e, 0.2), **CFG[m])
        hist.append(th.copy())
    for i, h in enumerate(hist):
        a = 0.25 + 0.75 * i / max(len(hist) - 1, 1)
        draw_arm(ax, h, L, color=COL[m], alpha=a, lw=0.9, ms=2)
    ax.plot(*tg, "x", color="k", ms=6, mew=1.5)
    ax.set_aspect("equal"); ax.set_xlim(-1.0, 2.6); ax.set_ylim(-1.6, 1.6)
    ax.set_title(m + (f" ($\\lambda$={LAM})" if m == "DLS" else ""), fontsize=8)
    ax.set_xlabel("x")
axs[0].set_ylabel("y")
fig.tight_layout(); fig.savefig("fig/fig5_pose_c.png"); plt.close(fig)

# Gambar 6: target bergerak
fr = np.arange(len(targets))
fig, axs = plt.subplots(2, 1, figsize=(W, 3.0), sharex=True)
for name, c, ls in [("PINV", COL["PINV"], "-"), ("DLS", COL["DLS"], "-"), ("JT", COL["JT"], "--")]:
    lab = name + (f" ($\\lambda$={LAM})" if name == "DLS" else "")
    axs[0].plot(fr, trk[name]["dth"], ls, color=c, label=lab, lw=0.9)
    axs[1].plot(fr, np.maximum(trk[name]["excess"], 1e-8), ls, color=c, label=lab, lw=0.9)
for ax in axs:
    out_mask = dist > REACH
    ax.fill_between(fr, 0, 1, where=out_mask, color="gray", alpha=0.2, transform=ax.get_xaxis_transform(), lw=0)
axs[0].set_yscale("log"); axs[0].set_ylabel("$\\|\\Delta\\theta\\|$ (rad)")
axs[1].set_yscale("log"); axs[1].set_ylabel("Error lebih (satuan)")
axs[1].set_xlabel("Frame")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("fig/fig6_tracking.png"); plt.close(fig)

print(json.dumps(out, indent=1, default=float))
