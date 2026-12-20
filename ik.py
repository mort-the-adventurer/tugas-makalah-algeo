"""
Inverse Kinematics 2D berbasis matriks Jacobian.
Metode: Jacobian Transpose (JT), Pseudo-invers via SVD (PINV), Damped Least Squares (DLS).
SVD dihitung sendiri lewat nilai eigen J J^T (matriks simetris 2x2).

Pemakaian:  python ik.py        -> menjalankan semua eksperimen, mencetak tabel, menyimpan grafik
"""
import time
import numpy as np


# ---------------------------------------------------------------------------
# Forward kinematics & Jacobian
# ---------------------------------------------------------------------------
def forward(theta, lengths, base=(0.0, 0.0)):
    """Kembalikan posisi semua sendi p_0..p_n (p_n = end effector)."""
    phi = np.cumsum(theta)                      # sudut absolut tiap ruas
    steps = np.stack([lengths * np.cos(phi), lengths * np.sin(phi)], axis=1)
    pts = np.vstack([np.asarray(base, float), np.asarray(base, float) + np.cumsum(steps, axis=0)])
    return pts


def jacobian(theta, lengths):
    """J (2 x n): kolom ke-j = R90 (e - p_{j-1})."""
    pts = forward(theta, lengths)
    e = pts[-1]
    d = e - pts[:-1]                            # vektor dari tiap sendi ke ujung
    return np.stack([-d[:, 1], d[:, 0]], axis=0)


# ---------------------------------------------------------------------------
# SVD 2 x n lewat nilai eigen J J^T
# ---------------------------------------------------------------------------
def svd_2xn(J):
    """Kembalikan (U, s, V) dengan J = U diag(s) V^T, U 2x2, s (2,), V n x 2."""
    A = J @ J.T                                 # [[a, b], [b, c]]
    a, b, c = A[0, 0], A[0, 1], A[1, 1]
    mid = 0.5 * (a + c)
    rad = np.hypot(0.5 * (a - c), b)
    lam = np.array([mid + rad, max(mid - rad, 0.0)])   # nilai eigen, terurut menurun
    # vektor eigen untuk lam1: (b, lam1 - a) atau (lam1 - c, b)
    if abs(b) > 1e-14:
        u1 = np.array([b, lam[0] - a])
    else:
        u1 = np.array([1.0, 0.0]) if a >= c else np.array([0.0, 1.0])
    u1 /= np.linalg.norm(u1)
    u2 = np.array([-u1[1], u1[0]])              # ortogonal terhadap u1
    U = np.stack([u1, u2], axis=1)
    s = np.sqrt(lam)
    V = np.zeros((J.shape[1], 2))
    for i in range(2):
        if s[i] > 1e-12:
            V[:, i] = J.T @ U[:, i] / s[i]      # v_i = J^T u_i / sigma_i
    return U, s, V


# ---------------------------------------------------------------------------
# Tiga metode
# ---------------------------------------------------------------------------
def step_jt(J, de, alpha_max=2.0, **_):
    """alpha adaptif (Buss): alpha = <de, J J^T de> / ||J J^T de||^2, dibatasi alpha_max."""
    g = J.T @ de
    JJg = J @ g
    denom = JJg @ JJg
    alpha = (de @ JJg) / denom if denom > 1e-15 else 0.0
    return min(alpha, alpha_max) * g


def step_pinv(J, de, tol=1e-6, **_):
    U, s, V = svd_2xn(J)
    dth = np.zeros(J.shape[1])
    for i in range(2):
        if s[i] > tol:
            dth += (U[:, i] @ de) / s[i] * V[:, i]
    return dth


def step_dls(J, de, lam=0.1, **_):
    U, s, V = svd_2xn(J)
    dth = np.zeros(J.shape[1])
    for i in range(2):
        dth += s[i] / (s[i] ** 2 + lam ** 2) * (U[:, i] @ de) * V[:, i]
    return dth


METHODS = {"JT": step_jt, "PINV": step_pinv, "DLS": step_dls}


def clamp(v, dmax):
    n = np.linalg.norm(v)
    return v if n <= dmax else v * (dmax / n)


def solve(theta0, lengths, target, method, max_iter=500, eps=1e-3, dmax=0.2, lam=0.1,
          stall=1e-7):
    th = np.array(theta0, float)
    step = METHODS[method]
    errs, dnorms = [], []
    t0 = time.perf_counter()
    for k in range(max_iter):
        e = forward(th, lengths)[-1]
        err = np.linalg.norm(target - e)
        errs.append(err)
        if err < eps:
            break
        de = clamp(target - e, dmax)
        J = jacobian(th, lengths)
        dth = step(J, de, lam=lam)
        dnorms.append(np.linalg.norm(dth))
        th = th + dth
        if len(errs) > 20 and abs(errs[-20] - err) < stall and np.linalg.norm(dth) < 1e-4:
            break
    else:
        errs.append(np.linalg.norm(target - forward(th, lengths)[-1]))
    elapsed = time.perf_counter() - t0
    iters = max(len(errs) - 1, 1)
    return dict(theta=th, errs=np.array(errs), dnorms=np.array(dnorms), iters=len(errs) - 1,
                final_err=errs[-1], max_dth=max(dnorms) if dnorms else 0.0,
                us_per_iter=elapsed / iters * 1e6)


def track(theta0, lengths, targets, method, iters_per_frame=5, dmax=0.2, lam=0.1):
    """Target bergerak: per frame hanya boleh beberapa iterasi (seperti di game)."""
    th = np.array(theta0, float)
    step = METHODS[method]
    frame_err, frame_dth, thetas = [], [], [th.copy()]
    for t in targets:
        th_before = th.copy()
        for _ in range(iters_per_frame):
            e = forward(th, lengths)[-1]
            de = clamp(t - e, dmax)
            th = th + step(jacobian(th, lengths), de, lam=lam)
        frame_err.append(np.linalg.norm(t - forward(th, lengths)[-1]))
        frame_dth.append(np.linalg.norm(th - th_before))
        thetas.append(th.copy())
    thetas = np.array(thetas)
    jerk = np.linalg.norm(np.diff(thetas, 2, axis=0), axis=1)   # beda hingga orde 2 = "getaran"
    return dict(err=np.array(frame_err), dth=np.array(frame_dth), thetas=thetas, jerk=jerk)
