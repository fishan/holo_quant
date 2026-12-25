"""Independent reference for the pilot-wave model: the two-particle Pauli equation on a grid.

Written without qhkc_sim. The four spinor components stay in the z basis (not in the magnets' bases), the wave function is propagated by
Strang splitting with FFT, the velocity field is j / rho with spectral derivatives, the particles are interpolated on it.
Coordinates: q_A = a.r_A and q_B = b.r_B; the transverse directions separate. hbar = m = 1.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import fft2, fftfreq, ifft2
from scipy.ndimage import map_coordinates, spline_filter

SX, SY, SZ = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)


def pauli_grid(chi, a, b, force_a, force_b, t_end, *, sigma0=1.0, half_width=40.0, n=256, dt=0.01, particles=None):
    """chi: spin state (z basis); a, b: unit vectors; force_k(t): force on the spin-up component along its axis.

    Returns the final rho(q_A, q_B), the marginals' grid and, if ``particles`` [N, 2] is given, their final positions."""
    h = 2 * half_width / n
    q = -half_width + h * np.arange(n)
    k = 2 * np.pi * fftfreq(n, h)
    qa, qb = np.meshgrid(q, q, indexing="ij")
    ka, kb = np.meshgrid(k, k, indexing="ij")
    g = np.exp(-(qa ** 2 + qb ** 2) / (4 * sigma0 ** 2)) / np.sqrt(2 * np.pi * sigma0 ** 2)
    psi = np.asarray(chi, complex).reshape(2, 2, 1, 1) * g
    kin = np.exp(-0.5j * dt * (ka ** 2 + kb ** 2))
    na, nb = (v[0] * SX + v[1] * SY + v[2] * SZ for v in (a, b))
    steps = round(t_end / dt)
    if abs(steps * dt - t_end) > 1e-9 or (particles is not None and steps % 2):
        raise ValueError("t_end must be an even multiple of dt")

    def kick(p, t, tau):                                                     # exp(+i tau F (n.sigma) q) on both spins
        fa, fb = force_a(t), force_b(t)
        if fa:
            p = np.cos(tau * fa * qa) * p + 1j * np.sin(tau * fa * qa) * np.einsum("ij,jkxy->ikxy", na, p)
        if fb:
            p = np.cos(tau * fb * qb) * p + 1j * np.sin(tau * fb * qb) * np.einsum("ij,kjxy->kixy", nb, p)
        return p

    def field(p):                                                            # splines of j_A, j_B, rho
        f = fft2(p, axes=(-2, -1))
        rho = (np.abs(p) ** 2).sum((0, 1))
        j = [np.einsum("ijxy,ijxy->xy", p.conj(), ifft2(1j * kk * f, axes=(-2, -1))).imag for kk in (ka, kb)]
        return [spline_filter(m) for m in (*j, rho)]

    def velocity(sp, z):
        c = (z.T + half_width) / h
        ja, jb, rho = (map_coordinates(m, c, prefilter=False) for m in sp)
        return np.stack([ja, jb], 1) / rho[:, None]

    z = None if particles is None else np.array(particles, float)
    f0 = field(psi) if z is not None else None
    f1 = None
    for i in range(steps):
        t = i * dt
        psi = kick(psi, t + dt / 4, dt / 2)
        psi = ifft2(kin * fft2(psi, axes=(-2, -1)), axes=(-2, -1))
        psi = kick(psi, t + 3 * dt / 4, dt / 2)
        if z is None:
            continue
        if i % 2 == 0:
            f1 = field(psi)
        else:                                                                # RK4 over two wave steps
            f2, s = field(psi), 2 * dt
            k1 = velocity(f0, z)
            k2 = velocity(f1, z + 0.5 * s * k1)
            k3 = velocity(f1, z + 0.5 * s * k2)
            k4 = velocity(f2, z + s * k3)
            z = z + s / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            f0 = f2
    return {"q": q, "rho": (np.abs(psi) ** 2).sum((0, 1)), "norm": float((np.abs(psi) ** 2).sum() * h * h), "particles": z}
