import numpy as np
from cosmoTransitions import finiteT

# P2 benchmark inputs, in GeV except for theta.
v, mh = 246.2, 125.0
ms, theta, u = 133.0, -0.02, 129.0
mu_hs, mu3 = -137.0, 566.0

# Explicit SM mass inputs for this implementation, in GeV.
mW, mZ, mt = 80.379, 91.1876, 172.76

g = 2*mW/v
gp = np.sqrt((2*mZ/v)**2 - g**2)
yt = np.sqrt(2)*mt/v

# Convert physical inputs into tree-level potential coefficients.
c, sn = np.cos(theta), np.sin(theta)

lam_h = (mh**2*c**2 + ms**2*sn**2) / (2*v**2)

lam_s = (
    mh**2*sn**2 + ms**2*c**2
    + mu3*u + mu_hs*v**2/(2*u)
) / (2*u**2)

lam_hs = ((ms**2 - mh**2)*sn*c - mu_hs*v) / (v*u)

mu_h_sq = lam_h*v**2 + lam_hs*u**2/2 + mu_hs*u

mu_s_sq = (
    lam_s*u**2 + lam_hs*v**2/2
    + mu_hs*v**2/(2*u) - mu3*u
)


def V0(x):
    """Tree-level potential, in GeV^4."""
    h, s = x
    return (
        -mu_h_sq*h**2/2 + lam_h*h**4/4
        -mu_s_sq*s**2/2 + lam_s*s**4/4
        + lam_hs*h**2*s**2/4
        + mu_hs*h**2*s/2 - mu3*s**3/3
    )


def scalar_mass_sq(x, T=0.0):
    """Scalar mass-matrix eigenvalues, in GeV^2."""
    h, s = x

    # Interpret lambda in Eq. (2.19) as the Higgs quartic lam_h.
    pi_h = (
        3*g**2/16 + gp**2/16 + lam_h/2
        + yt**2/4 + lam_hs/24
    ) * T**2

    pi_s = (lam_hs/6 + lam_s/4) * T**2

    hh = -mu_h_sq + 3*lam_h*h**2 + lam_hs*s**2/2 + mu_hs*s
    ss = -mu_s_sq + 3*lam_s*s**2 + lam_hs*h**2/2 - 2*mu3*s
    hs = lam_hs*h*s + mu_hs*h

    return np.linalg.eigvalsh([
        [hh + pi_h, hs],
        [hs, ss + pi_s],
    ])


def sm_mass_sq(x):
    """Zero-temperature W, Z, and top masses squared, in GeV^2."""
    h, s = x
    return np.array([
        g**2*h**2/4,
        (g**2 + gp**2)*h**2/4,
        yt**2*h**2/2,
    ])


def particle_mass_sq(x):
    """Zero-temperature masses squared for the working particle set."""
    return np.concatenate([scalar_mass_sq(x), sm_mass_sq(x)])


# Working particle set: two physical scalars, W, Z, top.
reference_mass_sq = particle_mass_sq([v, u])
signed_dof = np.array([1.0, 1.0, 6.0, 3.0, -12.0])


def VCW(x):
    """Real part of the Coleman–Weinberg correction, in GeV^4."""
    mass_sq = particle_mass_sq(x)

    # Absolute value selects the real part for negative mass squared.
    ratio = np.abs(mass_sq) / reference_mass_sq
    log_ratio = np.zeros_like(ratio)

    # At zero mass, the mass^4 * log term has limit zero.
    np.log(ratio, out=log_ratio, where=ratio > 0)

    terms = (
        mass_sq**2 * (log_ratio - 1.5)
        + 2*mass_sq*reference_mass_sq
    )
    return np.sum(signed_dof * terms) / (64*np.pi**2)


def VzeroT(x):
    """Tree-level plus one-loop potential at zero temperature."""
    return V0(x) + VCW(x)
def thermal_boson_mass_sq(x, T):
    h, s = x
    w_sq, z_sq, _ = sm_mass_sq(x)

    # Longitudinal neutral gauge-boson mass matrix, Eq. (2.18).
    neutral_matrix = np.array([
        [g**2*h**2/4 + 11*g**2*T**2/6, -g*gp*h**2/4],
        [-g*gp*h**2/4, gp**2*h**2/4 + 11*gp**2*T**2/6],
    ])
    neutral_sq = np.linalg.eigvalsh(neutral_matrix)

    # Scalars, W transverse, W longitudinal, Z transverse,
    # photon transverse, two longitudinal neutral modes.
    masses_sq = np.concatenate([
        scalar_mass_sq(x, T),
        [w_sq, w_sq + 11*g**2*T**2/6, z_sq, 0.0],
        neutral_sq,
    ])
    dof = np.array([1, 1, 4, 2, 2, 2, 1, 1])

    return masses_sq, dof


def VT(x, T):
    """Thermal contribution, in GeV^4."""
    if T == 0:
        return 0.0
    if T < 0:
        raise ValueError("Temperature must be nonnegative.")

    boson_sq, boson_dof = thermal_boson_mass_sq(x, T)
    top_sq = sm_mass_sq(x)[2]

    # These functions take mass squared divided by temperature squared.
    boson_term = np.dot(
        boson_dof,
        finiteT.Jb_exact2(boson_sq / T**2),
    )
    fermion_term = 12 * finiteT.Jf_exact2(top_sq / T**2)

    # Jf_exact2 already includes the fermionic minus sign.
    return T**4 / (2*np.pi**2) * (boson_term + fermion_term)


def Veff(x, T):
    return VzeroT(x) + VT(x, T)

if __name__ == "__main__":
    x = np.array([v, u])
    eps = 0.01
    steps = eps * np.eye(2)

    gradient = np.array([
        (V0(x+d) - V0(x-d)) / (2*eps) for d in steps
    ])

    cw_gradient = np.array([
        (VCW(x+d) - VCW(x-d)) / (2*eps) for d in steps
    ])

    print("Gradient at vacuum:", gradient)
    print("Scalar masses (GeV):", np.sqrt(scalar_mass_sq(x)))
    print("Mass squared at vacuum:", scalar_mass_sq(x))
    print("Mass squared at origin:", scalar_mass_sq([0.0, 0.0]))

    print("W, Z, top masses at vacuum:", np.sqrt(sm_mass_sq(x)))
    print("W, Z, top mass squared at origin:", sm_mass_sq([0.0, 0.0]))

    print("CW potential at vacuum:", VCW(x))
    print("CW potential at origin:", VCW([0.0, 0.0]))
    print("CW gradient at vacuum:", cw_gradient)

    print("Scalar mass squared, T=0:", scalar_mass_sq(x, 0.0))
    print("Scalar mass squared, T=100:", scalar_mass_sq(x, 100.0))
    print("Thermal potential at vacuum, T=100:", VT([v, u], 100.0))
    print("Thermal potential at origin, T=100:", VT([0.0, 0.0], 100.0))
    print("Full potential at vacuum, T=100:", Veff([v, u], 100.0))
    print("Full potential at origin, T=100:", Veff([0.0, 0.0], 100.0))
