import numpy as np
from cosmoTransitions import generic_potential


class AuthorMatchedP2(generic_potential.generic_potential):
    def init(self):
        self.Ndim = 2
        self.v = 246.2
        self.mh = 125.09
        self.ms = 133.0
        self.u = 129.0
        self.mu_hs = -137.0
        self.mu3 = 566.0

        # OnShell_scan.py uses the opposite mixing-angle convention to Eq. (2.10).
        self.theta = 0.02  # The paper's P2 has theta = -0.02.
        self.renormScaleSq = self.v**2

        alpha_em = 1.0 / 137.0
        sin2_theta_w = 0.223
        self.g = np.sqrt(4*np.pi*alpha_em / sin2_theta_w)
        self.gp = np.sqrt(4*np.pi*alpha_em / (1 - sin2_theta_w))
        self.yt = 1.0

        c, sn = np.cos(self.theta), np.sin(self.theta)
        self.lam_h = (self.mh**2*c**2 + self.ms**2*sn**2) / (2*self.v**2)
        self.lam_s = (
            self.mh**2*sn**2 + self.ms**2*c**2 + self.mu3*self.u
            + self.mu_hs*self.v**2/(2*self.u)
        ) / (2*self.u**2)
        self.lam_hs = (
            -(self.ms**2 - self.mh**2)*sn*c - self.mu_hs*self.v
        ) / (self.v*self.u)
        self.mu_h_sq = (
            self.lam_h*self.v**2 + self.lam_hs*self.u**2/2 + self.mu_hs*self.u
        )
        self.mu_s_sq = (
            self.lam_s*self.u**2 + self.lam_hs*self.v**2/2
            + self.mu_hs*self.v**2/(2*self.u) - self.mu3*self.u
        )

        # Reference masses in the same order as boson_massSq.
        mw_sq = self.g**2*self.v**2/4
        mz_sq = (self.g**2 + self.gp**2)*self.v**2/4
        self.boson_reference_sq = np.array([
            self.ms**2, self.mh**2, mw_sq, mz_sq, mw_sq, mz_sq,
        ])
        self.fermion_reference_sq = np.array([self.v**2/2])

    def V0(self, X):
        X = np.asarray(X, dtype=float)
        h, s = X[..., 0], X[..., 1]
        return (
            -self.mu_h_sq*h**2/2 + self.lam_h*h**4/4
            -self.mu_s_sq*s**2/2 + self.lam_s*s**4/4
            + self.lam_hs*h**2*s**2/4
            + self.mu_hs*h**2*s/2 - self.mu3*s**3/3
        )

    def boson_massSq(self, X, T):
        X = np.asarray(X, dtype=float)
        h, s, T = np.broadcast_arrays(X[..., 0], X[..., 1], np.asarray(T))

        pi_h = T**2 * (
            self.gp**2/16 + 3*self.g**2/16
            + self.lam_h/2 + 1/4 + self.lam_hs/24
        )
        pi_s = T**2 * (self.lam_hs/6 + self.lam_s/4)
        hh = (
            3*self.lam_h*h**2 + self.lam_hs*s**2/2
            - self.mu_h_sq + self.mu_hs*s + pi_h
        )
        ss = (
            self.lam_hs*h**2/2 + 3*self.lam_s*s**2
            - 2*self.mu3*s - self.mu_s_sq + pi_s
        )
        hs = self.lam_hs*h*s + self.mu_hs*h
        center = (hh + ss)/2
        split = np.sqrt((hh - ss)**2 + 4*hs**2)/2

        w_transverse = self.g**2*h**2/4
        z_transverse = (self.g**2 + self.gp**2)*h**2/4
        w_longitudinal = w_transverse + 11*self.g**2*T**2/6
        neutral_hh = w_longitudinal
        neutral_ss = self.gp**2*h**2/4 + 11*self.gp**2*T**2/6
        neutral_hs = -self.g*self.gp*h**2/4
        z_longitudinal = (
            (neutral_hh + neutral_ss)
            + np.sqrt((neutral_hh - neutral_ss)**2 + 4*neutral_hs**2)
        ) / 2

        # Same particle sum as the author's active boson_massSq method.
        masses_sq = np.stack([
            center + split, center - split,
            w_transverse, z_transverse, w_longitudinal, z_longitudinal,
        ], axis=-1)
        dof = np.array([1, 1, 4, 2, 2, 1])
        constants = np.full(6, 1.5)
        return masses_sq, dof, constants

    def fermion_massSq(self, X):
        h = np.asarray(X, dtype=float)[..., 0]
        return (h**2/2)[..., np.newaxis], np.array([12])

    def V1(self, bosons, fermions):
        mass_sq, dof, _ = bosons
        reference_sq = self.boson_reference_sq
        boson_terms = (
            mass_sq**2
            * (np.log(np.abs(mass_sq)/reference_sq + 1e-100) - 1.5)
            + 2*mass_sq*reference_sq
        )
        mass_sq, fermion_dof = fermions
        reference_sq = self.fermion_reference_sq
        fermion_terms = (
            mass_sq**2
            * (np.log(np.abs(mass_sq)/reference_sq + 1e-100) - 1.5)
            + 2*mass_sq*reference_sq
        )
        return (
            np.sum(dof*boson_terms, axis=-1)
            - np.sum(fermion_dof*fermion_terms, axis=-1)
        ) / (64*np.pi**2)

    def approxZeroTMin(self):
        return [np.array([self.v, self.u])]

    def forbidPhaseCrit(self, X):
        return np.any(np.asarray(X)[..., 0] < -5.0)


if __name__ == "__main__":
    model = AuthorMatchedP2()
    print("P2: ms=133, theta_code=+0.02, u=129, mu_hs=-137, mu3=566")
    print("Higgs mass:", model.mh)
    print("Couplings (g, gp, yt):", model.g, model.gp, model.yt)
    print("Quartics (lam_h, lam_s, lam_hs):",
          model.lam_h, model.lam_s, model.lam_hs)
    transitions = model.findAllTransitions()
    model.prettyPrintTnTrans()
    for transition in transitions:
        if transition["trantype"] == 1:
            print("P2 candidate Tn (GeV):", transition["Tnuc"])
            print("S3/T:", transition["action"] / transition["Tnuc"])
            print("Old phase [h, s]:", transition["high_vev"])
 
