import numpy as np
from cosmoTransitions.generic_potential import generic_potential as BasePotential


class generic_potential(BasePotential):
    """Reconstructed compatibility class, not the author's original module."""

    def V1(self, bosons, fermions):
        # Bosons include reference masses squared at the vacuum.
        mass_sq, dof, _, reference_sq = bosons
        boson_terms = (
            mass_sq**2
            * (np.log(np.abs(mass_sq) / reference_sq + 1e-100) - 1.5)
            + 2*mass_sq*reference_sq
        )

        # Fermions also include reference masses squared.
        mass_sq, fermion_dof, reference_sq = fermions
        fermion_terms = (
            mass_sq**2
            * (np.log(np.abs(mass_sq) / reference_sq + 1e-100) - 1.5)
            + 2*mass_sq*reference_sq
        )

        return (
            np.sum(dof * boson_terms, axis=-1)
            - np.sum(fermion_dof * fermion_terms, axis=-1)
        ) / (64*np.pi**2)

    def V1T(self, bosons, fermions, T, include_radiation=True):
        # The standard thermal routine needs only the original tuple entries.
        return super().V1T(
            bosons[:3],
            fermions[:2],
            np.asarray(T, dtype=float),
            include_radiation=include_radiation,
        )
