"""Structure-aware feature engine for elastic property prediction"""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from pymatgen.core import Structure
from pymatgen.analysis.local_env import VoronoiNN
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from typing import List


class StructureFeatureEngine:
    """
    Extract fixed-length numerical features from pymatgen Structure objects.
    Uses global, local bonding, and chemical environment descriptors.
    """

    def __init__(self, n_components: int = 15):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)
        self.n_components = n_components
        self._is_fitted = False
        self.voronoi = VoronoiNN()

    def _global_features(self, structure: Structure) -> List[float]:
        """Global structure-level descriptors"""
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        return [
            structure.volume,
            len(structure),
            structure.density,
            sga.get_space_group_number()
        ]

    def _local_bond_features(self, structure: Structure) -> List[float]:
        """Local bonding descriptors aggregated over all sites"""
        bond_lengths = []
        coordination_numbers = []

        for i, site in enumerate(structure):
            try:
                neighbors = self.voronoi.get_nn_info(structure, i)
            except Exception:
                continue

            coordination_numbers.append(len(neighbors))

            for nn in neighbors:
                bond_lengths.append(nn["site"].distance(site))

        if len(bond_lengths) == 0:
            return [0.0] * 6

        return [
            np.mean(coordination_numbers),
            np.std(coordination_numbers),
            np.mean(bond_lengths),
            np.std(bond_lengths),
            np.min(bond_lengths),
            np.max(bond_lengths),
        ]

    def _chemical_environment_features(self, structure: Structure) -> List[float]:
        """Chemical composition and atomic properties"""
        Z = [site.species.elements[0].Z for site in structure]
        atomic_weights = [site.species.elements[0].atomic_mass for site in structure]

        return [
            np.mean(Z),
            np.std(Z),
            np.mean(atomic_weights),
        ]

    def _conductivity_features(self, structure: Structure) -> List[float]:
        """
        Six features specifically relevant to thermal and electrical transport.

        Physical reasoning for each feature:

        1. delta_chi (electronegativity difference):
           Large Δχ → ionic bonding → strong phonon scattering at each ion
           boundary → lower κ_L. Also → insulator → low σ.
           Formula: max(χ) - min(χ) over all sites.

        2. mass_variance (σ²_M):
           Mass disorder scatters phonons — the dominant effect in alloys.
           A pure element has σ²_M = 0; a 50/50 heavy/light alloy has high σ²_M.
           High mass variance → lower κ_L.

        3. mass_mean (M̄):
           Heavier mean mass → lower phonon group velocity → lower κ_L.
           Also correlates with which row of periodic table we're in.

        4. valence_electron_density (n_e / V):
           More free electrons per unit volume → higher σ (Drude: σ = n_e e² τ/m*).
           Computed as (mean valence electrons per atom) / (volume per atom).

        5. packing_fraction:
           Denser atomic packing → stiffer lattice → higher θ_D → higher κ_L.
           Approximated as (sum of atomic sphere volumes) / (cell volume).

        6. mfp_proxy (mean-free-path proxy):
           κ ∝ v_sound * MFP. A rough MFP estimate is:
               MFP ~ V_atom^(1/3) / σ_M
           where σ_M is the atomic mass standard deviation (mass disorder = scattering).
           Higher mfp_proxy → higher κ_L.
        """
        # Electronegativity difference
        chi_vals = [s.species.elements[0].X for s in structure
                    if hasattr(s.species.elements[0], 'X') and s.species.elements[0].X is not None]
        delta_chi = float(max(chi_vals) - min(chi_vals)) if len(chi_vals) > 1 else 0.0

        # Atomic mass statistics
        mass_vals = [float(s.species.elements[0].atomic_mass) for s in structure]
        mass_mean = float(np.mean(mass_vals))
        mass_var  = float(np.var(mass_vals))

        # Valence electron density (electrons per Å³)
        valence_map = {
            1:1,  2:2,  3:1,  4:2,  5:3,  6:4,  7:5,  8:6,  9:7, 10:8,
            11:1, 12:2, 13:3, 14:4, 15:5, 16:6, 17:7, 18:8,
            19:1, 20:2, 22:2, 24:2, 26:2, 28:2, 29:1, 30:2,
            42:2, 47:1, 74:2, 78:2, 79:1,
        }
        Z_vals     = [s.species.elements[0].Z for s in structure]
        val_e_mean = float(np.mean([valence_map.get(z, 2) for z in Z_vals]))
        V_per_atom = structure.volume / len(structure)       # Å³
        val_e_density = val_e_mean / V_per_atom              # electrons per Å³

        # Packing fraction: sum of covalent/ionic sphere volumes / cell volume
        r_vals = [s.species.elements[0].atomic_radius for s in structure
                  if s.species.elements[0].atomic_radius is not None]
        r_vals = [float(r) for r in r_vals if r and float(r) > 0]
        if r_vals:
            sphere_vol = sum((4.0 / 3.0) * np.pi * r**3 for r in r_vals)
            packing_fraction = float(min(sphere_vol / structure.volume, 1.0))
        else:
            packing_fraction = 0.64   # default to FCC close-pack

        # Mean-free-path proxy: V_atom^(1/3) / (mass_std + 1)
        mass_std  = float(np.std(mass_vals))
        mfp_proxy = V_per_atom ** (1.0 / 3.0) / (mass_std + 1.0)

        return [delta_chi, mass_var, mass_mean, val_e_density, packing_fraction, mfp_proxy]

    def _featurize_structure(self, structure: Structure) -> np.ndarray:
        """
        Combine all feature types into a single vector.

        Total raw features: 4 global + 6 bonding + 3 chemical + 6 conductivity = 19
        After StandardScaler + PCA(n_components) -> fixed-length latent vector.
        """
        features = []
        features.extend(self._global_features(structure))
        features.extend(self._local_bond_features(structure))
        features.extend(self._chemical_environment_features(structure))
        features.extend(self._conductivity_features(structure))  # 6 new features
        return np.array(features, dtype=float)

    def fit(self, structures: List[Structure]) -> "StructureFeatureEngine":
        print("[StructureFeatureEngine] Extracting structure features...")

        X = np.array([self._featurize_structure(s) for s in structures])

        if len(X) < 5:
            raise ValueError("Too few structures to fit feature engine")

        X_scaled = self.scaler.fit_transform(X)

        max_components = min(X_scaled.shape[0], X_scaled.shape[1])
        if self.n_components > max_components:
            self.n_components = max_components
            self.pca = PCA(n_components=self.n_components)

        self.pca.fit(X_scaled)

        explained = np.sum(self.pca.explained_variance_ratio_)
        print(f"[StructureFeatureEngine] PCA({self.n_components}) explains {explained*100:.1f}% variance")

        self._is_fitted = True
        return self

    def transform(self, structures: List[Structure]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Feature engine not fitted")

        X = np.array([self._featurize_structure(s) for s in structures])
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)

    def fit_transform(self, structures: List[Structure]) -> np.ndarray:
        self.fit(structures)
        return self.transform(structures)