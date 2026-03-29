import parmed as pmd
import numpy as np
from itertools import combinations

class LennardJonesCalculator:
    def __init__(self, cutoff=10.0):
        self.cutoff = cutoff
        self.cutoff2 = cutoff ** 2
        self.KCAL_TO_KJ = 4.184

    def compute_total_energy_and_forces(self, positions, sigmas, epsilons, box_size=None):
        positions = np.asarray(positions, dtype=np.float64)
        natoms = len(positions)
        forces = np.zeros_like(positions)
        total_energy_kcal = 0.0

        for i, j in combinations(range(natoms), 2):
            rij_vec = positions[i] - positions[j]

            # Если задан box_size, применяем минимальное образцовое условие
            if box_size is not None:
                rij_vec -= np.round(rij_vec / box_size) * box_size

            rij2 = np.dot(rij_vec, rij_vec)
            if rij2 > self.cutoff2:
                continue

            rij = np.sqrt(rij2)
            unit_vec = rij_vec / rij

            sigma_ij = 0.5 * (sigmas[i] + sigmas[j])
            epsilon_ij = np.sqrt(epsilons[i] * epsilons[j])

            sr = sigma_ij / rij
            sr6 = sr ** 6
            sr12 = sr6 ** 2

            # Энергия Леннард-Джонса (в ккал/моль)
            lj_energy = 4 * epsilon_ij * (sr12 - sr6)
            total_energy_kcal += lj_energy

            # Сила Леннард-Джонса (в ккал/(моль·Å))
            force_magnitude = 24 * epsilon_ij * (2 * sr12 - sr6) / rij
            force_vec = force_magnitude * unit_vec

            forces[i] += force_vec
            forces[j] -= force_vec

        total_energy_kjmol = total_energy_kcal * self.KCAL_TO_KJ

        return total_energy_kjmol, forces

def load_parameters_from_prmtop_pdb(prmtop_path, pdb_path):
    structure = pmd.load_file(prmtop_path, pdb_path)
    positions = structure.coordinates  # в ангстремах

    sigmas = []
    epsilons = []
    for atom in structure.atoms:
        epsilon = atom.epsilon  # ккал/моль
        rmin_div_2 = atom.rmin  # ангстремы (rmin/2)
        sigma = rmin_div_2 / (2 ** (1/6))
        sigmas.append(sigma)
        epsilons.append(epsilon)

    return positions, np.array(sigmas), np.array(epsilons)

