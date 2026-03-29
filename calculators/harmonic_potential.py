import numpy as np

class HarmonicBondPotential:
    def __init__(self, bond_params_array):
        """
        :param bond_params_array: NumPy array with columns [atom1_id, atom2_id, k_b, r0]
                               where:
                               - k_b in kJ/(mol·Å²) (уже преобразовано из kcal/(mol·Å²))
                               - r0 in Å
        """
        self.bond_params = np.asarray(bond_params_array)
        assert self.bond_params.shape[1] == 4, "bond_params_array must have 4 columns"

    def compute_potential_and_forces(self, coordinates):
        """
        :param coordinates: in Å
        :return: (energy in kJ/mol, forces in kJ/(mol·Å))
        """
        coordinates = np.asarray(coordinates)
        assert coordinates.ndim == 2 and coordinates.shape[1] == 3
        
        total_energy = 0.0
        forces = np.zeros_like(coordinates)

        for bond in self.bond_params:
            atom1_id, atom2_id, k_b, r0 = bond
            i, j = int(atom1_id) - 1, int(atom2_id) - 1
            
            r_vec = coordinates[i] - coordinates[j]
            r = np.linalg.norm(r_vec)
            
            if np.isclose(r, 0):
                raise ValueError(f"Atoms {i+1} and {j+1} are too close")
            
            dr = r - r0
            total_energy += 0.5 * k_b * dr**2
            
            force_magnitude = k_b * dr
            force_dir = r_vec / r
            force = force_magnitude * force_dir
            
            forces[i] -= force
            forces[j] += force

        return total_energy, forces
    