import parmed as pmd
import numpy as np
class BondParametersExtractor:
    def __init__(self, prmtop_path):
        self.prmtop = pmd.load_file(prmtop_path)
        self.KCAL_TO_KJ = 4.184  # 1 kcal = 4.184 kJ

    def extract_bond_parameters(self, as_numpy=False):
        bond_data = []
        for bond in self.prmtop.bonds:
            bond_data.append({
                "atom1_id": bond.atom1.idx + 1,
                "atom2_id": bond.atom2.idx + 1,
                "k_b": bond.type.k * self.KCAL_TO_KJ,  # → kJ/(mol·Å²)
                "r0": bond.type.req  # остаётся в Å
            })

        if as_numpy:
            return np.array([
                [b["atom1_id"], b["atom2_id"], b["k_b"], b["r0"]]
                for b in bond_data
            ], dtype=np.float32)
        return bond_data