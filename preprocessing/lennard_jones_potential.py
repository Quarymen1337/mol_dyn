import parmed as pmd
import numpy as np

class LJParameterExtractor:
    def __init__(self, prmtop_path):
        self.structure = pmd.load_file(prmtop_path)
    
    def get_lj_parameters(self):
        """Возвращает параметры LJ в родных единицах AMBER:
        - epsilon: kcal/mol
        - sigma: Å
        """
        return [
            {
                "Index": i + 1,
                "Atom Name": atom.name,
                "Epsilon": atom.epsilon,
                "Sigma": atom.sigma
            }
            for i, atom in enumerate(self.structure.atoms)
        ]
    
    def get_sigmas_epsilons(self):
        """Возвращает отдельные массивы sigma и epsilon"""
        params = self.get_lj_parameters()
        return (
            np.array([p["Sigma"] for p in params], dtype=np.float32),
            np.array([p["Epsilon"] for p in params], dtype=np.float32)
        )
