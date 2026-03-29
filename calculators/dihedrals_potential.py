import parmed as pmd
import numpy as np
from math import cos, sin, degrees

class TorsionEnergyCalculator:
    def __init__(self, prmtop_path, coords):
        """
        Инициализация калькулятора энергии и сил торсионных углов.
        
        Args:
            prmtop_path (str): Путь к файлу топологии .prmtop
            coords (np.array): Массив координат атомов (N,3) в ангстремах
        """
        self.prmtop = pmd.load_file(prmtop_path)
        self.coords = np.array(coords)
        self.dihedrals = []
        self._extract_dihedral_parameters()
    
    def _extract_dihedral_parameters(self):
        """Извлекает параметры торсионных углов из топологии."""
        if not hasattr(self.prmtop, 'dihedrals') or len(self.prmtop.dihedrals) == 0:
            raise ValueError("Файл топологии не содержит информации о торсионных углах")
        
        for dihedral in self.prmtop.dihedrals:
            if dihedral.type is None:
                continue
                
            self.dihedrals.append({
                'atoms': (dihedral.atom1.idx, dihedral.atom2.idx, 
                          dihedral.atom3.idx, dihedral.atom4.idx),
                'Vn': dihedral.type.phi_k,
                'n': dihedral.type.per,
                'gamma': dihedral.type.phase,
                'scee': getattr(dihedral.type, 'scee', 1.0),
                'scnb': getattr(dihedral.type, 'scnb', 1.0)
            })
    
    def calculate_dihedral_angle(self, a, b, c, d):
        """
        Вычисляет торсионный угол между четырьмя атомами a-b-c-d в радианах.
        
        Args:
            a, b, c, d (int): Индексы атомов (0-based)
            
        Returns:
            float: Торсионный угол в радианах [-π, π]
        """
        vec1 = self.coords[b] - self.coords[a]
        vec2 = self.coords[c] - self.coords[b]
        vec3 = self.coords[d] - self.coords[c]
        
        cross1 = np.cross(vec1, vec2)
        cross2 = np.cross(vec2, vec3)
        
        norm1 = np.linalg.norm(cross1)
        norm2 = np.linalg.norm(cross2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        cos_phi = np.dot(cross1, cross2) / (norm1 * norm2)
        cos_phi = np.clip(cos_phi, -1.0, 1.0)
        
        sin_phi = np.dot(np.cross(cross1, cross2), vec2) / (norm1 * norm2 * np.linalg.norm(vec2))
        
        phi = np.arctan2(sin_phi, cos_phi)
        return phi
    
    def calculate_energy_and_forces(self):
        """
        Вычисляет энергию и силы для всех торсионных углов.
        
        Returns:
            tuple: (total_energy, forces)
            total_energy (float): полная энергия торсионных углов (kcal/mol)
            forces (np.array): силы на всех атомах (N,3) в kcal/(mol·Å)
        """
        total_energy = 0.0
        forces = np.zeros_like(self.coords)
        energy_per_dihedral = []
        
        for dihedral in self.dihedrals:
            a, b, c, d = dihedral['atoms']
            
            # 1. Вычисление угла
            r1 = self.coords[a]
            r2 = self.coords[b]
            r3 = self.coords[c]
            r4 = self.coords[d]
            
            vec1 = r2 - r1
            vec2 = r3 - r2
            vec3 = r4 - r3
            
            cross1 = np.cross(vec1, vec2)
            cross2 = np.cross(vec2, vec3)
            
            norm1 = np.linalg.norm(cross1)
            norm2 = np.linalg.norm(cross2)
            norm_vec2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0 or norm_vec2 == 0:
                energy_per_dihedral.append({
                    'atoms': (a+1, b+1, c+1, d+1),
                    'energy': 0.0,
                    'angle_deg': 0.0
                })
                continue
                
            cos_phi = np.dot(cross1, cross2) / (norm1 * norm2)
            cos_phi = np.clip(cos_phi, -1.0, 1.0)
            
            sin_phi = np.dot(np.cross(cross1, cross2), vec2) / (norm1 * norm2 * norm_vec2)
            phi = np.arctan2(sin_phi, cos_phi)
            
            # 2. Вычисление энергии
            Vn = dihedral['Vn']
            n = dihedral['n']
            gamma = dihedral['gamma']
            
            energy = (Vn / 2) * (1 + cos(n * phi - gamma))
            total_energy += energy
            
            # 3. Вычисление сил
            dEdphi = (Vn * n / 2) * sin(n * phi - gamma)
            
            # Производные угла по координатам атомов
            A = cross1
            B = cross2
            C = np.cross(vec2, A)
            
            dphi_dr1 = -vec2 * norm1 / (norm1**2 * norm_vec2)
            dphi_dr2 = (np.dot(vec1, vec2)/norm_vec2**2 - 1) * dphi_dr1 - np.dot(vec3, vec2)/norm_vec2**2 * (B / (norm2**2 * norm_vec2))
            dphi_dr3 = (np.dot(vec3, vec2)/norm_vec2**2 - 1) * (B / (norm2**2 * norm_vec2)) + np.dot(vec1, vec2)/norm_vec2**2 * dphi_dr1
            dphi_dr4 = B / (norm2**2 * norm_vec2) * norm_vec2
            
            # Применяем силы (F = -∇E)
            forces[a] -= dEdphi * dphi_dr1
            forces[b] -= dEdphi * dphi_dr2
            forces[c] -= dEdphi * dphi_dr3
            forces[d] -= dEdphi * dphi_dr4
            
            energy_per_dihedral.append({
                'atoms': (a+1, b+1, c+1, d+1),
                'energy': energy,
                'angle_deg': degrees(phi),
                'Vn': Vn,
                'n': n,
                'gamma': gamma
            })
        
        return total_energy, forces
    
    def print_energy_summary(self):
        """Выводит сводную информацию по торсионной энергии."""
        total_energy, _ = self.calculate_energy_and_forces()
        
        print(f"Общая энергия торсионных углов: {total_energy:.4f} kcal/mol")
        print("\nДетали по каждому торсиону:")
        print("-" * 80)
        for dihedral in self.dihedrals:
            a, b, c, d = dihedral['atoms']
            angle = self.calculate_dihedral_angle(a, b, c, d)
            energy = (dihedral['Vn'] / 2) * (1 + cos(dihedral['n'] * angle - dihedral['gamma']))
            
            print(f"Торсион {a+1}-{b+1}-{c+1}-{d+1}:")
            print(f"  Энергия: {energy:.4f} kcal/mol")
            print(f"  Угол: {degrees(angle):.2f}°")
            print(f"  Параметры: Vn={dihedral['Vn']:.2f}, n={dihedral['n']}, γ={dihedral['gamma']:.2f}")
            print("-" * 80)