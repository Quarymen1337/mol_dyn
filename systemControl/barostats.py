import numpy as np

class Barostat:
    def __init__(self, barostat_type='none', target_press=1.0, tau=1.0, 
                 compressibility=4.5e-5, kB=0.0019872041, atm_to_kcal=0.000101325):
        """
        Инициализация баростата
        
        Параметры:
        - barostat_type: тип баростата ('none', 'berendsen')
        - target_press: целевое давление (atm)
        - tau: временной параметр для баростата
        - compressibility: сжимаемость системы (atm^-1)
        - kB: постоянная Больцмана (kcal/(mol·K))
        - atm_to_kcal: коэффициент перевода atm*A^3 в kcal/mol
        """
        self.type = barostat_type
        self.target_press = target_press
        self.tau = tau
        self.compressibility = compressibility
        self.kB = kB
        self.kcal_to_atm = 1 / atm_to_kcal  # Conversion factor: 1 kcal/mol = 9869.33 atm*A^3
        
    def apply(self, atom_list, box_size, virial, volume, dt, current_press=None):
        """
        Применение баростата
        
        Параметры:
        - atom_list: список атомов
        - box_size: размеры расчетной ячейки
        - virial: вириал системы
        - volume: текущий объем системы
        - dt: шаг по времени
        - current_press: текущее давление системы
        """
        if self.type == 'none':
            return box_size  # возвращаем неизмененный размер ячейки
            
        if current_press is None:
            raise ValueError("Для баростата необходимо указать текущее давление")
        
        if self.type == 'berendsen':
            return self._apply_berendsen(atom_list, box_size, dt, current_press)
    
    def _apply_berendsen(self, atom_list, box_size, dt, current_press):
        """Применение баростата Берендсена"""
        # Berendsen barostat (isotropic scaling)
        mu = (1 + (dt/self.tau) * self.compressibility * 
             (self.target_press - current_press)) ** (1/3)
        
        # Scale box and positions
        new_box_size = box_size * mu
        for atom in atom_list:
            atom.position *= mu
        
        # Scale velocities to conserve temperature
        for atom in atom_list:
            atom.velocity /= np.sqrt(mu)
        
        return new_box_size