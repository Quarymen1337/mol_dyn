import numpy as np

class Thermostat:
    def __init__(self, thermostat_type='none', target_temp=300.0, gamma=1.0, tau=0.1, kB=0.0019872041):
        """
        Инициализация термостата
        
        Параметры:
        - thermostat_type: тип термостата ('none', 'berendsen', 'langevin')
        - target_temp: целевая температура (K)
        - gamma: параметр затухания для термостата Ланжевена
        - tau: временной параметр для термостата Берендсена
        - kB: постоянная Больцмана (kcal/(mol·K))
        """
        self.type = thermostat_type
        self.target_temp = target_temp
        self.gamma = gamma
        self.tau = tau
        self.kB = kB
        
    def apply(self, atom_list, dt, current_temp=None):
        """
        Применение термостата к списку атомов
        
        Параметры:
        - atom_list: список атомов
        - dt: шаг по времени
        - current_temp: текущая температура системы (необходима для некоторых термостатов)
        """
        if self.type == 'none':
            return
            
        if self.type == 'berendsen':
            if current_temp is None:
                raise ValueError("Для термостата Берендсена необходимо указать текущую температуру")
            self._apply_berendsen(atom_list, dt, current_temp)
                
        elif self.type == 'langevin':
            self._apply_langevin(atom_list, dt)
    
    def _apply_berendsen(self, atom_list, dt, current_temp):
        """Применение термостата Берендсена"""
        scale = np.sqrt(1 + (dt/self.tau) * (self.target_temp/current_temp - 1))
        for atom in atom_list:
            atom.velocity *= scale
    
    def _apply_langevin(self, atom_list, dt):
        """Применение термостата Ланжевена"""
        gamma_dt = self.gamma * dt
        
        for atom in atom_list:
            sigma = np.sqrt(2 * self.gamma * self.kB * self.target_temp / 
                          (atom.mass * dt))
            random_force = np.random.normal(0, sigma, 3)
            atom.velocity = (atom.velocity * (1 - 0.5*gamma_dt) + 
                           random_force * dt) / (1 + 0.5*gamma_dt)