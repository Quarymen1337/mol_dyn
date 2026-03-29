from mol_dynamics.system.Molecule_system import Molecule_System
from mol_dynamics.systemControl.thermostats import Thermostat
from mol_dynamics.systemControl.barostats import Barostat
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Any, Optional, Tuple


class Integrator:
    def __init__(self, PRMTOP, PDB, box_size, lj_cutoff=0.8, temperature=300.0, 
                 pressure=1.0, thermostat_type='langevin', barostat_type='berendsen',
                 gamma=1.0, pressure_tau=1.0, compressibility=4.5e-5):
        """
        Инициализация интегратора
        
        Параметры:
        - PRMTOP: топологический файл системы
        - PDB: файл координат
        - box_size: размеры расчетной ячейки
        - lj_cutoff: радиус обрезания для потенциала Леннард-Джонса
        - temperature: целевая температура (K)
        - pressure: целевое давление (atm)
        - thermostat_type: тип термостата
        - barostat_type: тип баростата
        - gamma: параметр затухания для термостата
        - pressure_tau: временной параметр для баростата
        - compressibility: сжимаемость системы
        """
        self.mol_system = Molecule_System(
            PRMTOP, 
            PDB, 
            box_size=box_size,
            lj_cutoff=lj_cutoff
        )
        self.box_size = np.array(box_size)
        self.initial_box_size = np.array(box_size)
        self.dt = 0
        
        # Инициализация термостата и баростата
        self.thermostat = Thermostat(
            thermostat_type=thermostat_type,
            target_temp=temperature,
            gamma=gamma,
            tau=0.1
        )
        
        self.barostat = Barostat(
            barostat_type=barostat_type,
            target_press=pressure,
            tau=pressure_tau,
            compressibility=compressibility
        )
        
        # История симуляции
        self.temperature_history = []
        self.pressure_history = []
        self.energy_history = []
        self.volume_history = []

    def integrate(self, TIME_STEP):
        """Выполняет один шаг интегрирования (Velocity Verlet)"""
        self.dt = TIME_STEP
        
        # 1. Обновление сил и энергии
        self.mol_system.update_force_and_energy_atom()
        
        # Расчет текущих параметров
        kinetic_energy = self._calculate_kinetic_energy()
        potential_energy = self.mol_system.energy_system
        total_energy = kinetic_energy + potential_energy
        current_temp = 2 * kinetic_energy / ((3 * len(self.mol_system.atom_list) - 3) * self.thermostat.kB)  # Расчет температуры без записи в историю
        current_press, virial, volume = self._calculate_pressure()
        
        # Сохраняем старые силы
        old_forces = [atom.force.copy() for atom in self.mol_system.atom_list]
        
        # 2. Обновление позиций
        for atom in self.mol_system.atom_list:
            acceleration = atom.force / atom.mass
            atom.position += atom.velocity * self.dt + 0.5 * acceleration * (self.dt ** 2)
            atom.position = self._apply_pbc(atom.position)
        
        # 3. Применяем баростат
        self.box_size = self.barostat.apply(
            self.mol_system.atom_list,
            self.box_size,
            virial,
            volume,
            self.dt,
            current_press
        )
        
        # 4. Обновление сил
        self.mol_system.update_force_and_energy_atom()

        # 5. Применяем термостат (первая половина для Langevin)
        if self.thermostat.type == 'langevin':
            self.thermostat.apply(self.mol_system.atom_list, self.dt, current_temp)
        
        # 6. Обновление скоростей
        for atom, f_old in zip(self.mol_system.atom_list, old_forces):
            a_old = f_old / atom.mass
            a_new = atom.force / atom.mass
            atom.velocity += 0.5 * (a_old + a_new) * self.dt

        # 7. Применяем термостат (вторая половина)
        if self.thermostat.type != 'none':
            self.thermostat.apply(self.mol_system.atom_list, self.dt, current_temp)
        
        # Расчет новых параметров
        new_kinetic_energy = self._calculate_kinetic_energy()
        new_potential_energy = self.mol_system.energy_system
        new_total_energy = new_kinetic_energy + new_potential_energy
        new_press, _, new_volume = self._calculate_pressure()
        
        # Записываем температуру в историю (только один раз на шаг)
        self.temperature_history.append(current_temp)
        
        # Сохранение истории
        self._save_history(
            kinetic_energy, potential_energy, total_energy,
            new_kinetic_energy, new_potential_energy, new_total_energy,
            new_press, new_volume
        )
        
        return {
            'energy': new_potential_energy,
            'temperature': current_temp,
            'pressure': new_press,
            'volume': new_volume,
            'kinetic_energy': new_kinetic_energy,
            'potential_energy': new_potential_energy,
            'total_energy': new_total_energy
        }


    def _save_history(self, ke, pe, te, new_ke, new_pe, new_te, press, vol):
        """Сохраняет текущее состояние в историю"""
        self.energy_history.append({
            'step': len(self.energy_history),
            'kinetic': ke,
            'potential': pe,
            'total': te,
            'new_kinetic': new_ke,
            'new_potential': new_pe,
            'new_total': new_te
        })
        self.pressure_history.append(press)
        self.volume_history.append(vol)

    def _calculate_kinetic_energy(self):
        """Вычисляет кинетическую энергию системы"""
        return sum(0.5 * atom.mass * np.sum(atom.velocity**2) for atom in self.mol_system.atom_list)
    
    def _calculate_pressure(self):
        """Вычисляет давление системы"""
        kinetic_energy = self._calculate_kinetic_energy()
        current_temp = self._calculate_temperature()
        N = len(self.mol_system.atom_list)
        volume = np.prod(self.box_size)
        
        virial = sum(np.dot(atom.position, atom.force) for atom in self.mol_system.atom_list)
        pressure = (N * self.thermostat.kB * current_temp + virial/3.0) / volume * self.barostat.kcal_to_atm
        
        return pressure, virial, volume

    def _calculate_temperature(self):
        """Вычисляет текущую температуру системы (без записи в историю)"""
        kinetic_energy = self._calculate_kinetic_energy()
        dof = 3 * len(self.mol_system.atom_list) - 3 
        return 2 * kinetic_energy / (dof * self.thermostat.kB) if dof > 0 else 0.0

    def _apply_pbc(self, position):
        """Применение периодических граничных условий"""
        return position - self.box_size * np.floor(position / self.box_size)
    
    def check_close_atoms(self, positions, threshold=0.8):
        """Проверка на слишком близкое расположение атомов"""
        n = len(positions)
        for i in range(n):
            for j in range(i+1, n):
                diff = positions[j] - positions[i]
                dist = np.linalg.norm(diff)
                if dist < threshold:
                    print(f"Пары атомов {i+1} и {j+1} слишком близко: {dist:.3f} Å")

    def minimize(self, max_steps=1000, force_tol=1.0, energy_tol=0.1, 
                initial_step=10e-9, max_step=0.01, adaptive=True):
        """Минимизация энергии системы"""
        self.check_close_atoms(self.mol_system._get_atoms_pos_(), threshold=0.8)

        print("Начало минимизации...")
        previous_energy = float('inf')
        step_size = initial_step
        
        for step in range(max_steps):
            self.mol_system.update_force_and_energy_atom()
            current_energy = self.mol_system.energy_system
            max_force = max(np.linalg.norm(atom.force) for atom in self.mol_system.atom_list)
            
            energy_diff = abs(previous_energy - current_energy)
            print(f"Шаг {step}: E = {current_energy:.3f}, ΔE = {energy_diff:.3f}, max|F| = {max_force:.3f}, step_size = {step_size:.15f}")
            
            if max_force < force_tol and energy_diff < energy_tol:
                print(f"Минимизация завершена на шаге {step}")
                print(f"Финальная энергия: {current_energy:.3f}, max|F| = {max_force:.3f}")
                return True
            
            old_positions = [atom.position.copy() for atom in self.mol_system.atom_list]
            
            for atom in self.mol_system.atom_list:
                atom.position -= step_size * atom.force / atom.mass
                atom.position = self._apply_pbc(atom.position)
            
            self.mol_system.update_force_and_energy_atom()
            new_energy = self.mol_system.energy_system
            
            if adaptive and new_energy > current_energy:
                print(f"Энергия выросла с {current_energy:.3f} до {new_energy:.3f}, откат и уменьшение шага.")
                for atom, pos in zip(self.mol_system.atom_list, old_positions):
                    atom.position = pos
                step_size = min(initial_step, step_size / 2)
            else:
                if adaptive:
                    step_size = min(step_size * 1.1, max_step)
                previous_energy = new_energy
        
        print(f"Минимизация не сошлась за {max_steps} шагов!")
        print(f"Текущая энергия: {self.mol_system.energy_system:.3f}, max|F| = {max_force:.3f}")
        return False

    def run(self, N_STEP, dt):
        """Запуск симуляции на N_STEP шагов"""
        coord = []
        self.mol_system.update_force_and_energy_atom()
        coord.append(self.mol_system._get_atoms_pos_())
        
        for step in range(N_STEP):
            time_int = self.integrate(dt)
            coord.append(self.mol_system._get_atoms_pos_())
            
        return coord

    def plot_energies(self):
        """Графики энергий"""
        if not self.energy_history:
            print("No energy data to plot")
            return
            
        steps = [e['step'] for e in self.energy_history]
        kinetic = [e['kinetic'] for e in self.energy_history]
        potential = [e['potential'] for e in self.energy_history]
        total = [e['total'] for e in self.energy_history]
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(steps, kinetic, label='Kinetic Energy')
        plt.plot(steps, potential, label='Potential Energy')
        plt.xlabel('Step')
        plt.ylabel('Energy (kcal/mol)')
        plt.title('Energy Components')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(steps, total, label='Total Energy', color='green')
        plt.xlabel('Step')
        plt.ylabel('Energy (kcal/mol)')
        plt.title('Total Energy Conservation')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()

    def plot_pressure(self):
        """График давления"""
        plt.figure(figsize=(10, 5))
        plt.plot(self.pressure_history)
        plt.axhline(y=self.barostat.target_press, color='r', linestyle='--', 
                   label=f'Target: {self.barostat.target_press:.1f} atm')
        plt.xlabel('Step')
        plt.ylabel('Pressure (atm)')
        plt.title(f'Pressure evolution ({self.barostat.type} barostat)')
        plt.legend()
        plt.grid(True)
        plt.show()

    def plot_temperature(self):
        """График температуры"""
        plt.figure(figsize=(10, 5))
        plt.plot(self.temperature_history)
        plt.axhline(y=self.thermostat.target_temp, color='r', linestyle='--', 
                   label=f'Target: {self.thermostat.target_temp} K')
        plt.xlabel('Step')
        plt.ylabel('Temperature (K)')
        plt.title(f'Temperature evolution ({self.thermostat.type} thermostat)')
        plt.legend()
        plt.grid(True)
        plt.show()