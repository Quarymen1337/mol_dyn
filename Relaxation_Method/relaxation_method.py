import parmed as pmd
import numpy as np
import simtk.openmm as openmm
import simtk.unit as unit
import simtk.openmm.app as app
import time
import sys
from functools import partial

class MolecularRelaxation:
    def __init__(self, prmtop_filename, pdb_filename, platform_name='Reference'):
        """
        Инициализация класса для релаксации молекулярной системы.
        
        Параметры:
            prmtop_filename (str): Файл с топологией и параметрами (AMBER prmtop)
            pdb_filename (str): Файл с начальными координатами (PDB)
            platform_name (str): Платформа OpenMM для вычислений ('Reference', 'CPU', 'CUDA', etc.)
        """
        self.prmtop_filename = prmtop_filename
        self.pdb_filename = pdb_filename
        self.platform_name = platform_name
        
        # Константы методов невалентных взаимодействий
        self.CutoffNonPeriodic = app.CutoffNonPeriodic
        self.CutoffPeriodic = app.CutoffPeriodic
        self.PME = app.PME
        self.NoCutoff = app.NoCutoff
        
        # Константы ограничений
        self.HBonds = app.HBonds
        self.AllBonds = app.AllBonds
        self.HAngles = app.HAngles
        
        # Единицы измерения
        self.nanometer = unit.nanometer
        self.picoseconds = unit.picoseconds
        self.kilojoule_per_mole = unit.kilojoule_per_mole
        
        # Инициализация переменных
        self.parmed_structure = None
        self.initial_positions_nm = None
        self.masses_amu = None
        self.context = None
        
    def load_structure_and_parameters(self):
        """
        Загружает топологию, параметры из prmtop и начальные координаты из pdb.
        """
        print(f"Загрузка топологии и параметров из '{self.prmtop_filename}'...")
        self.parmed_structure = pmd.load_file(self.prmtop_filename)

        print(f"Загрузка структуры (координат) из '{self.pdb_filename}'...")
        pdb_structure = pmd.load_file(self.pdb_filename)

        if pdb_structure.positions is None:
            raise ValueError(f"Не удалось загрузить координаты из {self.pdb_filename}. Убедитесь, что файл PDB корректен.")
        if len(self.parmed_structure.atoms) != len(pdb_structure.atoms):
            raise ValueError(f"Количество атомов в prmtop ({len(self.parmed_structure.atoms)}) и pdb ({len(pdb_structure.atoms)}) не совпадает!")

        self.parmed_structure.positions = pdb_structure.positions
        self.initial_positions_nm = self.parmed_structure.positions.value_in_unit(self.nanometer)
        self.masses_amu = np.array([atom.mass for atom in self.parmed_structure.atoms])

        print("Структура, параметры и начальные координаты загружены.")
        
    def create_openmm_context(self):
        """
        Создает OpenMM System и Context на основе структуры ParmEd.
        """
        print("Создание OpenMM System из структуры ParmEd...")
        openmm_system = self.parmed_structure.createSystem(
            nonbondedMethod=self.CutoffNonPeriodic,
            nonbondedCutoff=1.0 * self.nanometer,
            constraints=None,
            rigidWater=False
        )

        print(f"Используемая платформа OpenMM: {self.platform_name}")
        try:
            platform = openmm.Platform.getPlatformByName(self.platform_name)
            print(f"Успешно инициализирована платформа: {platform.getName()}")
        except Exception as e:
            print(f"Предупреждение: Платформа '{self.platform_name}' недоступна. Попытка использовать 'Reference'.")
            try:
                platform = openmm.Platform.getPlatformByName('Reference')
                print("Успешно инициализирована платформа: Reference")
            except Exception as ref_e:
                raise RuntimeError(f"Не удалось инициализировать ни платформу '{self.platform_name}', ни 'Reference'.") from ref_e

        print("Создание OpenMM Context...")
        integrator = openmm.VerletIntegrator(1.0 * self.picoseconds)
        self.context = openmm.Context(openmm_system, integrator, platform)
        print("OpenMM System и Context созданы.")
        
    def calculate_forces_and_potential_energy_openmm(self, positions_nm):
        """
        Рассчитывает силы и потенциальную энергию для заданных положений.
        """
        if self.context is None:
            print("ОШИБКА: OpenMM Context равен None!")
            raise ValueError("OpenMM Context не инициализирован.")

        if np.isnan(positions_nm).any():
            print("ОШИБКА: Обнаружены значения NaN в положениях!")
            raise ValueError("Положения содержат значения NaN.")
        if np.isinf(positions_nm).any():
            print("ОШИБКА: Обнаружены бесконечные значения в положениях!")
            raise ValueError("Положения содержат бесконечные значения.")

        positions_quantity = unit.Quantity(positions_nm, self.nanometer)

        try:
            self.context.setPositions(positions_quantity)
        except Exception as e:
            print(f"ОШИБКА: Не удалось установить положения в OpenMM Context: {e}")
            import traceback
            traceback.print_exc()
            raise

        try:
            state = self.context.getState(getForces=True, getEnergy=True)
        except Exception as e:
            print(f"ОШИБКА: Не удалось вызвать context.getState(getForces=True, getEnergy=True): {e}")
            raise

        try:
            forces_kj_per_mol_nm = state.getForces(asNumpy=True).value_in_unit(self.kilojoule_per_mole/self.nanometer)
            potential_energy_kj_per_mol = state.getPotentialEnergy().value_in_unit(self.kilojoule_per_mole)
        except Exception as e:
            print(f"ОШИБКА: Не удалось извлечь Forces или PotentialEnergy из State: {e}")
            raise

        return forces_kj_per_mol_nm, potential_energy_kj_per_mol
    
    @staticmethod
    def calculate_kinetic_energy(velocities_nm_ps, masses_amu):
        """
        Рассчитывает кинетическую энергию системы вручную.
        """
        masses_broadcast = masses_amu[:, np.newaxis]
        v_squared = np.sum(velocities_nm_ps**2, axis=1)
        ke_amu_nm2_ps2 = 0.5 * np.sum(masses_broadcast.flatten() * v_squared)
        
        # Преобразование единиц (1 а.е.м. * нм^2 / пс^2 = 1 кДж/моль)
        kinetic_energy_kj_per_mol = ke_amu_nm2_ps2 * 1.0
        
        return kinetic_energy_kj_per_mol
    
    def relax_molecule(self, dt=0.001, n_steps=10000, damping_factor=0.99, damping_interval=100, 
                      max_force_threshold=0.1, step_energy_diff_threshold=None, 
                      energy_window_steps=20, energy_window_threshold=1.0, verbose=True):
        """
        Выполняет релаксацию молекулярной системы.
        """
        if self.parmed_structure is None or self.context is None:
            raise RuntimeError("Сначала необходимо загрузить структуру и создать контекст OpenMM.")
            
        n_atoms = len(self.parmed_structure.atoms)
        initial_velocities_nm_ps = np.zeros((n_atoms, 3))
        
        force_calculation_function = partial(self.calculate_forces_and_potential_energy_openmm)
        
        return self._relax_molecule_md_manual_integration(
            initial_positions=self.initial_positions_nm,
            initial_velocities=initial_velocities_nm_ps,
            masses=self.masses_amu,
            calculate_forces_and_potential_energy_func=force_calculation_function,
            dt=dt,
            n_steps=n_steps,
            damping_factor=damping_factor,
            damping_interval=damping_interval,
            max_force_threshold=max_force_threshold,
            step_energy_diff_threshold=step_energy_diff_threshold,
            energy_window_steps=energy_window_steps,
            energy_window_threshold=energy_window_threshold,
            verbose=verbose
        )
    
    def _relax_molecule_md_manual_integration(self, initial_positions, initial_velocities, masses,
                                            calculate_forces_and_potential_energy_func, dt=0.001, 
                                            n_steps=10000, damping_factor=0.99, damping_interval=100,
                                            max_force_threshold=0.1, step_energy_diff_threshold=None,
                                            energy_window_steps=20, energy_window_threshold=1.0,
                                            verbose=True):
        """
        Внутренний метод для выполнения релаксации с ручной интеграцией.
        """
        positions = np.copy(initial_positions)
        velocities = np.copy(initial_velocities)
        masses_broadcast = masses[:, np.newaxis]

        potential_energies_history = []
        kinetic_energies_history = []
        max_forces_history = []

        if verbose:
            print(f"\nНачало МД релаксации с ручной интеграцией (до {n_steps} шагов).")
            print(f"Шаг по времени (dt): {dt} ps")
            print(f"Параметры гашения: factor={damping_factor}, interval={damping_interval} шагов.")
            print(f"Порог сходимости (макс. сила): {max_force_threshold:.4f} kJ/mol/nm")

        start_time = time.time()

        try:
            forces, current_potential_energy = calculate_forces_and_potential_energy_func(positions)
        except Exception as e:
            print(f"\nОШИБКА: Сбой при начальном расчете сил/потенциальной энергии: {e}")
            return positions, potential_energies_history, kinetic_energies_history, max_forces_history

        current_kinetic_energy = self.calculate_kinetic_energy(velocities, masses)

        potential_energies_history.append(current_potential_energy)
        kinetic_energies_history.append(current_kinetic_energy)
        max_forces_history.append(np.max(np.abs(forces)))

        if verbose:
            print(f"Шаг 0: Потенциальная энергия: {potential_energies_history[-1]:.4f} kJ/mol")
            print(f"Шаг 0: Кинетическая энергия: {kinetic_energies_history[-1]:.4f} kJ/mol")
            print(f"Шаг 0: Начальная максимальная сила: {max_forces_history[-1]:.4f} kJ/mol/nm")

        for step in range(n_steps):
            # Velocity Verlet integration
            accelerations = forces / masses_broadcast
            velocities_half_step = velocities + 0.5 * accelerations * dt
            positions += velocities_half_step * dt

            try:
                forces, current_potential_energy = calculate_forces_and_potential_energy_func(positions)
            except Exception as e:
                print(f"\nОШИБКА: Сбой при расчете сил и потенциальной энергии на шаге {step+1}: {e}")
                break

            accelerations_new = forces / masses_broadcast
            velocities = velocities_half_step + 0.5 * accelerations_new * dt

            if (step + 1) % damping_interval == 0:
                velocities *= damping_factor

            current_kinetic_energy = self.calculate_kinetic_energy(velocities, masses)

            potential_energies_history.append(current_potential_energy)
            kinetic_energies_history.append(current_kinetic_energy)
            current_max_force = np.max(np.abs(forces))
            max_forces_history.append(current_max_force)

            # Check convergence criteria
            if current_max_force < max_force_threshold:
                if verbose:
                    print(f"\nСходимость достигнута на шаге {step+1} по критерию максимальной силы.")
                    print(f"  Финальная максимальная сила: {max_forces_history[-1]:.4f} kJ/mol/nm (Порог: {max_force_threshold:.4f})")
                break

            if step_energy_diff_threshold is not None and step > 0:
                previous_potential_energy = potential_energies_history[-2]
                energy_diff = abs(current_potential_energy - previous_potential_energy)
                if energy_diff < step_energy_diff_threshold:
                    if verbose:
                        print(f"\nСходимость достигнута на шаге {step+1} по критерию разности потенциальной энергии.")
                    break

            if (energy_window_threshold is not None and 
                len(potential_energies_history) > energy_window_steps):
                criterion = True
                for i in range(-(energy_window_steps + 1), -1):
                    energy_n_steps_ago = potential_energies_history[i]
                    energy_diff_window = abs(current_potential_energy - energy_n_steps_ago)
                    if energy_diff_window > energy_window_threshold:
                        criterion = False
                if criterion:
                    if verbose:
                        print(f"\nСходимость достигнута на шаге {step+1} по критерию изменения энергии за {energy_window_steps} шагов.")
                    break

            if verbose:
                print(f"Шаг {step+1}/{n_steps}: Макс. сила={max_forces_history[-1]:.4f} kJ/mol/nm, Энергия (Пот)={potential_energies_history[-1]:.4f} kJ/mol")

        end_time = time.time()
        elapsed_time = end_time - start_time

        if verbose and max_forces_history[-1] >= max_force_threshold:
            print(f"\nДостигнуто максимальное количество шагов ({n_steps}). Порог сходимости ({max_force_threshold:.4f} kJ/mol/nm) не достигнут.")

        if verbose:
            print(f"\nСимуляция завершена за {elapsed_time:.2f} секунд.")
            print(f"Выполнено {step + 1} шагов.")

        return positions, potential_energies_history, kinetic_energies_history, max_forces_history
