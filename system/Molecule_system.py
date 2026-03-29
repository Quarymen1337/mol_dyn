from mol_dynamics.system.Atom import Atom
from mol_dynamics.preprocessing.parsing_charges import PrmtopChargeReader
from mol_dynamics.preprocessing.mass import AtomicMassCalculator
from mol_dynamics.preprocessing.parsing_pdb import PDBParser
from mol_dynamics.preprocessing.lennard_jones_potential import LJParameterExtractor
from mol_dynamics.calculators.lennard_jones_potential import LennardJonesCalculator
from mol_dynamics.calculators.harmonic_potential import HarmonicBondPotential
from mol_dynamics.preprocessing.harmonic_potential import BondParametersExtractor
from mol_dynamics.preprocessing.angle_parameters import AngleParametersExtractor
from mol_dynamics.calculators.angle_potential import calculate_all_angle_forces
from mol_dynamics.calculators.dihedrals_potential import TorsionEnergyCalculator
from mol_dynamics.calculators.coulomb_potential import calculate_coulomb
from mol_dynamics.calculators.lennard_jones_potential import load_parameters_from_prmtop_pdb

import numpy as np
import parmed as pmd


class Molecule_System():
    def __init__(self, PRMTOP, PDB, box_size, temperature=300, lj_cutoff=12.0, lj_switch_dist=10.0):
        self.PRMTOP = PRMTOP
        self.PDB = PDB
        self.atom_list = []
        self.temperature = temperature
        self.box_size = np.array(box_size) if isinstance(box_size, (list, tuple)) else np.array([box_size]*3)
        self.lj_cutoff = lj_cutoff
        self.lj_switch_dist = lj_switch_dist

        self.bond_params = []
        self.sigmas = []
        self.epsilons = []
        self.angle_params = None


        # Загружаем все атомы в систему 
        self._load_atoms_()
        self._check_box_size()  # Проверяем размеры коробки
        self._load_parametrs_()
        
        # Инициализация калькулятора LJ с параметрами обрезания
        self.lj_calculator = LennardJonesCalculator(cutoff=self.lj_cutoff)

        # Инициализация начальных скоростей
        self._initialize_velocities_()
        self.energy_system = 0

    def _load_atoms_(self):
        reader = (
        PrmtopChargeReader(self.PRMTOP)
            .load()
            .parse_charges()
        )
 
        parser = PDBParser(self.PDB)
        all_atoms = parser.list_all_atoms()
        parm = pmd.load_file(self.PRMTOP)
        masses = [atom.mass for atom in parm.atoms]
        charges = reader.get_charges()
        for i in all_atoms:
            atom_name = i['atom_name']
            element = i['element']
            id = i['serial']
            mass = masses[id - 1]
            charge = charges[id - 1]
            position = [i['x'], i['y'], i['z']]
            self.atom_list.append(Atom(atom_name, element, mass, charge, position))



    def _load_parametrs_(self):
        # Загрузка параметров LJ
        _, self.sigmas, self.epsilons = load_parameters_from_prmtop_pdb(self.PRMTOP, self.PDB)

        # Загрузка параметров Bond
        extractor_bond = BondParametersExtractor(self.PRMTOP)
        self.bond_params = extractor_bond.extract_bond_parameters(True)

        # Загрузка параметров Angle
        extractor = AngleParametersExtractor(self.PRMTOP)
        self.angle_params = extractor.get_all_angles()

    def _get_atoms_pos_(self):
        positions = []
        for i in self.atom_list:
            positions.append(i.position)
        return positions

    def _check_box_size(self):
        """Проверяет, что коробка достаточно велика для молекулы"""
        positions = self._get_atoms_pos_()
        min_coords = np.min(positions, axis=0)
        max_coords = np.max(positions, axis=0)
        mol_size = max_coords - min_coords
        
        if np.any(mol_size > self.box_size):
            raise ValueError(f"Молекула слишком большая для коробки. Размер молекулы: {mol_size}, размер коробки: {self.box_size}")
        
        # Рекомендуемый буфер (минимум 5 Å по каждому измерению)
        buffer = np.maximum(5.0, 0.2 * mol_size)
        if np.any(mol_size + buffer > self.box_size):
            print(f"Предупреждение: коробка маловата. Рекомендуемый минимальный размер: {mol_size + buffer}")

    def _apply_pbc(self, position):
        """Применяет периодические граничные условия к позиции"""
        return position - self.box_size * np.floor(position / self.box_size)



    def _initialize_velocities_(self):
        # Инициализация скоростей с помощью М-Б
        kB = 1.380649e-23
        for atom in self.atom_list:
            stddev = np.sqrt(kB * self.temperature / atom.mass)
            atom.velocity = np.random.normal(0, stddev, 3)

        # Удаление движения центра масс
        total_momentum = sum(atom.mass * atom.velocity for atom in self.atom_list)
        total_mass = sum(atom.mass for atom in self.atom_list)
        v_cm = total_momentum / total_mass

        for atom in self.atom_list:
            atom.velocity -= v_cm


        
    def _compute_force_(self):
        positions = np.array(self._get_atoms_pos_())
        charges = np.array(self._get_atom_charge())

        # 1. Леннард-Джонс с PBC
        lj_energy, lj_forces = self.lj_calculator.compute_total_energy_and_forces(
            positions, self.sigmas, self.epsilons, box_size=self.box_size
        )

        # 2. Гармонические связи (без PBC - внутримолекулярные)
        bond_potential = HarmonicBondPotential(self.bond_params)
        bond_energy, bond_forces = bond_potential.compute_potential_and_forces(positions)

        # 3. Угловые взаимодействия (без PBC)
        angle_forces, angle_energy = calculate_all_angle_forces(positions, self.angle_params)

        # 4. Торсионные взаимодействия (без PBC)
        torsion = TorsionEnergyCalculator(self.PRMTOP, positions)
        torsion_energy, torsion_forces = torsion.calculate_energy_and_forces()

        # 5. Кулоновские взаимодействия с PBC
        c_potential, c_forces = calculate_coulomb(
            positions,
            charges,
            box_size=self.box_size,
            cutoff=self.lj_cutoff
        )

        # Суммируем все силы и энергии
        atoms_force = lj_forces + c_forces + angle_forces + bond_forces + torsion_forces
        total_energy = lj_energy + np.abs(c_potential) + angle_energy + bond_energy + torsion_energy

        return atoms_force, total_energy, {
            'lj': lj_forces,
            'bond': bond_forces,
            'angle': angle_forces,
            'torsion': torsion_forces,
            'coulomb': c_forces
        }

    def update_force_and_energy_atom(self):
        """Обновляет силы и энергию для всех атомов с учетом PBC"""
        atoms_force, energy, force_components = self._compute_force_()
        self.energy_system = energy

        for i, atom in enumerate(self.atom_list):
            atom.force = atoms_force[i]
            atom.position = self._apply_pbc(atom.position)

    def _get_atom_charge(self):
        charges = []
        for atom in self.atom_list:
            charges.append(atom.charge)
        return charges