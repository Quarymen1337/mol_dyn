import numpy as np

def calculate_coulomb(atom_coords, atom_charges, box_size, cutoff=None):
    """
    Рассчитывает кулоновский потенциал и силы для системы атомов с учетом PBC
    
    Параметры:
        atom_coords (np.array): массив координат атомов (N x 3)
        atom_charges (np.array): массив зарядов атомов (N)
        box_size (np.array): размеры периодической ячейки (3)
        cutoff (float, optional): радиус обрезания взаимодействий
        
    Возвращает:
        total_potential (float): полный кулоновский потенциал системы
        forces (np.array): силы, действующие на каждый атом (N x 3)
    """
    n_atoms = len(atom_charges)
    total_potential = 0.0
    forces = np.zeros((n_atoms, 3))
    
    # Константа преобразования (в единицах kcal·mol⁻¹·Å·e⁻²)
    k = 332.0636
    
    # Преобразуем box_size в numpy array на случай, если передали список
    box_size = np.asarray(box_size)
    
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            # Вектор расстояния между атомами с учетом PBC (минимальное изображение)
            r_vec = atom_coords[j] - atom_coords[i]
            r_vec = r_vec - np.round(r_vec / box_size) * box_size
            
            r = np.linalg.norm(r_vec)
            
            # Проверка радиуса обрезания
            if cutoff is not None and r > cutoff:
                continue
            
            # Кулоновский потенциал между парой атомов
            potential = k * atom_charges[i] * atom_charges[j] / r
            total_potential += potential
            
            # Сила между парой атомов (F = -∇U)
            force_magnitude = k * atom_charges[i] * atom_charges[j] / (r**3)
            force = force_magnitude * r_vec
            
            # Применяем силу к обоим атомам (3-й закон Ньютона)
            forces[i] += force
            forces[j] -= force
    
    return total_potential, forces