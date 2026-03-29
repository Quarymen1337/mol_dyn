import numpy as np
import math
from collections import defaultdict

def calculate_geometric_center(pdb_file):
    """Вычисляет геометрический центр молекулы (среднее координат)"""
    coords = []
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith(('ATOM', 'HETATM')):
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append([x, y, z])
    
    if not coords:
        return np.array([0.0, 0.0, 0.0])
    
    return np.mean(coords, axis=0)

def move_molecule(pdb_lines, displacement, chain_id=None):
    """Сдвигает молекулу на вектор displacement с возможным изменением chain_id"""
    new_lines = []
    for line in pdb_lines:
        if line.startswith(('ATOM', 'HETATM')):
            x = float(line[30:38]) + displacement[0]
            y = float(line[38:46]) + displacement[1]
            z = float(line[46:54]) + displacement[2]
            
            # Меняем chain_id если указан
            if chain_id is not None:
                new_line = line[:21] + chain_id + line[22:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
            else:
                new_line = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
                
            new_lines.append(new_line)
        elif line.startswith('TER'):
            # Сохраняем TER записи
            new_lines.append(line)
        else:
            new_lines.append(line)
    return new_lines

def merge_pdb_with_chains(file1, file2, output, radius=None, theta=None, phi=None, chain1='A', chain2='B'):
    """
    Объединяет два PDB-файла с указанием цепей.
    Если заданы radius, theta, phi - размещает file2 на сфере вокруг file1.
    Иначе просто объединяет с разными цепями.
    """
    # Читаем оба файла
    with open(file1, 'r') as f:
        pdb1_lines = f.readlines()
    
    with open(file2, 'r') as f:
        pdb2_lines = f.readlines()
    
    # Если заданы параметры сферы - вычисляем смещение
    if all(v is not None for v in [radius, theta, phi]):
        center1 = calculate_geometric_center(file1)
        center2 = calculate_geometric_center(file2)
        
        # Вектор смещения (сферические -> декартовы координаты)
        dx = radius * math.sin(theta) * math.cos(phi)
        dy = radius * math.sin(theta) * math.sin(phi)
        dz = radius * math.cos(theta)
        
        displacement = center1 + np.array([dx, dy, dz]) - center2
    else:
        displacement = np.zeros(3)
    
    # Модифицируем file2 (смещаем и меняем chain_id)
    moved_pdb2 = move_molecule(pdb2_lines, displacement, chain_id=chain2)
    
    # Модифицируем file1 (меняем chain_id)
    moved_pdb1 = move_molecule(pdb1_lines, np.zeros(3), chain_id=chain1)
    
    # Объединяем файлы с переиндексацией атомов
    atom_id = 1
    with open(output, 'w') as out:
        # Записываем file1 с chain1
        for line in moved_pdb1:
            if line.startswith(('ATOM', 'HETATM')):
                new_line = f"{line[:6]}{atom_id:>5}{line[11:]}"
                out.write(new_line)
                atom_id += 1
            elif line.startswith('TER'):
                out.write(line)
            else:
                out.write(line)
        
        # Добавляем TER между цепями
        out.write("TER\n")
        
        # Записываем file2 с chain2
        for line in moved_pdb2:
            if line.startswith(('ATOM', 'HETATM')):
                new_line = f"{line[:6]}{atom_id:>5}{line[11:]}"
                out.write(new_line)
                atom_id += 1
            elif line.startswith('TER'):
                out.write(line)
            else:
                out.write(line)
    
    print(f"✅ Готово! Молекулы объединены в цепи {chain1} и {chain2}")
    if radius is not None:
        print(f"Расстояние между центрами: {radius:.1f} Å")

# Пример использования
if __name__ == "__main__":
    # Простое объединение с разными цепями
    merge_pdb_with_chains(
        "protein.pdb", 
        "ligand.pdb", 
        "complex_AB.pdb",
        chain1='A',
        chain2='B'
    )
    
    # Или с размещением на сфере
    r = 30.0                     # Расстояние между центрами (ангстремы)
    theta = math.radians(45)     # θ = 45° (полярный угол)
    phi = math.radians(30)       # φ = 30° (азимутальный угол)
    
    merge_pdb_with_chains(
        "protein.pdb", 
        "ligand.pdb", 
        "complex_sphere.pdb",
        radius=r,
        theta=theta,
        phi=phi,
        chain1='A',
        chain2='B'
    )