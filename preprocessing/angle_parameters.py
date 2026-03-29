import parmed as pmd
import numpy as np

class AngleParametersExtractor:
    def __init__(self, prmtop_path):
        """
        Инициализирует экстрактор параметров углов из файла топологии AMBER.
        
        Args:
            prmtop_path (str): Путь к файлу топологии (.prmtop)
        """
        try:
            self.prmtop = pmd.load_file(prmtop_path)
            self.angle_parameters = []
            self._extract_angle_parameters()
        except Exception as e:
            raise ValueError(f"Ошибка загрузки файла топологии: {str(e)}")
    
    def _extract_angle_parameters(self):
        if not hasattr(self.prmtop, 'angles') or len(self.prmtop.angles) == 0:
            raise ValueError("Файл топологии не содержит информации об углах")
        
        for angle in self.prmtop.angles:
            if not hasattr(angle, 'type') or angle.type is None:
                print(f"Предупреждение: угол {angle.atom1.idx+1}-{angle.atom2.idx+1}-{angle.atom3.idx+1} не имеет типа")
                continue
            
            try:
                k = angle.type.k  # Жесткость в kcal/(mol·rad²) (стандарт для AMBER)
                theta0_deg = angle.type.theteq  # Равновесный угол в градусах!
                
                # Проверка на корректность угла (0° < θ0 < 180°)
                if not (0 < theta0_deg < 180):
                    raise ValueError(f"Некорректное значение угла: {theta0_deg}°")
                
                self.angle_parameters.append({
                    "atoms": (angle.atom1.idx + 1, angle.atom2.idx + 1, angle.atom3.idx + 1),
                    "k": k,
                    "theta0_deg": theta0_deg,
                    "theta0_rad": np.radians(theta0_deg)  # Конвертируем в радианы
                })
                
            except Exception as e:
                print(f"Ошибка при обработке угла {angle.atom1.idx+1}-{angle.atom2.idx+1}-{angle.atom3.idx+1}: {str(e)}")
                continue
    
    def get_all_angles(self):
        """Возвращает список всех параметров углов."""
        return self.angle_parameters
    
    def get_angle_by_atoms(self, atom_indices):
        """
        Возвращает параметры угла по индексам атомов (1-based).
        
        Args:
            atom_indices (tuple): Кортеж из трех индексов атомов (начинаются с 1)
        """
        if not isinstance(atom_indices, tuple) or len(atom_indices) != 3:
            raise ValueError("Индексы атомов должны быть кортежем из трех элементов")
            
        for angle in self.angle_parameters:
            if angle["atoms"] == atom_indices:
                return angle
        return None
    
    def print_summary(self, max_angles=10):
        """Печатает сводную информацию о углах."""
        total = len(self.angle_parameters)
        print(f"Найдено {total} углов")
        print("Первые {} углов:".format(min(max_angles, total)))
        
        for i, param in enumerate(self.angle_parameters[:max_angles]):
            print(f"\nУгол {i+1}: атомы {param['atoms']}")
            print(f"  Силовая постоянная (k): {param['k']:.2f} kcal/(mol·rad²)")
            print(f"  Равновесный угол: {param['theta0_deg']:.2f}° ({param['theta0_rad']:.4f} рад)")
        
        if total > max_angles:
            print(f"\n... и еще {total - max_angles} углов не показано")

    def save_to_file(self, filename):
        """Сохраняет параметры углов в файл."""
        try:
            with open(filename, 'w') as f:
                for param in self.angle_parameters:
                    line = (f"Атомы: {param['atoms']}, "
                            f"k: {param['k']:.2f} kcal/(mol·rad²), "
                            f"θ0: {param['theta0_deg']:.2f}°\n")
                    f.write(line)
            print(f"Параметры сохранены в {filename}")
        except Exception as e:
            print(f"Ошибка при сохранении: {str(e)}")