class PrmtopChargeReader:
    def __init__(self, prmtop_file, scale_factor=18.2223):
        self.prmtop_file = prmtop_file
        self.scale_factor = scale_factor  # Коэффициент для конвертации зарядов
        self.lines = []
        self.charges = []
        
    def load(self):
        """Загрузить содержимое файла prmtop в память"""
        try:
            with open(self.prmtop_file, 'r') as f:
                self.lines = f.readlines()
        except FileNotFoundError:
            raise Exception(f"Файл {self.prmtop_file} не найден")
        return self
    
    def parse_charges(self):
        """Извлечь заряды из загруженных данных"""
        if not self.lines:
            raise Exception("Сначала выполните load() для загрузки данных")
            
        charge_section = False
        self.charges = []
        
        for line in self.lines:
            if line.startswith('%FLAG CHARGE'):
                charge_section = True
                continue
                
            if charge_section:
                if line.startswith('%FORMAT'):
                    # Парсим формат данных (например: 5E16.8)
                    format_spec = line.strip().split('(')[1].split(')')[0]
                    continue
                    
                if line.startswith('%FLAG'):
                    break  # Конец секции с зарядами
                    
                # Разбиваем строку на элементы по 16 символов
                for i in range(0, len(line), 16):
                    chunk = line[i:i+16].strip()
                    if chunk:
                        try:
                            charge = float(chunk) / self.scale_factor
                            self.charges.append(charge)
                        except ValueError:
                            continue
        return self
    
    def get_charges(self):
        """Вернуть список атомных зарядов"""
        if not self.charges:
            raise Exception("Сначала выполните parse_charges()")
        return self.charges
    
    def print_charges(self, limit=10):
        """Напечатать первые N зарядов (для проверки)"""
        print(f"Первые {limit} зарядов из {len(self.charges)}:")
        for i, charge in enumerate(self.charges[:limit]):
            print(f"Атом {i+1}: {charge:.4f}")
