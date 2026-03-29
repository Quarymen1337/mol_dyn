from mendeleev import element

class AtomicMassCalculator:
    def __init__(self):
        self.elements = {}
        for i in range(1, 119):  # Загружаем все элементы от 1 до 118
            el = element(i)
            # Сохраняем по названию, символу и номеру
            self.elements[el.name.lower()] = el.atomic_weight
            self.elements[el.symbol.lower()] = el.atomic_weight
            self.elements[str(i)] = el.atomic_weight
    
    def get_mass(self, identifier):
     
        try:
            key = str(identifier).lower()
            return self.elements.get(key)
        except:
            return None
    
    def get_mass_in_kg(self, identifier):
        amu_to_kg = 1.66053906660e-27
        atomic_mass = self.get_mass(identifier)
        return atomic_mass * amu_to_kg if atomic_mass else None
