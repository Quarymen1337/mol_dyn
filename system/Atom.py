import numpy as np
from typing import Tuple


class Atom:
    def __init__(self, name: str, element: str, mass: float, charge: float, position: Tuple[float, float, float]):
        """
        Класс атома

        Параметры:
        - name: имя атома (например, "H1")
        - element: химический элемент (например, "H")
        - mass: масса атома (в а.е.м.)
        - charge: заряд атома (в элементарных зарядах)
        - position: начальные координаты (x, y, z) в Å
        """
        self.name = name
        self.element = element
        self.mass = mass
        self.charge = charge
        self.position = np.array(position, dtype=float)
        self.velocity = np.zeros(3)
        self.force = np.zeros(3)

    def __repr__(self):
        return f"Atom({self.element}{self.name}, pos={self.position}, v={self.velocity}, force={self.force}, charge={self.charge})"
