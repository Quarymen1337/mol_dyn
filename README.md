# Mol Dynamics

Пакет для симуляции молекулярной динамики биомолекулярных систем.

## Содержание

- [Установка](#установка)
- [Быстрый старт](#быстрый-старт)
- [Структура проекта](#структура-проекта)
- [Компоненты](#компоненты)
  - [Калькуляторы потенциалов](#калькуляторы-потенциалов)
  - [Термостаты](#термостаты)
  - [Баростаты](#баростаты)
- [Пример использования](#пример-использования)
- [Разработка](#разработка)

## Установка

### Через pip

```bash
pip install -e .
```

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Для разработки

```bash
pip install -r requirements-dev.txt
```

## Быстрый старт

```python
from mol_dynamics import Integrator

# Инициализация интегратора
integrator = Integrator(
    PRMTOP="system.prmtop",
    PDB="system.pdb",
    box_size=[50.0, 50.0, 50.0],
    lj_cutoff=10.0,
    temperature=300.0,
    pressure=1.0,
    thermostat_type='langevin',
    barostat_type='berendsen'
)

# Минимизация структуры
integrator.minimize(max_steps=1000)

# Запуск симуляции
coordinates = integrator.run(N_STEP=10000, dt=0.001)

# Визуализация результатов
integrator.plot_energies()
integrator.plot_temperature()
integrator.plot_pressure()
```

## Структура проекта

```
mol_dynamics/
├── calculators/          # Калькуляторы потенциалов
│   ├── harmonic_potential.py      # Гармонические связи
│   ├── angle_potential.py         # Угловые взаимодействия
│   ├── dihedrals_potential.py     # Торсионные углы
│   ├── coulomb_potential.py       # Электростатика
│   └── lennard_jones_potential.py # Ван-дер-Ваальс
├── preprocessing/        # Препроцессинг файлов
│   ├── parsing_pdb.py             # Парсинг PDB
│   ├── parsing_charges.py         # Заряды из PRMTOP
│   ├── harmonic_potential.py      # Параметры связей
│   ├── angle_parameters.py        # Параметры углов
│   └── lennard_jones_potential.py # Параметры LJ
├── system/             # Система моделирования
│   ├── Atom.py                  # Класс атома
│   └── Molecule_system.py       # Класс системы
├── systemControl/      # Контроль условий
│   ├── thermostats.py           # Термостаты
│   └── barostats.py             # Баростаты
├── integrator.py         # Интегратор (Velocity Verlet)
├── pyproject.toml        # Конфигурация пакета
└── requirements.txt      # Зависимости
```

## Компоненты

### Калькуляторы потенциалов

| Потенциал | Описание | Единицы |
|-----------|----------|---------|
| HarmonicBond | Гармонические связи | kJ/(mol·Å²) |
| Angle | Угловые взаимодействия | kcal/(mol·rad²) |
| Dihedral | Торсионные углы | kcal/mol |
| Coulomb | Электростатика | kcal/mol |
| Lennard-Jones | Ван-дер-Ваальс | kcal/mol |

### Термостаты

1. **Берендсена** — масштабирует скорости для приближения к целевой температуре.
   - Быстрая сходимость
   - Подходит для начального разогрева

2. **Ланжевена** — моделирует взаимодействие с окружающей средой.
   - Физически обоснован
   - Рекомендуется для продуктивных симуляций

### Баростаты

1. **Берендсена** — изотропное масштабирование ячейки.
   - Поддерживает постоянное давление
   - Работает в сочетании с термостатами

## Периодические граничные условия

Используется метод минимального изображения (Minimum Image Convention) для учёта
наименьшего расстояния между частицами и их образами в периодической ячейке.

## Минимизация

Реализована минимизация энергии с адаптивным шагом:
- Автоматическая корректировка шага при росте энергии
- Критерии сходимости по силе и энергии

## Пример использования

### Полная симуляция

```python
from mol_dynamics import Integrator

# Создание интегратора
sim = Integrator(
    PRMTOP="protein.prmtop",
    PDB="protein.pdb",
    box_size=[60.0, 60.0, 60.0],
    temperature=300.0,
    pressure=1.0,
    thermostat_type='langevin',
    gamma=1.0
)

# Этап 1: Минимизация
sim.minimize(max_steps=5000, force_tol=1.0)

# Этап 2: Нагрев
coords = sim.run(N_STEP=50000, dt=0.001)

# Этап 3: Продуктивный запуск
coords = sim.run(N_STEP=500000, dt=0.002)

# Анализ результатов
sim.plot_energies()
sim.plot_temperature()
```

### Сохранение траектории

```python
import numpy as np

coordinates = sim.run(N_STEP=10000, dt=0.001)
np.save("trajectory.npy", coordinates)
```

## Разработка

### Запуск тестов

```bash
pytest tests/ -v
```

### Линтинг

```bash
ruff check .
black .
```

### Типизация

```bash
mypy mol_dynamics/
```

## Лицензия

MIT
