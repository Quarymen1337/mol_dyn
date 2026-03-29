#!/usr/bin/env python3
"""
Основной скрипт для запуска молекулярной динамики.

Пример использования:
    python main.py --prmtop system.prmtop --pdb system.pdb --steps 10000
"""

import argparse
import numpy as np
from mol_dynamics import Integrator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Запуск молекулярной динамики"
    )
    parser.add_argument(
        "--prmtop", type=str, required=True,
        help="Путь к файлу топологии (.prmtop)"
    )
    parser.add_argument(
        "--pdb", type=str, required=True,
        help="Путь к файлу координат (.pdb)"
    )
    parser.add_argument(
        "--box-size", type=float, nargs=3, default=[50.0, 50.0, 50.0],
        help="Размеры расчетной ячейки (Å)"
    )
    parser.add_argument(
        "--temperature", type=float, default=300.0,
        help="Целевая температура (K)"
    )
    parser.add_argument(
        "--pressure", type=float, default=1.0,
        help="Целевое давление (atm)"
    )
    parser.add_argument(
        "--thermostat", type=str, default="langevin",
        choices=["none", "berendsen", "langevin"],
        help="Тип термостата"
    )
    parser.add_argument(
        "--barostat", type=str, default="berendsen",
        choices=["none", "berendsen"],
        help="Тип баростата"
    )
    parser.add_argument(
        "--steps", type=int, default=10000,
        help="Количество шагов симуляции"
    )
    parser.add_argument(
        "--dt", type=float, default=0.001,
        help="Шаг по времени (пс)"
    )
    parser.add_argument(
        "--minimize", action="store_true",
        help="Выполнить минимизацию перед симуляцией"
    )
    parser.add_argument(
        "--minimize-steps", type=int, default=1000,
        help="Максимальное количество шагов минимизации"
    )
    parser.add_argument(
        "--output", type=str, default="trajectory.npy",
        help="Путь к файлу для сохранения траектории"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("Молекулярная динамика")
    print("=" * 60)
    print(f"Топология: {args.prmtop}")
    print(f"Координаты: {args.pdb}")
    print(f"Размер ячейки: {args.box_size} Å")
    print(f"Температура: {args.temperature} K")
    print(f"Давление: {args.pressure} atm")
    print(f"Термостат: {args.thermostat}")
    print(f"Баростат: {args.barostat}")
    print(f"Шаг времени: {args.dt} пс")
    print(f"Количество шагов: {args.steps}")
    print("=" * 60)

    # Инициализация интегратора
    integrator = Integrator(
        PRMTOP=args.prmtop,
        PDB=args.pdb,
        box_size=args.box_size,
        temperature=args.temperature,
        pressure=args.pressure,
        thermostat_type=args.thermostat,
        barostat_type=args.barostat
    )

    # Минимизация
    if args.minimize:
        print("\n[Этап 1] Минимизация энергии...")
        integrator.minimize(max_steps=args.minimize_steps)

    # Запуск симуляции
    print(f"\n[Этап 2] Запуск симуляции на {args.steps} шагов...")
    coordinates = integrator.run(N_STEP=args.steps, dt=args.dt)

    # Сохранение траектории
    np.save(args.output, coordinates)
    print(f"\nТраектория сохранена в {args.output}")

    # Визуализация
    print("\n[Этап 3] Визуализация результатов...")
    try:
        integrator.plot_energies()
        integrator.plot_temperature()
        integrator.plot_pressure()
        print("Графики построены")
    except Exception as e:
        print(f"Не удалось построить графики: {e}")

    print("\n" + "=" * 60)
    print("Симуляция завершена успешно!")
    print("=" * 60)


if __name__ == "__main__":
    main()
