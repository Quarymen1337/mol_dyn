import numpy as np

def calculate_all_angle_forces(positions, angle_terms):
    """
    Вычисляет силы и энергию для всех угловых взаимодействий (i-j-k) в системе.

    Параметры:
    ----------
    positions : np.ndarray, shape=(N, 3)
        Координаты атомов в ангстремах [x, y, z].
    angle_terms : list[dict]
        Список угловых терминов, где каждый термин — словарь с ключами:
        - 'atoms': tuple[int, int, int] (индексы атомов i, j, k **в 1-based**),
        - 'k': float (жесткость в kcal/(mol·rad²)),
        - 'theta0_deg': float (равновесный угол в градусах).

    Возвращает:
    -----------
    tuple (forces, energy)
        forces : np.ndarray, shape=(N, 3)
            Массив сил [Fx, Fy, Fz] для каждого атома (в kcal/(mol·Å)).
        energy : float
            Суммарная энергия угловых взаимодействий (в kcal/mol).
    """
    num_atoms = len(positions)
    forces = np.zeros((num_atoms, 3))
    energy = 0.0

    for term in angle_terms:
        i, j, k = [idx - 1 for idx in term['atoms']]  # Переводим в 0-based индексы
        k_angle = term['k']
        theta0_deg = term['theta0_deg']

        # Рассчитываем силы и энергию для текущего угла
        force_i, force_j, force_k, angle_energy = calculate_angle_force(
            positions[i],
            positions[j],
            positions[k],
            k_angle,
            theta0_deg
        )

        # Добавляем в общий массив
        forces[i] += force_i
        forces[j] += force_j
        forces[k] += force_k
        energy += angle_energy

    return forces, energy


def calculate_angle_force(ri, rj, rk, k_angle, theta0_deg):
    """
    Вычисляет силы и энергию для угла i-j-k.

    Параметры:
    ----------
    ri, rj, rk : np.ndarray, shape=(3,)
        Координаты атомов i, j, k (в ангстремах).
    k_angle : float
        Жесткость угла в kcal/(mol·rad²).
    theta0_deg : float
        Равновесный угол в градусах.

    Возвращает:
    -----------
    tuple (Fi, Fj, Fk, energy)
        Fi, Fj, Fk : силы для атомов i, j, k (в kcal/(mol·Å)).
        energy : энергия углового взаимодействия (в kcal/mol).
    """
    # Конвертируем theta0 в радианы
    theta0_rad = np.radians(theta0_deg)

    # Вектора связей
    r_ji = ri - rj  # Вектор от j к i
    r_jk = rk - rj  # Вектор от j к k

    # Длины векторов
    len_ji = np.linalg.norm(r_ji)
    len_jk = np.linalg.norm(r_jk)

    # Косинус угла через скалярное произведение
    cos_theta = np.dot(r_ji, r_jk) / (len_ji * len_jk)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # Избегаем численных ошибок

    # Текущий угол (в радианах)
    theta = np.arccos(cos_theta)

    # Энергия углового взаимодействия: U = k_angle * (θ - θ0)^2
    energy = k_angle * (theta - theta0_rad)**2

    # Производная энергии по углу: dU/dθ = 2 * k_angle * (θ - θ0)
    dU_dtheta = 2 * k_angle * (theta - theta0_rad)

    # Вычисляем градиент cos(θ) по координатам
    ## Для атома i
    grad_cos_ri = (r_jk / (len_ji * len_jk)) - (cos_theta * r_ji / (len_ji ** 2))
    ## Для атома k
    grad_cos_rk = (r_ji / (len_ji * len_jk)) - (cos_theta * r_jk / (len_jk ** 2))
    ## Для атома j (по закону сохранения)
    grad_cos_rj = -(grad_cos_ri + grad_cos_rk)

    # Производная θ по cos(θ): dθ/dcosθ = -1 / sqrt(1 - cos²θ)
    sin_theta = np.sqrt(max(1e-10, 1.0 - cos_theta**2))  # Избегаем деления на 0
    dtheta_dcos = -1.0 / sin_theta

    # Силы = -dU/dθ * dθ/dcosθ * ∇cosθ
    force_i = -dU_dtheta * dtheta_dcos * grad_cos_ri
    force_k = -dU_dtheta * dtheta_dcos * grad_cos_rk
    force_j = -dU_dtheta * dtheta_dcos * grad_cos_rj

    return force_i, force_j, force_k, energy