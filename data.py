"""
=======================================================================
  data.py — Данные: if-else контроллер, загрузка и генерация датасета
=======================================================================
  Содержит:
    - heuristic()       — if-else контроллер (нормализованные входы)
    - random_state()    — генератор случайных состояний (синтетика)
    - generate_dataset()— создаёт синтетический CSV через if-else
    - load_dataset()    — загружает CSV в numpy массивы

  Действия (ОТНОСИТЕЛЬНЫЕ манёвры):
    0 = держать полосу
    1 = повернуть ВЛЕВО  (lane_idx + 1)
    2 = повернуть ВПРАВО (lane_idx - 1)

  Признаки (нормализованные 0..1):
    speed_ego   — скорость ego / MAX_SPEED
    lane_pos    — позиция полосы: 0=крайняя правая, 1=крайняя левая
    gap_ahead   — дистанция впереди в текущей полосе
    speed_ahead — скорость машины впереди
    gap_left    — дистанция в левой полосе (1.0 если полосы нет = граница)
    gap_right   — дистанция в правой полосе (1.0 если полосы нет = граница)
=======================================================================
"""

import csv
import numpy as np
from model import ACTION_SIZE

# ─────────────────────────────────────────────
#  КОНСТАНТЫ
# ─────────────────────────────────────────────
SPEED_NORM   = 30.0
GAP_NORM     = 120.0
DATASET_PATH = "maneuver_dataset.csv"
HEADER       = ["speed_ego", "lane_pos", "gap_ahead", "speed_ahead",
                "gap_left", "gap_right", "action"]

NUM_LANES    = 3   # количество полос в симуляции


# ─────────────────────────────────────────────
#  IF-ELSE КОНТРОЛЛЕР  (7 правил, нормализованное пространство)
# ─────────────────────────────────────────────
def heuristic(state: np.ndarray) -> int:
    """
    Детерминированный if-else контроллер с ОТНОСИТЕЛЬНЫМИ действиями.

    Входной вектор (нормализованный 0..1):
        [speed_ego, lane_pos, gap_ahead, speed_ahead, gap_left, gap_right]

    Семь правил (выполняются по порядку, первое сработавшее — результат):

        Правило 1 — Аварийный выезд влево:
            Впереди критически мало места (<13%) И слева есть полоса
            И слева свободнее на 8%+ → ВЛЕВО

        Правило 2 — Аварийный выезд вправо:
            Впереди критически мало места (<13%) И справа есть полоса
            И справа свободнее на 8%+ → ВПРАВО

        Правило 3 — Крайняя правая, только влево:
            Крайняя правая полоса (lane_pos=0) И слева есть место (>15%)
            И впереди мало места (<18%) → ВЛЕВО

        Правило 4 — Держись правее (ПДД):
            Не крайняя правая И справа свободнее на 20%+ И >30% → ВПРАВО

        Правило 5 — Оптимизация влево:
            Слева есть полоса И слева свободнее на 20%+ И >25% → ВЛЕВО

        Правило 6 — Обгон медленной машины:
            Впереди <25% И машина впереди медленнее на 6%+
            И слева есть полоса И слева >22% → ВЛЕВО

        Правило 7 — Держать полосу (по умолчанию)

    Возвращает:
        0 = держать полосу
        1 = повернуть ВЛЕВО
        2 = повернуть ВПРАВО
    """
    speed_ego, lane_pos, gap_ahead, speed_ahead, gap_left, gap_right = state

    # Вычисляем, доступны ли соседние полосы
    # gap=1.0 означает «полосы нет» (граница дороги)
    can_left  = gap_left  < 1.0   # левая полоса существует
    can_right = gap_right < 1.0   # правая полоса существует

    is_rightmost = not can_right   # мы в крайней правой полосе

    # ── Правило 1: Аварийный выезд влево ──────────────────────────
    if gap_ahead < 0.13 and can_left and gap_left > gap_ahead + 0.08:
        return 1  # ВЛЕВО

    # ── Правило 2: Аварийный выезд вправо ─────────────────────────
    if gap_ahead < 0.13 and can_right and gap_right > gap_ahead + 0.08:
        return 2  # ВПРАВО

    # ── Правило 3: В крайней правой — только влево ────────────────
    if is_rightmost and gap_ahead < 0.18 and can_left and gap_left > 0.15:
        return 1  # ВЛЕВО (вправо некуда)

    # ── Правило 4: Держись правее (ПДД) ───────────────────────────
    if not is_rightmost and can_right:
        if gap_right > gap_ahead + 0.20 and gap_right > 0.30:
            return 2  # ВПРАВО

    # ── Правило 5: Оптимизация — слева свободнее ──────────────────
    if can_left and gap_left > gap_ahead + 0.20 and gap_left > 0.25:
        return 1  # ВЛЕВО

    # ── Правило 6: Обгон медленной машины ─────────────────────────
    if (gap_ahead < 0.25 and speed_ahead < speed_ego - 0.06
            and can_left and gap_left > 0.22):
        return 1  # ВЛЕВО

    # ── Правило 7: Держать полосу (по умолчанию) ──────────────────
    return 0


# ─────────────────────────────────────────────
#  ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО ДАТАСЕТА
# ─────────────────────────────────────────────
def random_state(rng: np.random.Generator) -> np.ndarray:
    """
    Генерирует случайное нормализованное состояние дороги.

    Логика граничных полос:
      - Если lane_pos = 0.0  (крайняя правая) → gap_right = 1.0 (нет правой полосы)
      - Если lane_pos = 1.0  (крайняя левая)  → gap_left  = 1.0 (нет левой полосы)
      - Средняя полоса → обе полосы существуют
    """
    lane_choice = rng.integers(0, NUM_LANES)          # 0, 1, 2
    lane_pos    = lane_choice / (NUM_LANES - 1)        # 0.0, 0.5, 1.0

    gap_left  = (rng.uniform(0.02, 0.98)
                 if lane_choice < NUM_LANES - 1        # есть левая полоса
                 else 1.0)                             # крайняя левая — полосы нет

    gap_right = (rng.uniform(0.02, 0.98)
                 if lane_choice > 0                    # есть правая полоса
                 else 1.0)                             # крайняя правая — полосы нет

    return np.array([
        rng.uniform(0.1, 1.0),    # speed_ego
        lane_pos,                  # lane_pos
        rng.uniform(0.02, 1.0),   # gap_ahead
        rng.uniform(0.0,  0.8),   # speed_ahead
        gap_left,                  # gap_left  (1.0 = граница)
        gap_right,                 # gap_right (1.0 = граница)
    ], dtype=np.float32)


def generate_dataset(n_samples: int, path: str) -> str:
    """
    Создаёт синтетический датасет:
    if-else размечает каждое случайное состояние.

    Используется как запасной вариант если нет данных из SUMO.
    """
    print(f"\n{'='*52}")
    print(f"  ШАГ 1: ГЕНЕРАЦИЯ ДАТАСЕТА  ({n_samples} примеров)")
    print(f"{'='*52}")

    rng  = np.random.default_rng(42)
    rows = []

    for _ in range(n_samples):
        s = random_state(rng)
        a = heuristic(s)
        rows.append([*s, a])

    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(HEADER)
        for r in rows:
            csv.writer(f).writerow([round(v, 6) for v in r])

    actions = [int(r[-1]) for r in rows]
    names   = {0: "держать полосу", 1: "повернуть влево", 2: "повернуть вправо"}
    print(f"  Датасет сохранён: {path}")
    for a in range(ACTION_SIZE):
        cnt = actions.count(a)
        print(f"    Класс {a} ({names[a]}): {cnt:>6} ({100*cnt/n_samples:.1f}%)")
    return path


# ─────────────────────────────────────────────
#  ЗАГРУЗКА ДАТАСЕТА
# ─────────────────────────────────────────────
def load_dataset(path: str):
    """
    Загружает CSV датасет в numpy массивы.
    Возвращает (X, y) где X — признаки, y — метки классов.
    """
    X, y = [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            X.append([float(row[k]) for k in HEADER[:-1]])
            y.append(int(row["action"]))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)
