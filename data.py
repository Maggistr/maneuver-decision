"""
=======================================================================
  data.py — Данные: if-else контроллер, загрузка и генерация датасета
=======================================================================
  Содержит:
    - heuristic()       — if-else контроллер (нормализованные входы)
    - random_state()    — генератор случайных состояний (синтетика)
    - generate_dataset()— создаёт синтетический CSV через if-else
    - load_dataset()    — загружает CSV в numpy массивы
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
HEADER       = ["speed_fast", "lane_fast", "gap_lane0", "speed_lane0",
                "gap_lane1", "speed_lane1", "action"]


# ─────────────────────────────────────────────
#  IF-ELSE КОНТРОЛЛЕР
# ─────────────────────────────────────────────
def heuristic(state: np.ndarray) -> int:
    """
    Детерминированный if-else контроллер.

    Входной вектор (нормализованный 0..1):
        [speed_fast, lane_fast, gap_lane0, speed_lane0, gap_lane1, speed_lane1]

    Три правила:
        1. Впереди опасно (gap < 16%) И соседняя свободнее на 10%+ → перестройся
        2. Соседняя полоса заметно лучше (на 18%+ свободнее И > 22%) → перестройся
        3. Впереди медленная машина (gap < 22%) И сосед едет быстрее → перестройся

    Возвращает:
        0 = держать полосу
        1 = перестроиться в полосу 0
        2 = перестроиться в полосу 1
    """
    speed_f, lane_f, gap0, sp0, gap1, sp1 = state
    lane_f = int(round(lane_f))

    cur_gap   = gap0 if lane_f == 0 else gap1
    other_gap = gap1 if lane_f == 0 else gap0
    other_spd = sp1  if lane_f == 0 else sp0
    other_idx = 1    if lane_f == 0 else 0

    def go_other():
        return 2 if other_idx == 1 else 1

    # Правило 1: впереди опасно + соседняя свободнее
    if cur_gap < 0.16 and other_gap > cur_gap + 0.10:
        return go_other()

    # Правило 2: соседняя полоса заметно лучше
    if other_gap > cur_gap + 0.18 and other_gap > 0.22:
        return go_other()

    # Правило 3: впереди медленная машина, сосед едет быстрее
    if cur_gap < 0.22 and other_spd > speed_f + 0.06:
        return go_other()

    return 0  # держать полосу


# ─────────────────────────────────────────────
#  ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО ДАТАСЕТА
# ─────────────────────────────────────────────
def random_state(rng: np.random.Generator) -> np.ndarray:
    """Генерирует случайное нормализованное состояние дороги."""
    return np.array([
        rng.uniform(0.1, 1.0),          # speed_fast
        float(rng.integers(0, 2)),       # lane_fast (0 или 1)
        rng.uniform(0.02, 1.0),          # gap_lane0
        rng.uniform(0.0,  0.8),          # speed_lane0
        rng.uniform(0.02, 1.0),          # gap_lane1
        rng.uniform(0.0,  0.8),          # speed_lane1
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
    names   = {0: "держать полосу", 1: "полоса 0", 2: "полоса 1"}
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
