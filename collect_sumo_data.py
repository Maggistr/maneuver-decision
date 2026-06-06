"""
=======================================================================
  collect_sumo_data.py — Сбор данных из SUMO (стратифицированная выборка)
=======================================================================

Собирает РАВНОЕ количество трёх типов ситуаций:
  - опасная   (gap < 18 м):  нужно перестраиваться
  - нормальная (18-48 м):    активное управление
  - хорошая   (gap > 48 м):  обычно держать полосу

ДЕЙСТВИЯ — ОТНОСИТЕЛЬНЫЕ манёвры:
  0 = держать полосу
  1 = повернуть ВЛЕВО  (lane_idx + 1 в нотации SUMO)
  2 = повернуть ВПРАВО (lane_idx - 1 в нотации SUMO)

ПРИЗНАКИ (нормализованные):
  speed_ego   — скорость ego
  lane_pos    — позиция полосы 0=правая..1=левая
  gap_ahead   — дистанция в текущей полосе
  speed_ahead — скорость машины впереди
  gap_left    — дистанция слева (1.0 = полосы нет, граница)
  gap_right   — дистанция справа (1.0 = полосы нет, граница)

Запуск:
    python collect_sumo_data.py                   # 6000 строк (по 2000 каждого)
    python collect_sumo_data.py --samples 9000    # по 3000 каждого типа
    python collect_sumo_data.py --samples 15000 --output big_dataset.csv
=======================================================================
"""

import os, sys, csv, time, random, platform, subprocess as _sp

# ─────────────────────────────────────────────
#  ПОИСК SUMO
# ─────────────────────────────────────────────
SUMO_HOME   = os.environ.get("SUMO_HOME", "")
_IS_WINDOWS = platform.system() == "Windows"

_SEARCH_PATHS = (
    [r"C:\Program Files (x86)\Eclipse\Sumo",
     r"C:\Program Files\Eclipse\Sumo",
     r"D:\Programs\Eclipse\Sumo",
     r"C:\Sumo"] if _IS_WINDOWS else
    ["/usr/local/opt/sumo/share/sumo",
     "/opt/homebrew/opt/sumo/share/sumo",
     "/usr/local/share/sumo"] if platform.system() == "Darwin" else
    ["/usr/share/sumo", "/usr/local/share/sumo", "/opt/sumo"]
)

if not SUMO_HOME:
    for p in _SEARCH_PATHS:
        if os.path.isdir(p):
            SUMO_HOME = p
            break

if SUMO_HOME:
    tp = os.path.join(SUMO_HOME, "tools")
    if tp not in sys.path:
        sys.path.append(tp)

try:
    import traci
    print("[OK] traci импортирован")
except ImportError:
    print("[ОШИБКА] traci не найден. Установи: pip install traci")
    sys.exit(1)

if not SUMO_HOME:
    for bn in (["sumo.exe"] if _IS_WINDOWS else ["sumo"]):
        r = _sp.run(["where" if _IS_WINDOWS else "which", bn],
                    capture_output=True, text=True)
        if r.returncode == 0:
            SUMO_HOME = os.path.dirname(os.path.dirname(
                r.stdout.strip().splitlines()[0]))
            break

if not SUMO_HOME:
    print("[ОШИБКА] SUMO не найден. Задай SUMO_HOME вручную.")
    sys.exit(1)

# ─────────────────────────────────────────────
#  КОНСТАНТЫ
# ─────────────────────────────────────────────
EGO_ID       = "ego"
EDGE_ID      = "A0A1"
NUM_LANES    = 3
MAX_SPEED    = 33.33
SENSOR_RANGE = 120.0
STEP_LENGTH  = 0.1

COLLECT_STEPS = 6000
OUTPUT_CSV    = "maneuver_dataset_sumo.csv"

# Новые признаки: относительные (ahead/left/right), не абсолютные полосы
HEADER = ["speed_ego", "lane_pos", "gap_ahead", "speed_ahead",
          "gap_left", "gap_right", "action"]

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
CFG_PATH    = os.path.join(SCRIPT_DIR, "highway.sumocfg")
_bin        = "sumo.exe" if _IS_WINDOWS else "sumo"
SUMO_BINARY  = r"/usr/share/sumo/bin/sumo"
if not os.path.isfile(SUMO_BINARY):
    r = _sp.run(["where" if _IS_WINDOWS else "which", _bin],
                capture_output=True, text=True)
    if r.returncode == 0:
        SUMO_BINARY = r.stdout.strip().splitlines()[0]


# ─────────────────────────────────────────────
#  IF-ELSE КОНТРОЛЛЕР (7 правил, реальные метры)
# ─────────────────────────────────────────────
def heuristic_raw(speed_ego, lane_ego, gaps, speeds):
    """
    7 правил принятия решений.
    Работает с реальными дистанциями в метрах.

    Аргументы:
        speed_ego  — скорость ego (м/с)
        lane_ego   — текущая полоса ego (0=правая, 2=левая в SUMO)
        gaps[]     — дистанции до ближайшей машины в каждой полосе (м)
        speeds[]   — скорости машин впереди в каждой полосе (м/с)

    Возвращает:
        0 = держать полосу
        1 = повернуть ВЛЕВО  (lane_ego + 1)
        2 = повернуть ВПРАВО (lane_ego - 1)
    """
    gap_ahead = gaps[lane_ego]
    spd_ahead = speeds[lane_ego]

    # Определяем доступность соседних полос
    can_left  = (lane_ego < NUM_LANES - 1)   # есть левая полоса
    can_right = (lane_ego > 0)               # есть правая полоса
    is_rightmost = not can_right              # мы в крайней правой

    gap_left  = gaps[lane_ego + 1] if can_left  else SENSOR_RANGE  # 120 = нет полосы
    gap_right = gaps[lane_ego - 1] if can_right else SENSOR_RANGE
    spd_left  = speeds[lane_ego + 1] if can_left  else 0.0
    # (spd_right не используется в правилах, но можно добавить)

    # ── Правило 1: Аварийный выезд влево ──────────────────────────
    # Впереди критически опасно (<15 м) И слева заметно свободнее
    if gap_ahead < 15.0 and can_left and gap_left > gap_ahead + 10.0:
        return 1  # ВЛЕВО

    # ── Правило 2: Аварийный выезд вправо ─────────────────────────
    # Впереди критически опасно И слева нет места, но справа есть
    if gap_ahead < 15.0 and can_right and gap_right > gap_ahead + 10.0:
        return 2  # ВПРАВО

    # ── Правило 3: Крайняя правая — только влево ──────────────────
    # В крайней правой полосе некуда поворачивать вправо.
    # Если впереди мало места — единственный вариант: влево.
    if is_rightmost and gap_ahead < 22.0 and can_left and gap_left > 18.0:
        return 1  # ВЛЕВО

    # ── Правило 4: Держись правее (правило ПДД) ───────────────────
    # Если не в крайней правой И справа значительно свободнее →
    # вернуться вправо (экономия левых полос для обгона)
    if not is_rightmost and can_right:
        if gap_right > gap_ahead + 24.0 and gap_right > 36.0:
            return 2  # ВПРАВО

    # ── Правило 5: Оптимизация — слева заметно свободнее ─────────
    # Слева есть полоса И там свободнее на 30+ м И суммарно > 36 м
    if can_left and gap_left > gap_ahead + 30.0 and gap_left > 36.0:
        return 1  # ВЛЕВО

    # ── Правило 6: Обгон медленной машины ─────────────────────────
    # Впереди медленный транспорт И слева есть место для обгона
    if (gap_ahead < 36.0 and spd_ahead < speed_ego - 3.0
            and can_left and gap_left > 27.0):
        return 1  # ВЛЕВО

    # ── Правило 7: Держать полосу (по умолчанию) ──────────────────
    return 0


# ─────────────────────────────────────────────
#  КЛАССИФИКАЦИЯ ТЕКУЩЕЙ СИТУАЦИИ
# ─────────────────────────────────────────────
def classify_situation(ego_lane, gaps):
    cur_gap = gaps[ego_lane]
    if cur_gap < 18.0:
        return "dangerous"
    elif cur_gap < 48.0:
        return "normal"
    else:
        return "safe"


# ─────────────────────────────────────────────
#  СЕНСОРЫ
# ─────────────────────────────────────────────
def get_state():
    """
    Считывает состояние из SUMO и возвращает два представления:
      - нормализованный вектор признаков (для нейросети)
      - сырые значения (для if-else контроллера)
    """
    if EGO_ID not in traci.vehicle.getIDList():
        return None, None

    ego_speed = traci.vehicle.getSpeed(EGO_ID)
    ego_lane  = traci.vehicle.getLaneIndex(EGO_ID)
    ego_pos   = traci.vehicle.getLanePosition(EGO_ID)
    ego_edge  = traci.vehicle.getRoadID(EGO_ID)

    gaps   = [SENSOR_RANGE] * NUM_LANES
    speeds = [ego_speed]    * NUM_LANES

    for vid in traci.vehicle.getIDList():
        if vid == EGO_ID:
            continue
        try:
            edge     = traci.vehicle.getRoadID(vid)
            lane_idx = traci.vehicle.getLaneIndex(vid)
        except Exception:
            continue
        if edge != ego_edge or lane_idx >= NUM_LANES:
            continue
        v_pos   = traci.vehicle.getLanePosition(vid)
        v_speed = traci.vehicle.getSpeed(vid)
        dist    = v_pos - ego_pos
        if 0 < dist < SENSOR_RANGE and dist < gaps[lane_idx]:
            gaps[lane_idx]   = dist
            speeds[lane_idx] = v_speed

    # ── Относительные признаки (нормализованные) ──────────────────
    gap_ahead = gaps[ego_lane]
    spd_ahead = speeds[ego_lane]

    # Левая полоса: если ego в крайней левой — полосы нет → 1.0
    gap_left = (gaps[ego_lane + 1] / SENSOR_RANGE
                if ego_lane < NUM_LANES - 1 else 1.0)

    # Правая полоса: если ego в крайней правой — полосы нет → 1.0
    gap_right = (gaps[ego_lane - 1] / SENSOR_RANGE
                 if ego_lane > 0 else 1.0)

    state_norm = [
        min(ego_speed / MAX_SPEED,    1.0),   # speed_ego
        ego_lane / (NUM_LANES - 1),            # lane_pos (0=правая, 1=левая)
        min(gap_ahead / SENSOR_RANGE, 1.0),   # gap_ahead
        min(spd_ahead / MAX_SPEED,    1.0),   # speed_ahead
        gap_left,                              # gap_left  (1.0 = граница)
        gap_right,                             # gap_right (1.0 = граница)
    ]
    return state_norm, (ego_speed, ego_lane, gaps, speeds)


# ─────────────────────────────────────────────
#  ВЫПОЛНИТЬ МАНЁВР (ОТНОСИТЕЛЬНОЕ ДЕЙСТВИЕ)
# ─────────────────────────────────────────────
def execute_action(action, ego_lane):
    """
    Выполняет ОТНОСИТЕЛЬНЫЙ манёвр:
      0 = держать полосу
      1 = повернуть ВЛЕВО  (ego_lane + 1)
      2 = повернуть ВПРАВО (ego_lane - 1)

    Проверяет границы полос перед выполнением.
    """
    if EGO_ID not in traci.vehicle.getIDList():
        return

    if action == 0:
        # Держать полосу: отключаем автоматическую смену полос
        traci.vehicle.setLaneChangeMode(EGO_ID, 0)

    elif action == 1:
        # Повернуть ВЛЕВО (в SUMO: lane_idx увеличивается к центру дороги)
        target = ego_lane + 1
        if target < NUM_LANES:   # проверка: не выехать за левую границу
            traci.vehicle.changeLane(EGO_ID, target, duration=3.0)

    elif action == 2:
        # Повернуть ВПРАВО (в SUMO: lane_idx уменьшается к обочине)
        target = ego_lane - 1
        if target >= 0:          # проверка: не выехать за правую границу
            traci.vehicle.changeLane(EGO_ID, target, duration=3.0)


# ─────────────────────────────────────────────
#  СОЗДАТЬ ПРЕПЯТСТВИЕ
# ─────────────────────────────────────────────
_obs_counter = 0


def create_obstacle(ego_lane, ego_pos, close=False, dist=None):
    global _obs_counter
    _obs_counter += 1
    try:
        if dist is not None:
            actual_dist = dist
            speed = random.uniform(8.0, 18.0)
        elif close:
            actual_dist = random.uniform(6, 12)
            speed = 0.0
        else:
            actual_dist = random.uniform(20, 40)
            speed = random.uniform(8.0, 15.0)

        depart_pos = min(ego_pos + actual_dist, 490)
        traci.vehicle.add(
            f"obs_{_obs_counter}", "r0",
            typeID="traffic_type",
            departLane=str(ego_lane),
            departSpeed=str(round(speed, 1)),
            departPos=str(round(depart_pos, 1)),
        )
    except Exception:
        pass


def force_dangerous(ego_lane, ego_pos, ego_speed):
    try:
        traci.vehicle.setSpeed(EGO_ID, 5.0)
        traci.vehicle.setLaneChangeMode(EGO_ID, 0)
    except Exception:
        pass

    target_pos = min(ego_pos + random.uniform(7, 13), 490)
    moved = False
    for vid in traci.vehicle.getIDList():
        if vid == EGO_ID or vid.startswith("ego"):
            continue
        try:
            traci.vehicle.moveTo(vid, f"{EDGE_ID}_{ego_lane}", target_pos)
            traci.vehicle.setSpeed(vid, 0.0)
            moved = True
            break
        except Exception:
            continue

    if not moved:
        create_obstacle(ego_lane, ego_pos, close=True)


def force_normal(ego_lane, ego_pos):
    create_obstacle(ego_lane, ego_pos, dist=random.uniform(18, 48))


# ─────────────────────────────────────────────
#  ГЛАВНЫЙ ЦИКЛ
# ─────────────────────────────────────────────
def collect_data():
    global EDGE_ID

    per_class = COLLECT_STEPS // 3
    target    = {"dangerous": per_class, "normal": per_class, "safe": per_class}
    collected = {"dangerous": 0,         "normal": 0,         "safe": 0}
    action_cnt = [0, 0, 0]

    print(f"\n{'='*60}")
    print(f"  Сбор данных из SUMO — стратифицированная выборка")
    print(f"{'='*60}")
    print(f"  Цель: по {per_class} строк каждого типа = {COLLECT_STEPS} итого")
    print(f"  Файл: {OUTPUT_CSV}\n")
    print(f"  Действия (относительные):")
    print(f"    0 = держать полосу")
    print(f"    1 = повернуть ВЛЕВО  (lane_idx + 1)")
    print(f"    2 = повернуть ВПРАВО (lane_idx - 1)")
    print(f"\n  Признаки (нормализованные):")
    print(f"    speed_ego, lane_pos, gap_ahead, speed_ahead, gap_left, gap_right")
    print(f"    (gap=1.0 означает 'полосы нет' — граница дороги)\n")

    if not os.path.isfile(CFG_PATH):
        print(f"[INFO] {CFG_PATH} не найден — создаю автоматически...")
        try:
            with open(CFG_PATH, "w", encoding="utf-8") as _cf:
                _cf.write("""<configuration>
    <input>
        <net-file value="highway.net.xml"/>
        <route-files value="highway.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="99999"/>
        <step-length value="0.1"/>
    </time>
    <processing>
        <collision.action value="none"/>
        <lanechange.duration value="3"/>
    </processing>
    <report>
        <no-warnings value="true"/>
        <no-step-log value="true"/>
    </report>
</configuration>
""")
            print(f"[OK] {CFG_PATH} создан")
        except Exception as _e:
            print(f"[ОШИБКА] Не могу создать {CFG_PATH}: {_e}")
            sys.exit(1)
    if not os.path.isfile(SUMO_BINARY):
        print(f"[ОШИБКА] sumo не найден: {SUMO_BINARY}")
        sys.exit(1)

    import re as _re
    net_file = os.path.join(SCRIPT_DIR, "highway.net.xml")
    if os.path.isfile(net_file):
        with open(net_file, encoding="utf-8") as _f:
            _c = _f.read()
        _all  = _re.findall(r'<edge id="([^"]+)"', _c)
        _int  = _re.findall(r'<edge id="([^"]+)"[^>]*function="internal"', _c)
        _real = [e for e in _all if e not in _int and not e.startswith("-")]
        if _real:
            EDGE_ID = _real[0]

    sumo_cmd = [
        SUMO_BINARY, "-c", CFG_PATH,
        "--step-length", str(STEP_LENGTH),
        "--collision.action", "none",
        "--no-step-log", "--no-warnings",
        "--random",
    ]

    traci.start(sumo_cmd)
    print("[OK] SUMO запущен\n")

    step        = 0
    ego_missing = 0
    t_start     = time.time()
    last_obs    = 0

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)

        while sum(collected.values()) < COLLECT_STEPS:
            traci.simulationStep()
            step += 1

            if EGO_ID not in traci.vehicle.getIDList():
                ego_missing += 1
                if ego_missing == 5:
                    try:
                        traci.vehicle.add(
                            EGO_ID, "r0",
                            typeID="ego_type",
                            departLane=str(random.randint(0, NUM_LANES - 1)),
                            departSpeed=str(round(random.uniform(18.0, 30.0), 1)),
                        )
                    except Exception:
                        pass
                if ego_missing > 200:
                    traci.close()
                    traci.start(sumo_cmd)
                    step = ego_missing = 0
                continue

            ego_missing = 0

            if step % 150 == 0:
                traci.vehicle.setSpeed(EGO_ID, random.uniform(12.0, 33.33))

            state_norm, state_raw = get_state()
            if state_norm is None:
                continue

            ego_speed, ego_lane, gaps, speeds = state_raw
            ego_pos = traci.vehicle.getLanePosition(EGO_ID)

            situation = classify_situation(ego_lane, gaps)

            if collected[situation] >= target[situation]:
                need = [k for k, v in collected.items() if v < target[k]]
                if not need:
                    break
                if step - last_obs > 5:
                    last_obs = step
                    if "dangerous" in need:
                        force_dangerous(ego_lane, ego_pos, ego_speed)
                    elif "normal" in need:
                        force_normal(ego_lane, ego_pos)
                continue

            # ── Записываем строку ──────────────────────────────────
            action = heuristic_raw(ego_speed, ego_lane, gaps, speeds)

            row = [round(v, 6) for v in state_norm] + [action]
            writer.writerow(row)
            collected[situation] += 1
            action_cnt[action]   += 1

            execute_action(action, ego_lane)

            if situation == "dangerous":
                try:
                    traci.vehicle.setSpeed(EGO_ID, -1)  # вернуть управление SUMO
                except Exception:
                    pass

            total_now = sum(collected.values())
            if total_now % 500 == 0 and total_now > 0:
                elapsed = time.time() - t_start
                print(f"  {total_now:>5}/{COLLECT_STEPS}"
                      f"  | опасная:{collected['dangerous']:>4}"
                      f"  нормал:{collected['normal']:>4}"
                      f"  безоп:{collected['safe']:>4}"
                      f"  | {elapsed:.0f}с")

            danger_deficit = target["dangerous"] - collected["dangerous"]
            normal_deficit = target["normal"]    - collected["normal"]
            interval = max(5, 40 - danger_deficit // 10)
            if step - last_obs > interval:
                last_obs = step
                if danger_deficit > 0:
                    force_dangerous(ego_lane, ego_pos, ego_speed)
                elif normal_deficit > 0:
                    force_normal(ego_lane, ego_pos)

    traci.close()

    total   = sum(collected.values())
    elapsed = time.time() - t_start

    print(f"\n{'='*60}")
    print(f"  ГОТОВО! {total} строк за {elapsed:.1f} сек")
    print(f"  Файл: {OUTPUT_CSV}")
    print(f"\n  Собрано по типам ситуаций:")
    labels = {"dangerous": "опасная   ", "normal": "нормальная", "safe": "безопасная"}
    for k, label in labels.items():
        cnt = collected[k]
        bar = "█" * int(cnt * 20 / max(per_class, 1))
        pct = 100 * cnt / max(total, 1)
        print(f"    {label}: {cnt:>5} ({pct:.1f}%)  {bar}")
    print(f"\n  Распределение действий:")
    names = ["держать полосу ", "повернуть влево", "повернуть вправо"]
    for name, cnt in zip(names, action_cnt):
        bar = "█" * int(cnt * 20 / max(total, 1))
        print(f"    {name}: {cnt:>5} ({100*cnt/max(total,1):.1f}%)  {bar}")
    print(f"\n  Следующий шаг:")
    print(f"    python train_and_compare.py --dataset {OUTPUT_CSV}")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────
#  ЗАПУСК
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Сбор данных из SUMO (стратифицированная выборка)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Примеры:\n"
            "  python collect_sumo_data.py\n"
            "  python collect_sumo_data.py --samples 9000\n"
            "  python collect_sumo_data.py --samples 30000 --output big_dataset.csv\n"
            "\n"
            "Количество строк делится поровну на 3 типа ситуаций.\n"
            "Рекомендуется кратное 3: 6000, 9000, 12000, 30000"
        )
    )
    parser.add_argument("--samples", type=int, default=6000,
                        help="Сколько строк записать (кратно 3, по умолчанию 6000)")
    parser.add_argument("--output", type=str, default=OUTPUT_CSV,
                        help="Имя выходного файла")
    args = parser.parse_args()

    COLLECT_STEPS = (args.samples // 3) * 3
    OUTPUT_CSV    = args.output

    if COLLECT_STEPS != args.samples:
        print(f"  [INFO] {args.samples} округлено до {COLLECT_STEPS} (кратно 3)")

    print(f"  Цель: {COLLECT_STEPS} строк (по {COLLECT_STEPS//3} каждого типа) → {OUTPUT_CSV}")

    try:
        collect_data()
    except traci.exceptions.TraCIException as e:
        print(f"\n[ОШИБКА traci] {e}")
        print("  Убедись что .sumocfg, .net.xml и .rou.xml лежат рядом со скриптом.")
    except KeyboardInterrupt:
        print("\n[ПРЕРВАНО]")
        try:
            traci.close()
        except Exception:
            pass
