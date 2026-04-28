"""
=======================================================================
  Сбор данных из SUMO — стратифицированная выборка
=======================================================================

Собирает РАВНОЕ количество трёх типов ситуаций:
  - опасная   (gap < 0.15): нужно перестраиваться
  - нормальная (0.15-0.40): можно держать или перестроиться
  - хорошая   (gap > 0.40): обычно держать полосу

Это гарантирует что нейросеть одинаково хорошо обучается всем ситуациям.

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
HEADER        = ["speed_fast", "lane_fast", "gap_lane0", "speed_lane0",
                 "gap_lane1", "speed_lane1", "action"]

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
#  IF-ELSE КОНТРОЛЛЕР
# ─────────────────────────────────────────────
def heuristic_raw(speed_ego, lane_ego, gaps, speeds):
    cur_gap   = gaps[lane_ego]
    cur_speed = speeds[lane_ego]

    if cur_gap < 20.0:
        best_lane, best_gap = lane_ego, cur_gap
        for l in range(NUM_LANES):
            if abs(l - lane_ego) == 1 and gaps[l] > best_gap + 15.0:
                best_lane, best_gap = l, gaps[l]
        if best_lane != lane_ego:
            return best_lane + 1

    for l in range(NUM_LANES):
        if abs(l - lane_ego) == 1:
            if gaps[l] > cur_gap + 25.0 and gaps[l] > 30.0:
                return l + 1

    if cur_gap < 30.0 and cur_speed < speed_ego - 3.0:
        for l in range(NUM_LANES):
            if abs(l - lane_ego) == 1 and speeds[l] > speed_ego - 1.0:
                return l + 1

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

    state_norm = (
        [min(ego_speed / MAX_SPEED, 1.0),
         ego_lane / (NUM_LANES - 1)] +
        [min(g / SENSOR_RANGE, 1.0) for g in gaps] +
        [min(s / MAX_SPEED, 1.0)    for s in speeds]
    )
    return state_norm, (ego_speed, ego_lane, gaps, speeds)

# ─────────────────────────────────────────────
#  ВЫПОЛНИТЬ МАНЁВР
# ─────────────────────────────────────────────
def execute_action(action, ego_lane):
    if EGO_ID not in traci.vehicle.getIDList():
        return
    if action == 0:
        traci.vehicle.setLaneChangeMode(EGO_ID, 0)
    else:
        target = action - 1
        if target != ego_lane:
            traci.vehicle.changeLane(EGO_ID, target, duration=3.0)

# ─────────────────────────────────────────────
#  СОЗДАТЬ ПРЕПЯТСТВИЕ
# ─────────────────────────────────────────────
_obs_counter = 0

def create_obstacle(ego_lane, ego_pos, close=False, dist=None):
    """Ставим медленную машину перед ego.

    dist  — явное расстояние в метрах (твоё улучшение!).
            Если задано — используется точное расстояние.
    close — True: 6-12 м (опасная), False: 20-40 м (нормальная).
            Используется только если dist не задан.
    """
    global _obs_counter
    _obs_counter += 1
    try:
        if dist is not None:
            # ── Активный сбор: явно задаём нужную дистанцию ──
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
    """Принудительно создаём опасную ситуацию через moveTo."""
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
    """Принудительно создаём нормальную ситуацию: 18-48 м."""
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

    print(f"\n{'='*58}")
    print(f"  Сбор данных из SUMO — стратифицированная выборка")
    print(f"{'='*58}")
    print(f"  Цель: по {per_class} строк каждого типа = {COLLECT_STEPS} итого")
    print(f"  Файл: {OUTPUT_CSV}\n")
    print(f"  Типы ситуаций:")
    print(f"    опасная    — дистанция < 18 м  (нужно перестраиваться)")
    print(f"    нормальная — дистанция 18-48 м (активный сбор: dist задаётся явно)")
    print(f"    безопасная — дистанция > 48 м  (обычно держать полосу)\n")

    if not os.path.isfile(CFG_PATH):
        print(f"[ОШИБКА] {CFG_PATH} не найден")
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

            # ── Если этот тип уже набран — создаём нужный ──
            if collected[situation] >= target[situation]:
                need = [k for k, v in collected.items() if v < target[k]]
                if not need:
                    break
                if step - last_obs > 5:
                    last_obs = step
                    if "dangerous" in need:
                        force_dangerous(ego_lane, ego_pos, ego_speed)
                    elif "normal" in need:
                        # ── ТВОЁ УЛУЧШЕНИЕ: явная дистанция 18-48 м ──
                        force_normal(ego_lane, ego_pos)
                    # safe — ждём пока трафик разойдётся
                continue

            # ── Записываем строку ──
            action = heuristic_raw(ego_speed, ego_lane, gaps, speeds)
            if action > 2:
                action = 0

            row = [
                round(state_norm[0], 6),
                round(float(ego_lane == 1), 6),
                round(state_norm[2], 6),
                round(state_norm[5], 6),
                round(state_norm[3], 6),
                round(state_norm[6], 6),
                action,
            ]
            writer.writerow(row)
            collected[situation] += 1
            action_cnt[action]   += 1

            execute_action(action, ego_lane)

            if situation == "dangerous":
                try:
                    traci.vehicle.setSpeed(EGO_ID, -1)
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

            # ── Активно создаём нужную ситуацию ──
            danger_deficit = target["dangerous"] - collected["dangerous"]
            normal_deficit = target["normal"]    - collected["normal"]
            interval = max(5, 40 - danger_deficit // 10)
            if step - last_obs > interval:
                last_obs = step
                if danger_deficit > 0:
                    force_dangerous(ego_lane, ego_pos, ego_speed)
                elif normal_deficit > 0:
                    # ── ТВОЁ УЛУЧШЕНИЕ: явная дистанция 18-48 м ──
                    force_normal(ego_lane, ego_pos)

    traci.close()

    total   = sum(collected.values())
    elapsed = time.time() - t_start

    print(f"\n{'='*58}")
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
    names = ["держать полосу", "полоса 0      ", "полоса 1      "]
    for name, cnt in zip(names, action_cnt):
        bar = "█" * int(cnt * 20 / max(total, 1))
        print(f"    {name}: {cnt:>5} ({100*cnt/max(total,1):.1f}%)  {bar}")
    print(f"\n  Следующий шаг:")
    print(f"    python train_and_compare.py --dataset {OUTPUT_CSV}")
    print(f"{'='*58}\n")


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
    print(f"  Примерное время: ~{max(1, COLLECT_STEPS // 250)} мин\n")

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