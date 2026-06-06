"""
=======================================================================
  demo_track.py — Визуализация трассы в SUMO GUI
=======================================================================

Запускает SUMO с графическим интерфейсом и показывает:
  - Трёхполосное шоссе
  - Ego-машина едёт по КОЛЬЦЕВОМУ маршруту
  - Трафик (синие машины)

  Цвет ego показывает текущую дорожную ситуацию:
    КРАСНЫЙ  — опасная    (gap < 18 м)
    ЖЁЛТЫЙ   — нормальная (18–48 м)
    ЗЕЛЁНЫЙ  — безопасная (> 48 м)

  Правила принятия решений (7 правил, ОТНОСИТЕЛЬНЫЕ действия):
    0 = держать полосу
    1 = повернуть ВЛЕВО  (lane_idx + 1)
    2 = повернуть ВПРАВО (lane_idx - 1)

  Понимание границ:
    - Крайняя правая (lane=0): вправо нельзя → только прямо или влево
    - Крайняя левая  (lane=2): влево нельзя  → только прямо или вправо

Запуск:
    python demo_track.py               # обычный режим (180 сек)
    python demo_track.py --slow        # замедленный (для объяснения)
    python demo_track.py --dangerous   # принудительно опасные ситуации
    python demo_track.py --duration 300  # своя длительность в секундах
=======================================================================
"""

import os, sys, time, random, platform, subprocess, argparse, tempfile

# ─────────────────────────────────────────────
#  ПОИСК SUMO
# ─────────────────────────────────────────────
SUMO_HOME = os.environ.get("SUMO_HOME", "")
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
except ImportError:
    print("[ОШИБКА] traci не найден. Установи: pip install traci")
    sys.exit(1)

# ─────────────────────────────────────────────
#  КОНСТАНТЫ
# ─────────────────────────────────────────────
EGO_ID       = "ego_demo"
NUM_LANES    = 3
MAX_SPEED    = 33.33
SENSOR_RANGE = 120.0
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))

LOOP_EDGES   = ["A0A1", "A1B1", "B1B0", "B0A0"]

# ─────────────────────────────────────────────
#  ПОИСК sumo-gui
# ─────────────────────────────────────────────
_gui_bin = "sumo-gui.exe" if _IS_WINDOWS else "sumo-gui"
SUMO_GUI = ""
if SUMO_HOME:
    candidate = os.path.join(SUMO_HOME, "bin", _gui_bin)
    if os.path.isfile(candidate):
        SUMO_GUI = candidate
if not SUMO_GUI:
    r = subprocess.run(
        ["where" if _IS_WINDOWS else "which", _gui_bin],
        capture_output=True, text=True
    )
    if r.returncode == 0:
        SUMO_GUI = r.stdout.strip().splitlines()[0]

if not SUMO_GUI:
    print("[ОШИБКА] sumo-gui не найден.")
    sys.exit(1)

# ─────────────────────────────────────────────
#  ВРЕМЕННЫЕ ФАЙЛЫ
# ─────────────────────────────────────────────
def make_demo_files():
    long_route = " ".join(LOOP_EDGES * 60)

    routes_xml = f"""<routes>
    <vType id="ego_demo_type" accel="2.5" decel="4.5" sigma="0.0" length="5"
           maxSpeed="33.33" color="0,200,0,255" lcStrategic="0"/>
    <vType id="traffic_demo"  accel="2.0" decel="4.0" sigma="0.5" length="5"
           maxSpeed="30.00" color="0,0,255,255"/>

    <route id="loop_route" edges="{long_route}"/>

    <vehicle id="{EGO_ID}" type="ego_demo_type" route="loop_route"
             depart="1" departLane="1" departSpeed="20"/>

    <flow id="flow0" type="traffic_demo" route="loop_route"
          begin="0" end="99999" period="3"
          departLane="0" departSpeed="random" departPos="random"/>
    <flow id="flow1" type="traffic_demo" route="loop_route"
          begin="0" end="99999" period="4"
          departLane="1" departSpeed="random" departPos="random"/>
    <flow id="flow2" type="traffic_demo" route="loop_route"
          begin="0" end="99999" period="3"
          departLane="2" departSpeed="random" departPos="random"/>
</routes>"""

    rou_file = tempfile.NamedTemporaryFile(
        mode="w", suffix="_demo.rou.xml", delete=False,
        encoding="utf-8", dir=SCRIPT_DIR
    )
    rou_file.write(routes_xml)
    rou_file.close()

    cfg_xml = f"""<configuration>
    <input>
        <net-file value="highway.net.xml"/>
        <route-files value="{os.path.basename(rou_file.name)}"/>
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
</configuration>"""

    cfg_file = tempfile.NamedTemporaryFile(
        mode="w", suffix="_demo.sumocfg", delete=False,
        encoding="utf-8", dir=SCRIPT_DIR
    )
    cfg_file.write(cfg_xml)
    cfg_file.close()

    return rou_file.name, cfg_file.name


# ─────────────────────────────────────────────
#  СЕНСОРЫ
# ─────────────────────────────────────────────
def get_state():
    """
    Считывает состояние ego и возвращает:
      (speed, lane, pos, edge, gaps[], speeds[])
    """
    if EGO_ID not in traci.vehicle.getIDList():
        return None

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

    return ego_speed, ego_lane, ego_pos, ego_edge, gaps, speeds


# ─────────────────────────────────────────────
#  ЦВЕТ ПО СИТУАЦИИ
# ─────────────────────────────────────────────
def classify_and_color(ego_lane, gaps):
    cur_gap = gaps[ego_lane]
    if cur_gap < 18.0:
        traci.vehicle.setColor(EGO_ID, (255, 0, 0, 255))
        return "ОПАСНАЯ   ", cur_gap
    elif cur_gap < 48.0:
        traci.vehicle.setColor(EGO_ID, (255, 200, 0, 255))
        return "НОРМАЛЬНАЯ", cur_gap
    else:
        traci.vehicle.setColor(EGO_ID, (0, 200, 0, 255))
        return "БЕЗОПАСНАЯ", cur_gap


# ─────────────────────────────────────────────
#  IF-ELSE КОНТРОЛЛЕР (7 правил)
# ─────────────────────────────────────────────
def heuristic(ego_speed, ego_lane, gaps, speeds):
    """
    7 правил с ОТНОСИТЕЛЬНЫМИ действиями и учётом границ полос.

    Возвращает (action, rule_name):
        action = 0 (держать), 1 (влево), 2 (вправо)
        rule_name = строка с описанием сработавшего правила
    """
    gap_ahead = gaps[ego_lane]
    spd_ahead = speeds[ego_lane]

    can_left  = (ego_lane < NUM_LANES - 1)
    can_right = (ego_lane > 0)
    is_rightmost = not can_right

    gap_left  = gaps[ego_lane + 1] if can_left  else SENSOR_RANGE
    gap_right = gaps[ego_lane - 1] if can_right else SENSOR_RANGE

    # ── Правило 1: Аварийный выезд влево ──────────────────────────
    if gap_ahead < 15.0 and can_left and gap_left > gap_ahead + 10.0:
        return 1, f"Пр.1 Аварийный выезд ВЛЕВО (впереди {gap_ahead:.0f}м)"

    # ── Правило 2: Аварийный выезд вправо ─────────────────────────
    if gap_ahead < 15.0 and can_right and gap_right > gap_ahead + 10.0:
        return 2, f"Пр.2 Аварийный выезд ВПРАВО (впереди {gap_ahead:.0f}м)"

    # ── Правило 3: В крайней правой — только влево ────────────────
    if is_rightmost and gap_ahead < 22.0 and can_left and gap_left > 18.0:
        return 1, f"Пр.3 Крайняя правая → ВЛЕВО (впереди {gap_ahead:.0f}м)"

    # ── Правило 4: Держись правее (ПДД) ───────────────────────────
    if not is_rightmost and can_right:
        if gap_right > gap_ahead + 24.0 and gap_right > 36.0:
            return 2, f"Пр.4 Держись правее → ВПРАВО (справа {gap_right:.0f}м)"

    # ── Правило 5: Оптимизация — слева свободнее ──────────────────
    if can_left and gap_left > gap_ahead + 30.0 and gap_left > 36.0:
        return 1, f"Пр.5 Оптимизация → ВЛЕВО (слева {gap_left:.0f}м)"

    # ── Правило 6: Обгон медленной машины ─────────────────────────
    if (gap_ahead < 36.0 and spd_ahead < ego_speed - 3.0
            and can_left and gap_left > 27.0):
        return 1, f"Пр.6 Обгон → ВЛЕВО (впереди {spd_ahead:.1f} м/с)"

    # ── Правило 7: Держать полосу (по умолчанию) ──────────────────
    return 0, "Пр.7 Держать полосу"


# ─────────────────────────────────────────────
#  ВЫПОЛНИТЬ МАНЁВР (ОТНОСИТЕЛЬНОЕ ДЕЙСТВИЕ)
# ─────────────────────────────────────────────
def execute_action(action, ego_lane):
    if EGO_ID not in traci.vehicle.getIDList():
        return
    if action == 1:
        target = ego_lane + 1
        if target < NUM_LANES:
            try:
                traci.vehicle.changeLane(EGO_ID, target, duration=3.0)
            except Exception:
                pass
    elif action == 2:
        target = ego_lane - 1
        if target >= 0:
            try:
                traci.vehicle.changeLane(EGO_ID, target, duration=3.0)
            except Exception:
                pass
    # action == 0: ничего не делаем


# ─────────────────────────────────────────────
#  ПРИНУДИТЕЛЬНАЯ ОПАСНАЯ СИТУАЦИЯ
# ─────────────────────────────────────────────
_obs_counter = 0


def force_dangerous(ego_lane, ego_pos, ego_edge):
    global _obs_counter
    try:
        traci.vehicle.setSpeed(EGO_ID, 5.0)
    except Exception:
        pass

    try:
        edge_len = traci.lane.getLength(f"{ego_edge}_0")
    except Exception:
        edge_len = 500.0

    safe_max   = max(ego_pos + 5, edge_len - 20)
    target_pos = min(ego_pos + random.uniform(7, 13), safe_max)

    if target_pos >= edge_len - 5:
        return

    for vid in traci.vehicle.getIDList():
        if vid == EGO_ID:
            continue
        try:
            traci.vehicle.moveTo(vid, f"{ego_edge}_{ego_lane}", target_pos)
            traci.vehicle.setSpeed(vid, 0.0)
            traci.vehicle.setColor(vid, (255, 80, 80, 255))
            return
        except Exception:
            continue

    _obs_counter += 1
    try:
        traci.vehicle.add(
            f"obs_{_obs_counter}", "loop_route",
            typeID="traffic_demo",
            departLane=str(ego_lane),
            departSpeed="0",
            departPos=str(round(target_pos, 1)),
        )
    except Exception:
        pass


# ─────────────────────────────────────────────
#  ГЛАВНЫЙ ЦИКЛ
# ─────────────────────────────────────────────
def run_demo(duration=180, slow_mode=False, force_dangerous_mode=False):
    net_path = os.path.join(SCRIPT_DIR, "highway.net.xml")
    if not os.path.isfile(net_path):
        print(f"[ОШИБКА] highway.net.xml не найден.")
        print("  Запусти сначала: python setup_network.py")
        sys.exit(1)

    rou_path, cfg_path = make_demo_files()

    print("\n" + "="*70)
    print("  ДЕМО: Визуализация трассы SUMO (7 правил if-else)")
    print("="*70)
    print(f"  Длительность: {duration} сек  |  Ego едёт по кольцу")
    print()
    print("  Цвет ego-машины:")
    print("    КРАСНЫЙ  — опасная    (gap < 18 м)")
    print("    ЖЁЛТЫЙ   — нормальная (18–48 м)")
    print("    ЗЕЛЁНЫЙ  — безопасная (> 48 м)")
    print()
    print("  Действия (ОТНОСИТЕЛЬНЫЕ):")
    print("    0 = держать полосу")
    print("    1 = повернуть ВЛЕВО  (lane+1, к центру дороги)")
    print("    2 = повернуть ВПРАВО (lane-1, к обочине)")
    print()
    print("  Границы полос (lane 0=правая, 2=левая):")
    print("    Крайняя правая (lane=0): Правило 3 — только влево!")
    print("    Крайняя левая  (lane=2): влево нельзя, только вправо")
    if slow_mode:         print("  Режим: ЗАМЕДЛЕННЫЙ")
    if force_dangerous_mode: print("  Режим: ОПАСНЫЕ СИТУАЦИИ")
    print("="*70 + "\n")

    step_delay = 0.05 if slow_mode else 0.01

    sumo_cmd = [
        SUMO_GUI, "-c", cfg_path,
        "--step-length", "0.1",
        "--collision.action", "none",
        "--no-warnings",
        "--start",
        "--delay", "50" if slow_mode else "20",
    ]

    try:
        traci.start(sumo_cmd)
        print("[OK] SUMO GUI запущен\n")
        print(f"  {'Время':>6}  {'П':>2}  {'Скор':>7}  {'Впер':>6}  {'Лев':>6}  {'Прав':>6}   Ситуация      Решение")
        print("  " + "-"*90)

        step       = 0
        last_force = 0
        last_print = 0
        max_steps  = int(duration / 0.1)

        while step < max_steps:
            traci.simulationStep()
            step += 1

            if EGO_ID not in traci.vehicle.getIDList():
                time.sleep(0.02)
                continue

            state = get_state()
            if state is None:
                continue

            ego_speed, ego_lane, ego_pos, ego_edge, gaps, speeds = state

            situation, cur_gap = classify_and_color(ego_lane, gaps)
            action, rule = heuristic(ego_speed, ego_lane, gaps, speeds)

            # Показываем доступность соседних полос
            gap_left  = gaps[ego_lane + 1] if ego_lane < NUM_LANES - 1 else -1
            gap_right = gaps[ego_lane - 1] if ego_lane > 0             else -1
            left_str  = f"{gap_left:5.0f}м" if gap_left  >= 0 else "  ---"
            right_str = f"{gap_right:5.0f}м" if gap_right >= 0 else "  ---"

            execute_action(action, ego_lane)

            if force_dangerous_mode and step - last_force > 40:
                last_force = step
                force_dangerous(ego_lane, ego_pos, ego_edge)

            if step - last_print >= 5:
                last_print = step
                # Полоса с пометкой границы
                lane_str = str(ego_lane)
                if ego_lane == 0:
                    lane_str = "0R"   # R = rightmost (крайняя правая)
                elif ego_lane == NUM_LANES - 1:
                    lane_str = "2L"   # L = leftmost (крайняя левая)
                print(
                    f"  {step*0.1:6.1f}s  {lane_str:>2}  "
                    f"{ego_speed:5.1f}м/с  "
                    f"{cur_gap:5.0f}м  "
                    f"{left_str}  {right_str}  "
                    f"{situation}  {rule}"
                )

            time.sleep(step_delay)

    except traci.exceptions.FatalTraCIError:
        print("\n  [INFO] SUMO GUI закрыт пользователем")
    except KeyboardInterrupt:
        print("\n  [INFO] Остановлено (Ctrl+C)")
    finally:
        try:
            traci.close()
        except Exception:
            pass
        for f in [rou_path, cfg_path]:
            try:
                os.remove(f)
            except Exception:
                pass

    print("\n" + "="*70)
    print("  Демонстрация завершена")
    print("="*70 + "\n")


# ─────────────────────────────────────────────
#  ТОЧКА ВХОДА
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Визуализация трассы SUMO — 7 правил if-else",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Примеры:\n"
            "  python demo_track.py\n"
            "  python demo_track.py --slow\n"
            "  python demo_track.py --dangerous\n"
            "  python demo_track.py --duration 300 --slow\n"
        )
    )
    parser.add_argument("--slow",      action="store_true",
                        help="Замедленный режим")
    parser.add_argument("--dangerous", action="store_true",
                        help="Принудительно создавать опасные ситуации")
    parser.add_argument("--duration",  type=int, default=180,
                        help="Длительность симуляции в секундах (по умолч. 180)")
    args = parser.parse_args()

    run_demo(
        duration=args.duration,
        slow_mode=args.slow,
        force_dangerous_mode=args.dangerous,
    )
