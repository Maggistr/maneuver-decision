"""
=======================================================================
  demo_track.py — Визуализация трассы в SUMO GUI
=======================================================================

Запускает SUMO с графическим интерфейсом и показывает:
  - Трёхполосное шоссе (сеть grid 2×2)
  - Ego-машина едёт по КОЛЬЦЕВОМУ маршруту — не уезжает с трассы
  - Трафик (синие машины)

  Цвет ego показывает текущую дорожную ситуацию:
    КРАСНЫЙ  — опасная   (дистанция < 18 м)
    ЖЁЛТЫЙ   — нормальная (18–48 м)
    ЗЕЛЁНЫЙ  — безопасная (> 48 м)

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

# Кольцевой маршрут по сети grid 2x2: A0→A1→B1→B0→A0→...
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
    print("  Убедись что SUMO установлен с GUI (не только консольная версия).")
    sys.exit(1)

# ─────────────────────────────────────────────
#  ВРЕМЕННЫЕ ФАЙЛЫ: кольцевой маршрут для ego
# ─────────────────────────────────────────────
def make_demo_files():
    """Создаёт временные .rou.xml и .sumocfg с кольцевым маршрутом."""
    # Повторяем маршрут 60 раз — ego едет ~2 часа не уезжая с трассы
    long_route = " ".join(LOOP_EDGES * 60)

    routes_xml = f"""<routes>
        <vType id="ego_demo_type" accel="2.5" decel="4.5" sigma="0.0" length="5"
               maxSpeed="33.33" color="0,200,0,255" lcStrategic="0"/>
        <vType id="traffic_demo"  accel="2.0" decel="4.0" sigma="0.5" length="5"
               maxSpeed="30.00" color="0,0,255,255"/>

        <route id="loop_route" edges="{long_route}"/>

        <vehicle id="{EGO_ID}" type="ego_demo_type" route="loop_route"
                 depart="1" departLane="1" departSpeed="20"/>

        <!-- Трафик тоже едет по кольцу -->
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
    if EGO_ID not in traci.vehicle.getIDList():
        return None

    ego_speed = traci.vehicle.getSpeed(EGO_ID)
    ego_lane  = traci.vehicle.getLaneIndex(EGO_ID)
    ego_pos   = traci.vehicle.getLanePosition(EGO_ID)
    ego_edge  = traci.vehicle.getRoadID(EGO_ID)
    ego_lane_id = f"{ego_edge}_{ego_lane}"

    gaps   = [SENSOR_RANGE] * NUM_LANES
    speeds = [ego_speed]    * NUM_LANES

    # Получаем маршрут ego (последовательность рёбер)
    route_edges = traci.vehicle.getRoute(EGO_ID)
    try:
        idx = route_edges.index(ego_edge)
    except ValueError:
        idx = 0
    future_edges = route_edges[idx:]   # все рёбра от текущего до конца маршрута

    for vid in traci.vehicle.getIDList():
        if vid == EGO_ID:
            continue
        try:
            v_edge = traci.vehicle.getRoadID(vid)
            v_lane = traci.vehicle.getLaneIndex(vid)
            v_pos  = traci.vehicle.getLanePosition(vid)
            v_speed = traci.vehicle.getSpeed(vid)
        except Exception:
            continue

        if v_lane >= NUM_LANES:
            continue

        # Проверяем, находится ли vid на одном из будущих рёбер (включая текущее)
        if v_edge not in future_edges:
            continue

        # Вычисляем расстояние от ego до vid
        dist = 0.0
        if v_edge == ego_edge:
            # На том же ребре: расстояние = разница позиций (только если vid впереди)
            if v_pos > ego_pos:
                dist = v_pos - ego_pos
            else:
                continue
        else:
            # На следующем ребре: остаток текущего + длины промежуточных рёбер + позиция vid
            # Длина текущего ребра (берём длину текущей полосы)
            try:
                current_len = traci.lane.getLength(ego_lane_id)
            except:
                current_len = 500.0
            dist = current_len - ego_pos   # до конца текущего ребра

            # Добавляем длины всех промежуточных рёбер до v_edge (не включая v_edge)
            found = False
            for e in future_edges[1:]:   # пропускаем текущее ребро
                if e == v_edge:
                    found = True
                    break
                # Длина ребра (берём длину любой полосы)
                try:
                    dist += traci.lane.getLength(f"{e}_0")
                except:
                    dist += 500.0
            if not found:
                continue
            # Добавляем позицию vid на его ребре
            dist += v_pos

        if 0 < dist < SENSOR_RANGE and dist < gaps[v_lane]:
            gaps[v_lane] = dist
            speeds[v_lane] = v_speed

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
#  IF-ELSE КОНТРОЛЛЕР
# ─────────────────────────────────────────────
def heuristic(ego_speed, ego_lane, gaps, speeds):
    cur_gap = gaps[ego_lane]

    if cur_gap < 20.0:
        for l in range(NUM_LANES):
            if abs(l - ego_lane) == 1 and gaps[l] > cur_gap + 15.0:
                return l + 1, "Правило 1: опасно впереди → перестройся"

    for l in range(NUM_LANES):
        if abs(l - ego_lane) == 1:
            if gaps[l] > cur_gap + 25.0 and gaps[l] > 30.0:
                return l + 1, "Правило 2: сосед свободнее → оптимизация"

    if cur_gap < 30.0 and speeds[ego_lane] < ego_speed - 3.0:
        for l in range(NUM_LANES):
            if abs(l - ego_lane) == 1 and speeds[l] > ego_speed - 1.0:
                return l + 1, "Правило 3: сосед быстрее → обгон"

    return 0, "Держать полосу"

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
    target_pos = min(ego_pos + random.uniform(7, 13), 490)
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
    # Если не нашли кого двигать — добавляем новую машину
    _obs_counter += 1
    try:
        traci.vehicle.add(
            f"obs_{_obs_counter}", "loop_route",
            typeID="traffic_demo",
            departLane=str(ego_lane),
            departSpeed="0",
            departPos=str(round(min(ego_pos + 8, 490), 1)),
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

    print("\n" + "="*60)
    print("  ДЕМО: Визуализация трассы SUMO")
    print("="*60)
    print(f"  Длительность: {duration} сек  |  Ego едёт по кольцу")
    print()
    print("  Цвет ego-машины:")
    print("    КРАСНЫЙ  — опасная    (дистанция < 18 м)")
    print("    ЖЁЛТЫЙ   — нормальная (18–48 м)")
    print("    ЗЕЛЁНЫЙ  — безопасная (> 48 м)")
    if slow_mode:        print("  Режим: ЗАМЕДЛЕННЫЙ")
    if force_dangerous_mode: print("  Режим: ОПАСНЫЕ СИТУАЦИИ")
    print("="*60 + "\n")

    # Задержка между шагами — замедляет симуляцию в GUI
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
        print(f"  {'Время':>6}  {'П'}  {'Скорость':>10}  {'Дист':>7}   Ситуация      Решение")
        print("  " + "-"*78)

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

            if action != 0:
                target = action - 1
                if target != ego_lane:
                    try:
                        traci.vehicle.changeLane(EGO_ID, target, duration=3.0)
                    except Exception:
                        pass

            if force_dangerous_mode and step - last_force > 40:
                last_force = step
                force_dangerous(ego_lane, ego_pos, ego_edge)

            if step - last_print >= 5:
                last_print = step
                bar = "█" * min(int(cur_gap / 6), 20) + "░" * max(0, 20 - int(cur_gap / 6))
                print(
                    f"  {step*0.1:6.1f}s  {ego_lane}  "
                    f"{ego_speed:5.1f} м/с  "
                    f"{cur_gap:6.1f}м [{bar}]  "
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

    print("\n" + "="*60)
    print("  Демонстрация завершена")
    print("="*60 + "\n")


# ─────────────────────────────────────────────
#  ТОЧКА ВХОДА
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Визуализация трассы SUMO для демонстрации проекта",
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
                        help="Замедленный режим (удобно для объяснения)")
    parser.add_argument("--dangerous", action="store_true",
                        help="Принудительно создавать опасные ситуации")
    parser.add_argument("--duration",  type=int, default=180,
                        help="Длительность в секундах симуляции (по умолч. 180)")
    args = parser.parse_args()

    run_demo(
        duration=args.duration,
        slow_mode=args.slow,
        force_dangerous_mode=args.dangerous,
    )
