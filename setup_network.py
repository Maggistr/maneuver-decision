"""
Запусти этот скрипт ПЕРВЫМ — он создаст правильный highway.net.xml

    python setup_network.py    (Windows cmd / PowerShell)
    python3 setup_network.py   (WSL / Linux)
"""

import os, sys, subprocess, re, platform

# ── Поиск SUMO (Windows / Linux / macOS) ────
SUMO_HOME  = os.environ.get("SUMO_HOME", "")
_IS_WIN    = platform.system() == "Windows"
_IS_MAC    = platform.system() == "Darwin"

_SEARCH_PATHS = []
if _IS_WIN:
    _SEARCH_PATHS = [
        r"C:\Program Files (x86)\Eclipse\Sumo",
        r"C:\Program Files\Eclipse\Sumo",
        r"D:\Programs\Eclipse\Sumo",
        r"C:\Sumo",
    ]
elif _IS_MAC:
    _SEARCH_PATHS = [
        "/usr/local/opt/sumo/share/sumo",
        "/opt/homebrew/opt/sumo/share/sumo",
        "/usr/local/share/sumo",
    ]
else:  # Linux / WSL
    _SEARCH_PATHS = [
        "/usr/share/sumo",
        "/usr/local/share/sumo",
        "/opt/sumo",
    ]

if not SUMO_HOME:
    for p in _SEARCH_PATHS:
        if os.path.isdir(p):
            SUMO_HOME = p
            break

# Ищем бинарник по имени
def find_bin(name):
    candidates = []
    if SUMO_HOME:
        candidates += [
            os.path.join(SUMO_HOME, "bin", name + ".exe"),  # Windows
            os.path.join(SUMO_HOME, "bin", name),           # Linux/Mac
        ]
    candidates += [
        f"/usr/bin/{name}",
        f"/usr/local/bin/{name}",
        f"/usr/share/sumo/bin/{name}",
        f"/opt/homebrew/bin/{name}",          # macOS Homebrew
        f"/usr/local/opt/sumo/bin/{name}",    # macOS Homebrew alt
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    # Последний шанс — поискать в PATH
    cmd = ["where" if _IS_WIN else "which", name]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        return res.stdout.strip().splitlines()[0]
    return None

NETGENERATE = find_bin("netgenerate")
SUMO_BIN    = find_bin("sumo")

if not NETGENERATE:
    print("[ОШИБКА] netgenerate не найден. Проверь SUMO_HOME.")
    sys.exit(1)

print(f"[OK] netgenerate: {NETGENERATE}")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NET_FILE   = os.path.join(SCRIPT_DIR, "highway.net.xml")

# ── Генерируем сеть: grid 2x2, длина сегмента 500 м, 3 полосы ──
# grid 2x2 даёт 4 перекрёстка и несколько прямых дорог —
# ego будет ездить по одной из них
cmd = [
    NETGENERATE,
    "--grid",
    "--grid.number",  "2",
    "--grid.length",  "500",
    "--default.lanenumber", "3",
    "--default.speed", "33.33",
    "--output-file", NET_FILE,
    "--no-warnings",
]

print(f"  Генерирую {NET_FILE} ...")
result = subprocess.run(cmd, capture_output=True, text=True)

if result.returncode != 0:
    print("[ОШИБКА] netgenerate завершился с ошибкой:")
    print(result.stderr)
    sys.exit(1)

if not os.path.isfile(NET_FILE):
    print("[ОШИБКА] Файл не создан.")
    sys.exit(1)

print("[OK] highway.net.xml создан!")

# ── Читаем все реальные edge ID ──────────────
with open(NET_FILE, "r", encoding="utf-8") as f:
    content = f.read()

all_edges  = re.findall(r'<edge id="([^"]+)"', content)
internals  = re.findall(r'<edge id="([^"]+)"[^>]*function="internal"', content)
real_edges = [e for e in all_edges if e not in internals]

print(f"[INFO] Найдено edge: {real_edges}")

# Берём горизонтальный edge (содержит "to" в имени, без минуса)
# В grid 2x2 имена вида "0/0to1/0", "-0/0to1/0" и т.д.
# Берём первый без минуса
chosen = None
for e in real_edges:
    if not e.startswith("-"):
        chosen = e
        break
if not chosen:
    chosen = real_edges[0]

print(f"[OK] Используем edge: '{chosen}'")

# ── Обновляем highway.rou.xml ────────────────
rou_file = os.path.join(SCRIPT_DIR, "highway.rou.xml")
with open(rou_file, "w", encoding="utf-8") as f:
    f.write(f"""<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">

    <vType id="ego_type"     accel="2.5" decel="4.5" sigma="0.0" length="5" maxSpeed="33.33" color="1,0,0"/>
    <vType id="traffic_type" accel="2.0" decel="4.0" sigma="0.5" length="5" maxSpeed="30.00" color="0,0,1"/>

    <route id="r0" edges="{chosen}"/>

    <vehicle id="ego" type="ego_type" route="r0" depart="0" departLane="1" departSpeed="25" color="1,0,0"/>

    <flow id="flow_lane0" type="traffic_type" route="r0" begin="0" end="300" period="3"  departLane="0" departSpeed="random" departPos="random"/>
    <flow id="flow_lane1" type="traffic_type" route="r0" begin="0" end="300" period="4"  departLane="1" departSpeed="random" departPos="random"/>
    <flow id="flow_lane2" type="traffic_type" route="r0" begin="0" end="300" period="3"  departLane="2" departSpeed="random" departPos="random"/>

</routes>
""")
print("[OK] highway.rou.xml обновлён")

# ── Обновляем collect_sumo_data.py ───────────
collect_file = os.path.join(SCRIPT_DIR, "collect_sumo_data.py")
if os.path.isfile(collect_file):
    with open(collect_file, "r", encoding="utf-8") as f:
        src = f.read()
    src = re.sub(r'EDGE_ID\s*=\s*"[^"]*"[^\n]*', f'EDGE_ID      = "{chosen}"', src)
    if SUMO_BIN:
        m = re.search(r'SUMO_BINARY' + r'\s*=\s*[^\n]+', src)
        if m:
            src = src[:m.start()] + 'SUMO_BINARY  = r"' + SUMO_BIN + '"' + src[m.end():]
    with open(collect_file, "w", encoding="utf-8") as f:
        f.write(src)
    print("[OK] collect_sumo_data.py обновлён")

print(f"""
{'='*50}
  Готово! Теперь запускай:
    python collect_sumo_data.py
{'='*50}
""")

# ── Создаём highway.sumocfg ──────────────────
cfg_file = os.path.join(SCRIPT_DIR, "highway.sumocfg")
with open(cfg_file, "w", encoding="utf-8") as f:
    f.write(f"""<configuration>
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
print("[OK] highway.sumocfg создан!")
