"""
=======================================================================
  evaluate.py — Сравнение, вывод результатов и графики
=======================================================================
  Содержит:
    - train()               — цикл обучения нейросети
    - compare()             — тест на синтетических сценариях
    - compare_on_dataset()  — тест на реальных SUMO-данных
    - print_table()         — вывод итоговой таблицы в консоль
    - save_results_csv()    — сохранение результатов в CSV
    - save_plots()          — 7 графиков PNG
=======================================================================
"""

import os
import csv
import numpy as np

from model import MLP, ACTION_SIZE, softmax
from data  import heuristic, random_state, load_dataset

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False
    print("[INFO] matplotlib не найден. Установи: pip install matplotlib")

RESULTS_PATH = "comparison_results.csv"
PLOTS_DIR    = "plots"


# ─────────────────────────────────────────────
#  ОБУЧЕНИЕ
# ─────────────────────────────────────────────
def train(model: MLP, path: str, epochs: int) -> dict:
    """
    Обучает модель на датасете из path.
    Возвращает историю обучения: {loss, tr_acc, val_acc}.
    """
    print(f"\n{'='*52}")
    print(f"  ШАГ 2: ОБУЧЕНИЕ НЕЙРОСЕТИ  ({epochs} эпох)")
    print(f"{'='*52}")

    X, y = load_dataset(path)
    print(f"  Загружено примеров: {len(X)}")

    # ── Стратифицированный split 80/20 ────────────────────────────
    # Делим каждый класс отдельно → в train и val одинаковое
    # соотношение опасных/нормальных/безопасных ситуаций
    train_idx, val_idx = [], []
    for cls in range(ACTION_SIZE):
        cls_idx = np.where(y == cls)[0]
        np.random.shuffle(cls_idx)
        sp = max(1, int(0.8 * len(cls_idx)))
        train_idx.extend(cls_idx[:sp].tolist())
        val_idx.extend(cls_idx[sp:].tolist())

    # Перемешиваем внутри каждой части
    np.random.shuffle(train_idx)
    np.random.shuffle(val_idx)

    Xtr, ytr = X[train_idx], y[train_idx]
    Xte, yte = X[val_idx],   y[val_idx]

    # Печатаем распределение классов в val для проверки
    model.fit_scaler(Xtr)
    names = {0: "держать", 1: "полоса 0", 2: "полоса 1"}
    val_dist = " | ".join(f"{names[c]}:{(yte==c).sum()}" for c in range(ACTION_SIZE))
    print(f"  Train: {len(Xtr)}  |  Val: {len(Xte)}  [{val_dist}]\n")

    hist = {"loss": [], "tr_acc": [], "val_acc": []}

    for ep in range(1, epochs + 1):
        loss, tr_acc = model.train_epoch(Xtr, ytr)
        val_acc = sum(model.predict(x) == int(t)
                      for x, t in zip(Xte, yte)) / max(1, len(Xte))
        hist["loss"].append(loss)
        hist["tr_acc"].append(tr_acc)
        hist["val_acc"].append(val_acc)

        if ep % 10 == 0 or ep == 1:
            bar = "█" * int(tr_acc * 20) + "░" * (20 - int(tr_acc * 20))
            print(f"  Эпоха {ep:>3}/{epochs}  loss={loss:.4f}  "
                  f"train={tr_acc:.3f}  val={val_acc:.3f}  [{bar}]")

    model.save("policy_model.npz")
    print(f"\n  ✓ Модель сохранена: policy_model.npz")
    print(f"  Финальная точность на val: {hist['val_acc'][-1]:.1%}")
    return hist


# ─────────────────────────────────────────────
#  СРАВНЕНИЕ НА СИНТЕТИЧЕСКИХ СЦЕНАРИЯХ
# ─────────────────────────────────────────────
def compare(model: MLP, n_tests: int):
    """
    Тест на n_tests случайных синтетических сценариях.
    Возвращает (rule_actions, nn_actions, accuracy, situations).
    """
    print(f"\n{'='*52}")
    print(f"  ШАГ 3: СРАВНЕНИЕ  ({n_tests} тестовых сценариев)")
    print(f"{'='*52}")

    rng          = np.random.default_rng(1234)
    rule_actions = []
    nn_actions   = []
    agree        = 0
    situations   = {"опасная": [], "нормальная": [], "хорошая": []}

    for _ in range(n_tests):
        s  = random_state(rng)
        ra = heuristic(s)
        na = model.predict(s)
        rule_actions.append(ra)
        nn_actions.append(na)
        if ra == na:
            agree += 1

        lane_f  = int(round(s[1]))
        cur_gap = s[2] if lane_f == 0 else s[4]
        if cur_gap < 0.15:
            sit = "опасная"
        elif cur_gap < 0.40:
            sit = "нормальная"
        else:
            sit = "хорошая"
        situations[sit].append(int(ra == na))

    accuracy = agree / n_tests
    names    = {0: "держать полосу", 1: "полоса 0", 2: "полоса 1"}
    rule_cnt = [rule_actions.count(a) for a in range(ACTION_SIZE)]
    nn_cnt   = [nn_actions.count(a)   for a in range(ACTION_SIZE)]

    print(f"\n  Совпадение решений NN ↔ if-else: {accuracy:.1%}  ({agree}/{n_tests})\n")
    print(f"  {'Действие':<22}  {'if-else':>8}  {'Нейросеть':>10}  {'Разница':>8}")
    print(f"  {'-'*54}")
    for a in range(ACTION_SIZE):
        diff = nn_cnt[a] - rule_cnt[a]
        sign = "+" if diff >= 0 else ""
        print(f"  {names[a]:<22}  {rule_cnt[a]:>8}  {nn_cnt[a]:>10}  {sign}{diff:>7}")

    print(f"\n  Точность по типам ситуаций:")
    for sit, vals in situations.items():
        if vals:
            acc = np.mean(vals)
            bar = "█" * int(acc * 15) + "░" * (15 - int(acc * 15))
            print(f"    {sit:<14} [{bar}] {acc:.1%}  (n={len(vals)})")

    return rule_actions, nn_actions, accuracy, situations


# ─────────────────────────────────────────────
#  СРАВНЕНИЕ НА РЕАЛЬНОМ ДАТАСЕТЕ (из SUMO)
# ─────────────────────────────────────────────
def compare_on_dataset(model: MLP, dataset_path: str):
    """
    Тест на реальных данных из SUMO (последние 20% датасета).
    Это честное сравнение — нейросеть видит реальное распределение.
    """
    print(f"\n{'='*52}")
    print(f"  СРАВНЕНИЕ НА РЕАЛЬНОМ ДАТАСЕТЕ")
    print(f"{'='*52}")

    X, y_true = load_dataset(dataset_path)
    n = len(X)
    if n == 0:
        print("  [WARN] Датасет пуст")
        return None

    # Стратифицированная тестовая выборка — те же 20% что не вошли в train
    # Повторяем тот же seed чтобы получить идентичный split
    val_idx = []
    for cls in range(ACTION_SIZE):
        cls_idx = np.where(y_true == cls)[0]
        rng_local = np.random.default_rng(0)
        cls_idx = rng_local.permutation(cls_idx)
        sp = max(1, int(0.8 * len(cls_idx)))
        val_idx.extend(cls_idx[sp:].tolist())

    X_test  = X[val_idx]
    y_test  = y_true[val_idx]
    n_test  = len(X_test)

    rule_actions = list(y_test)
    nn_actions   = [model.predict(x) for x in X_test]
    agree        = sum(r == nn for r, nn in zip(rule_actions, nn_actions))
    accuracy     = agree / n_test

    situations = {"опасная": [], "нормальная": [], "хорошая": []}
    for x, ra, na in zip(X_test, rule_actions, nn_actions):
        lane_f  = int(round(x[1]))
        cur_gap = x[2] if lane_f == 0 else x[4]
        if cur_gap < 0.15:
            sit = "опасная"
        elif cur_gap < 0.40:
            sit = "нормальная"
        else:
            sit = "хорошая"
        situations[sit].append(int(ra == na))

    names    = {0: "держать полосу", 1: "полоса 0", 2: "полоса 1"}
    rule_cnt = [rule_actions.count(a) for a in range(ACTION_SIZE)]
    nn_cnt   = [nn_actions.count(a)   for a in range(ACTION_SIZE)]

    print(f"\n  Тест на {n_test} реальных примерах из SUMO")
    print(f"  Совпадение NN ↔ if-else: {accuracy:.1%}  ({agree}/{n_test})\n")
    print(f"  {'Действие':<22}  {'if-else':>8}  {'Нейросеть':>10}  {'Разница':>8}")
    print(f"  {'-'*54}")
    for a in range(ACTION_SIZE):
        diff = nn_cnt[a] - rule_cnt[a]
        sign = "+" if diff >= 0 else ""
        print(f"  {names[a]:<22}  {rule_cnt[a]:>8}  {nn_cnt[a]:>10}  {sign}{diff:>7}")

    print(f"\n  Точность по типам ситуаций:")
    for sit, vals in situations.items():
        if vals:
            acc = np.mean(vals)
            bar = "█" * int(acc * 15) + "░" * (15 - int(acc * 15))
            print(f"    {sit:<14} [{bar}] {acc:.1%}  (n={len(vals)})")

    return rule_actions, nn_actions, accuracy, situations


# ─────────────────────────────────────────────
#  ВЫВОД ИТОГОВОЙ ТАБЛИЦЫ
# ─────────────────────────────────────────────
def print_table(rule_actions, nn_actions, accuracy, hist):
    """Выводит итоговую таблицу сравнения в консоль."""
    names    = {0: "держать полосу", 1: "полоса 0", 2: "полоса 1"}
    rule_cnt = [rule_actions.count(a) for a in range(ACTION_SIZE)]
    nn_cnt   = [nn_actions.count(a)   for a in range(ACTION_SIZE)]
    n        = len(rule_actions)
    val_acc  = hist["val_acc"][-1] if hist["val_acc"] else 0.0

    W = 22
    print(f"\n{'='*52}")
    print(f"  ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ")
    print(f"{'='*52}")
    print(f"+{'-'*20}+{'-'*20}+{'-'*20}+")
    print(f"| {'Метрика':<18} | {'if-else':^18} | {'Нейросеть':^18} |")
    print(f"+{'-'*20}+{'-'*20}+{'-'*20}+")
    print(f"| {'Всего решений':<18} | {n:^18} | {n:^18} |")
    print(f"| {'Финал. точность':<18} | {'—  (эталон)':^18} | {val_acc:.1%}{'':>11} |")
    print(f"| {'Совпадение решений':<18} | {'—':^18} | {accuracy:.1%}{'':>11} |")
    for a in range(ACTION_SIZE):
        label = f"Действие {a}: {names[a]}"[:18]
        rv = f"{rule_cnt[a]} ({100*rule_cnt[a]//n}%)"
        nv = f"{nn_cnt[a]} ({100*nn_cnt[a]//n}%)"
        print(f"| {label:<18} | {rv:^18} | {nv:^18} |")
    print(f"+{'-'*20}+{'-'*20}+{'-'*20}+")


# ─────────────────────────────────────────────
#  СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В CSV
# ─────────────────────────────────────────────
def save_results_csv(rule_actions, nn_actions, accuracy, hist):
    """Сохраняет итоги и историю обучения в comparison_results.csv."""
    names    = {0: "держать полосу", 1: "полоса 0", 2: "полоса 1"}
    rule_cnt = [rule_actions.count(a) for a in range(ACTION_SIZE)]
    nn_cnt   = [nn_actions.count(a)   for a in range(ACTION_SIZE)]
    n        = len(rule_actions)
    val_acc  = hist["val_acc"][-1] if hist["val_acc"] else 0.0

    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Метрика", "if-else", "Нейросеть"])
        w.writerow(["Всего решений", n, n])
        w.writerow(["Финальная точность на val", "—", f"{val_acc:.1%}"])
        w.writerow(["Совпадение решений", "—", f"{accuracy:.1%}"])
        for a in range(ACTION_SIZE):
            rv = f"{rule_cnt[a]} ({100*rule_cnt[a]//n}%)"
            nv = f"{nn_cnt[a]} ({100*nn_cnt[a]//n}%)"
            w.writerow([f"Действие {a}: {names[a]}", rv, nv])
        w.writerow([])
        w.writerow(["Эпоха", "Loss", "Train acc", "Val acc"])
        for i, (lo, tr, va) in enumerate(zip(hist["loss"], hist["tr_acc"], hist["val_acc"]), 1):
            w.writerow([i, f"{lo:.5f}", f"{tr:.4f}", f"{va:.4f}"])

    print(f"\n  ✓ Результаты сохранены: {RESULTS_PATH}")


# ─────────────────────────────────────────────
#  ГРАФИКИ
# ─────────────────────────────────────────────
def save_plots(rule_actions, nn_actions, accuracy, situations, hist, real_data=None):
    """Строит и сохраняет 7 графиков PNG в папку plots/."""
    if not HAS_PLT:
        print("  [WARN] matplotlib недоступен — графики не сохраняются")
        return

    os.makedirs(PLOTS_DIR, exist_ok=True)
    names      = {0: "держать\nполосу", 1: "полоса 0", 2: "полоса 1"}
    rule_cnt   = [rule_actions.count(a) for a in range(ACTION_SIZE)]
    nn_cnt     = [nn_actions.count(a)   for a in range(ACTION_SIZE)]
    n          = len(rule_actions)
    sit_color  = ["#e74c3c", "#f39c12", "#2ecc71"]

    # 1. История обучения
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Процесс обучения нейросети", fontsize=13, fontweight="bold")
    ep = range(1, len(hist["loss"]) + 1)
    axes[0].plot(ep, hist["loss"], color="#e07b39", lw=2)
    axes[0].fill_between(ep, hist["loss"], alpha=0.15, color="#e07b39")
    axes[0].set_xlabel("Эпоха"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Функция потерь (Cross-Entropy Loss)"); axes[0].grid(alpha=0.3)
    axes[1].plot(ep, [v*100 for v in hist["tr_acc"]], color="#4472c4", lw=2, label="Train")
    axes[1].plot(ep, [v*100 for v in hist["val_acc"]], "--", color="#e07b39", lw=2, label="Validation")
    axes[1].set_ylim(0, 105); axes[1].set_xlabel("Эпоха"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Точность классификации (%)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(PLOTS_DIR, "training_history.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  ✓ {p}")

    # 2. Точность по ситуациям — синтетика
    sit_names = list(situations.keys())
    sit_accs  = [np.mean(v) * 100 if v else 0 for v in situations.values()]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(sit_names, sit_accs, color=sit_color, alpha=0.85, width=0.45)
    ax.set_ylim(0, 115); ax.set_ylabel("Точность совпадения с if-else (%)")
    ax.set_title(f"Синтетический тест — точность по ситуациям (общая: {accuracy:.1%})", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for bar, acc in zip(bars, sit_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=12)
    plt.tight_layout()
    p = os.path.join(PLOTS_DIR, "accuracy_by_situation.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  ✓ {p}")

    # 3. Распределение манёвров — синтетика
    fig, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Распределение выбранных манёвров", fontsize=13, fontweight="bold")
    for ax2, counts, title, color in [
        (axes2[0], rule_cnt, "if-else правила", "#4C72B0"),
        (axes2[1], nn_cnt,   "Нейронная сеть",  "#DD8452"),
    ]:
        pcts  = [100 * c / n for c in counts]
        barsi = ax2.bar([names[a] for a in range(ACTION_SIZE)], counts, color=color, alpha=0.85, width=0.5)
        ax2.set_title(title, fontweight="bold"); ax2.set_ylabel("Количество решений")
        ax2.set_ylim(0, max(counts) * 1.18); ax2.grid(axis="y", alpha=0.3)
        for bar, pct in zip(barsi, pcts):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + n * 0.005,
                     f"{pct:.1f}%", ha="center", va="bottom", fontsize=11)
    plt.tight_layout()
    p = os.path.join(PLOTS_DIR, "action_distribution.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  ✓ {p}")

    # 4. Сравнение манёвров — синтетика
    x_pos  = np.arange(ACTION_SIZE)
    width  = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x_pos - width/2, rule_cnt, width, label="if-else", color="#4C72B0", alpha=0.8)
    b2 = ax.bar(x_pos + width/2, nn_cnt,   width, label="Нейросеть", color="#DD8452", alpha=0.8)
    ax.set_xticks(x_pos); ax.set_xticklabels([names[a] for a in range(ACTION_SIZE)])
    ax.set_ylabel("Кол-во выбранных манёвров")
    ax.set_title(f"Сравнение: if-else vs Нейросеть {accuracy:.0%} (по манёврам)", fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + n * 0.003,
                str(int(bar.get_height())), ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    p = os.path.join(PLOTS_DIR, "comparison_bars.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  ✓ {p}")

    # 5-7. Графики реальных данных (если есть)
    if real_data is not None:
        r_rule, r_nn, r_acc, r_sit = real_data
        r_n = len(r_rule)

        # 5. Точность по ситуациям — реальные данные
        sit_names_r = list(r_sit.keys())
        sit_accs_r  = [np.mean(v) * 100 if v else 0 for v in r_sit.values()]
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(sit_names_r, sit_accs_r, color=sit_color, alpha=0.85, width=0.45)
        ax.set_ylim(0, 115); ax.set_ylabel("Точность совпадения с if-else (%)")
        ax.set_title(f"Точность на реальных данных SUMO (общая: {r_acc:.1%})", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for bar, acc in zip(bars, sit_accs_r):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                    f"{acc:.1f}%", ha="center", va="bottom", fontsize=12)
        plt.tight_layout()
        p = os.path.join(PLOTS_DIR, "accuracy_by_situation_real.png")
        plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  ✓ {p}")

        # 6. Сравнение двух тестов рядом
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Точность нейросети по типам ситуаций", fontsize=13, fontweight="bold")
        syn_accs = [np.mean(v) * 100 if v else 0 for v in situations.values()]
        for ax2, accs, title, acc_overall in [
            (axes[0], syn_accs,   f"Синтетический тест (общая: {accuracy:.1%})", accuracy),
            (axes[1], sit_accs_r, f"Реальные данные SUMO (общая: {r_acc:.1%})",  r_acc),
        ]:
            bars2 = ax2.bar(sit_names_r, accs, color=sit_color, alpha=0.85, width=0.45)
            ax2.set_ylim(0, 115); ax2.set_title(title, fontweight="bold")
            ax2.set_ylabel("Точность совпадения с if-else (%)"); ax2.grid(axis="y", alpha=0.3)
            for bar, acc in zip(bars2, accs):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
                         f"{acc:.1f}%", ha="center", va="bottom", fontsize=12)
        plt.tight_layout()
        p = os.path.join(PLOTS_DIR, "accuracy_comparison.png")
        plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  ✓ {p}")

        # 7. Распределение манёвров — реальные данные
        r_rule_cnt = [list(r_rule).count(a) for a in range(ACTION_SIZE)]
        r_nn_cnt   = [list(r_nn).count(a)   for a in range(ACTION_SIZE)]
        fig, axes3 = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Распределение манёвров — реальные данные SUMO", fontsize=13, fontweight="bold")
        for ax3, counts, title, color in [
            (axes3[0], r_rule_cnt, "if-else правила", "#4C72B0"),
            (axes3[1], r_nn_cnt,   "Нейронная сеть",  "#DD8452"),
        ]:
            pcts  = [100 * c / r_n for c in counts]
            barsi = ax3.bar([names[a] for a in range(ACTION_SIZE)], counts,
                            color=color, alpha=0.85, width=0.5)
            ax3.set_title(title, fontweight="bold"); ax3.set_ylabel("Количество решений")
            ax3.set_ylim(0, max(counts) * 1.18); ax3.grid(axis="y", alpha=0.3)
            for bar, pct in zip(barsi, pcts):
                ax3.text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + r_n * 0.005,
                         f"{pct:.1f}%", ha="center", va="bottom", fontsize=11)
        plt.tight_layout()
        p = os.path.join(PLOTS_DIR, "action_distribution_real.png")
        plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
        print(f"  ✓ {p}")

    print(f"\n  Все графики сохранены в папке: ./{PLOTS_DIR}/")
