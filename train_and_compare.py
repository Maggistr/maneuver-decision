"""
=======================================================================
  train_and_compare.py — Главный запускаемый файл
=======================================================================
  Запуск:
      python train_and_compare.py --dataset maneuver_dataset_sumo.csv
      python train_and_compare.py --dataset maneuver_dataset_sumo.csv --epochs 200
      python train_and_compare.py  # только синтетика (без SUMO)

  Параметры:
      --dataset    путь к CSV (если не указан — генерируется синтетика)
      --epochs     кол-во эпох обучения (по умолч. 60)
      --samples    кол-во примеров в синтетике (по умолч. 20000)
      --test       кол-во тестовых сценариев (по умолч. 2000)
      --no-plots   не сохранять графики

  Структура проекта:
      model.py            — нейросеть MLP (архитектура + обучение)
      data.py             — if-else контроллер + загрузка датасета
      evaluate.py         — сравнение, таблицы, графики
      train_and_compare.py— этот файл (точка входа)
      collect_sumo_data.py— сбор данных из симулятора SUMO
=======================================================================
"""

import os
import random
import argparse
import numpy as np

from model    import MLP
from data     import generate_dataset, DATASET_PATH
from evaluate import train, compare, compare_on_dataset
from evaluate import print_table, save_results_csv, save_plots, RESULTS_PATH, PLOTS_DIR


def main():
    parser = argparse.ArgumentParser(
        description="Сравнение нейросети и if-else для выбора манёвра",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Пример: python train_and_compare.py --dataset maneuver_dataset_sumo.csv --epochs 200"
    )
    parser.add_argument("--dataset",  default=None,
                        help="Путь к готовому CSV (если не указан — генерируется синтетика)")
    parser.add_argument("--epochs",   type=int, default=60,
                        help="Кол-во эпох обучения (по умолч. 60)")
    parser.add_argument("--samples",  type=int, default=20000,
                        help="Кол-во примеров в синтетике (по умолч. 20000)")
    parser.add_argument("--test",     type=int, default=2000,
                        help="Кол-во тестовых сценариев (по умолч. 2000)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Не сохранять графики")
    args = parser.parse_args()

    np.random.seed(0)
    random.seed(0)

    # ── Шаг 1: датасет ───────────────────────
    if args.dataset and os.path.exists(args.dataset):
        dataset_path = args.dataset
        print(f"\n[INFO] Используется готовый датасет: {dataset_path}")
    else:
        dataset_path = DATASET_PATH
        generate_dataset(args.samples, dataset_path)

    # ── Шаг 2: обучение ──────────────────────
    model = MLP(seed=42)
    hist  = train(model, dataset_path, args.epochs)

    # ── Шаг 3: сравнение (синтетика) ─────────
    rule_actions, nn_actions, accuracy, situations = compare(model, args.test)

    # ── Шаг 4: сравнение (реальные данные) ───
    real_data = None
    if args.dataset and os.path.exists(args.dataset):
        real_data = compare_on_dataset(model, args.dataset)

    # ── Шаг 5: таблица и CSV ─────────────────
    print_table(rule_actions, nn_actions, accuracy, hist)
    save_results_csv(rule_actions, nn_actions, accuracy, hist)

    # ── Шаг 6: графики ───────────────────────
    if not args.no_plots:
        print(f"\n{'='*52}")
        print("  ШАГ 4: СОХРАНЕНИЕ ГРАФИКОВ")
        print(f"{'='*52}")
        save_plots(rule_actions, nn_actions, accuracy, situations, hist, real_data)

    print(f"\n{'='*52}")
    print("  ГОТОВО!")
    print(f"  Файлы результатов:")
    print(f"    {dataset_path}  — датасет")
    print(f"    policy_model.npz      — веса нейросети")
    print(f"    {RESULTS_PATH} — таблица итогов")
    print(f"    {PLOTS_DIR}/          — 7 графиков PNG")
    print(f"{'='*52}\n")


if __name__ == "__main__":
    main()


