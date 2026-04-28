"""
=======================================================================
  model.py — Нейронная сеть MLP на NumPy
=======================================================================
  Содержит:
    - Математические функции: relu, softmax, one_hot
    - Класс MLP: инициализация, forward pass, backprop, SGD, save/load
=======================================================================
"""

import numpy as np

# ─────────────────────────────────────────────
#  КОНСТАНТЫ АРХИТЕКТУРЫ
# ─────────────────────────────────────────────
ACTION_SIZE = 3    # 0 = держать полосу, 1 = полоса 0, 2 = полоса 1
STATE_SIZE  = 6    # speed_fast, lane_fast, gap_lane0, speed_lane0, gap_lane1, speed_lane1
HIDDEN1     = 64
HIDDEN2     = 64
LR          = 0.005
BATCH_SIZE  = 64

# ─────────────────────────────────────────────
#  МАТЕМАТИЧЕСКИЕ ФУНКЦИИ
# ─────────────────────────────────────────────
def relu(x):
    """Функция активации ReLU: max(0, x)."""
    return np.maximum(0.0, x)

def relu_d(x):
    """Производная ReLU для backprop."""
    return (x > 0).astype(np.float32)

def softmax(z):
    """Softmax — превращает логиты в вероятности."""
    z = z - z.max()
    e = np.exp(z)
    return e / (e.sum() + 1e-12)

def one_hot(i, n):
    """One-hot вектор размера n с единицей в позиции i."""
    v = np.zeros(n, dtype=np.float32)
    v[int(i)] = 1.0
    return v


# ─────────────────────────────────────────────
#  НЕЙРОСЕТЬ (MLP на NumPy)
# ─────────────────────────────────────────────
class MLP:
    """
    Многослойный персептрон: 6 → 64 → 64 → 3.

    Архитектура:
        Вход:       6 нейронов (признаки состояния дороги)
        Скрытый 1:  64 нейрона + ReLU
        Скрытый 2:  64 нейрона + ReLU
        Выход:      3 нейрона  (логиты манёвров)

    Обучение:
        - SGD с mini-batch (batch_size=64)
        - Cross-Entropy Loss
        - Gradient clipping (норма > 5.0)
        - Z-score нормализация входов
    """

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)

        def W(a, b):
            # He initialization — оптимально для ReLU
            return rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32)

        self.W1 = W(STATE_SIZE, HIDDEN1);  self.b1 = np.zeros(HIDDEN1,      np.float32)
        self.W2 = W(HIDDEN1,   HIDDEN2);   self.b2 = np.zeros(HIDDEN2,      np.float32)
        self.W3 = W(HIDDEN2,   ACTION_SIZE); self.b3 = np.zeros(ACTION_SIZE, np.float32)

        # Параметры Z-score нормализации (вычисляются по train-выборке)
        self.mu  = np.zeros(STATE_SIZE, np.float32)
        self.sig = np.ones(STATE_SIZE,  np.float32)

    # ── Нормализация ──────────────────────────
    def fit_scaler(self, X: np.ndarray):
        """Вычисляет среднее и std по обучающей выборке."""
        self.mu  = X.mean(0).astype(np.float32)
        self.sig = X.std(0).astype(np.float32)
        self.sig[self.sig < 1e-6] = 1.0  # защита от деления на 0

    def _scale(self, x: np.ndarray) -> np.ndarray:
        """Применяет Z-score нормализацию."""
        return (x - self.mu) / (self.sig + 1e-8)

    # ── Прямой проход ─────────────────────────
    def forward(self, x: np.ndarray):
        """
        Прямой проход через все слои.
        Возвращает (логиты, кэш промежуточных значений для backprop).
        """
        x  = self._scale(x)
        z1 = x  @ self.W1 + self.b1;  a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2;  a2 = relu(z2)
        lg = a2 @ self.W3 + self.b3
        return lg, (x, z1, a1, z2, a2)

    def predict(self, x: np.ndarray) -> int:
        """Предсказывает класс (0/1/2) для одного примера."""
        lg, _ = self.forward(x)
        return int(np.argmax(softmax(lg)))

    # ── Обучение (одна эпоха SGD) ─────────────
    def train_epoch(self, X: np.ndarray, y: np.ndarray,
                    lr: float = LR, bs: int = BATCH_SIZE):
        """
        Одна эпоха обучения: SGD с mini-batch и gradient clipping.
        Возвращает (средний loss, точность на train).
        """
        idx = np.random.permutation(len(X))
        X, y = X[idx], y[idx]
        total_loss, correct = 0.0, 0

        for s in range(0, len(X), bs):
            xb, yb = X[s:s + bs], y[s:s + bs]
            if not len(xb):
                continue

            # Накапливаем градиенты по батчу
            dW1 = np.zeros_like(self.W1); db1 = np.zeros_like(self.b1)
            dW2 = np.zeros_like(self.W2); db2 = np.zeros_like(self.b2)
            dW3 = np.zeros_like(self.W3); db3 = np.zeros_like(self.b3)

            for x, t in zip(xb, yb):
                lg, (x0, z1, a1, z2, a2) = self.forward(x)
                p  = softmax(lg)
                tv = one_hot(t, ACTION_SIZE)

                # Cross-Entropy Loss
                total_loss += -np.sum(tv * np.log(p + 1e-12))
                correct    += int(np.argmax(p) == int(t))

                # Backpropagation (цепное правило)
                dL = p - tv                              # градиент по выходу
                dW3 += np.outer(a2, dL);  db3 += dL
                da2  = self.W3 @ dL
                dz2  = da2 * relu_d(z2)
                dW2 += np.outer(a1, dz2); db2 += dz2
                da1  = self.W2 @ dz2
                dz1  = da1 * relu_d(z1)
                dW1 += np.outer(x0, dz1); db1 += dz1

            # Нормируем на размер батча
            n  = float(len(xb))
            gs = [dW1/n, db1/n, dW2/n, db2/n, dW3/n, db3/n]

            # Gradient clipping — защита от взрыва градиентов
            norm = np.sqrt(sum((g * g).sum() for g in gs))
            if norm > 5.0:
                gs = [g * 5 / (norm + 1e-12) for g in gs]

            # Обновление весов (SGD)
            self.W1 -= lr * gs[0]; self.b1 -= lr * gs[1]
            self.W2 -= lr * gs[2]; self.b2 -= lr * gs[3]
            self.W3 -= lr * gs[4]; self.b3 -= lr * gs[5]

        n_total = max(1, len(X))
        return total_loss / n_total, correct / n_total

    # ── Сохранение / загрузка ─────────────────
    def save(self, path: str):
        """Сохраняет все веса и параметры нормализации в .npz файл."""
        np.savez(path,
                 W1=self.W1, b1=self.b1,
                 W2=self.W2, b2=self.b2,
                 W3=self.W3, b3=self.b3,
                 mu=self.mu, sig=self.sig)

    def load(self, path: str):
        """Загружает веса из .npz файла."""
        d = np.load(path)
        self.W1, self.b1 = d["W1"], d["b1"]
        self.W2, self.b2 = d["W2"], d["b2"]
        self.W3, self.b3 = d["W3"], d["b3"]
        self.mu, self.sig = d["mu"], d["sig"]
