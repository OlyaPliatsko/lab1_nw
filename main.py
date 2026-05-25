import numpy as np
import matplotlib.pyplot as plt


R = 2
S = 2
LOW, HIGH = -4, 4

np.random.seed(42)

def hardlim(x):
    return (x >= 0).astype(int)

def forward(W, b, p):
    p = np.asarray(p)
    if p.ndim == 1:
        p = p.reshape(R, 1)
    return hardlim(W @ p + b)

def init_uniform():
    W = np.random.uniform(-1, 1, (S, R))
    b = np.random.uniform(-1, 1, (S, 1))
    return W, b

def init_normal():
    W = np.random.normal(0, 1, (S, R))
    b = np.random.normal(0, 1, (S, 1))
    return W, b

test_points = np.array([
    [-4, -4],
    [-4,  4],
    [ 0,  0],
    [ 3, -1],
    [ 4,  4],
], dtype=float)

# ---------- НОВЕ: красивий друк рівнянь меж ----------
def print_equations(W, b, decimals=3):
    print("\nРівняння меж (для кожного нейрона):")
    for i in range(S):
        w1, w2 = W[i, 0], W[i, 1]
        bi = b[i, 0]

        # загальний вигляд
        print(
            f"  Нейрон {i+1}: "
            f"{w1:+.{decimals}f}*p1 {w2:+.{decimals}f}*p2 {bi:+.{decimals}f} = 0"
        )

        # додатково: або y = kx + m, або вертикальна x = const
        if abs(w2) < 1e-10:
            if abs(w1) > 1e-10:
                x0 = -bi / w1
                print(f"           (вертикальна): p1 = {x0:.{decimals}f}")
            else:
                print("           (межа не визначена: w1≈0 і w2≈0)")
        else:
            k = -w1 / w2
            m = -bi / w2
            print(f"           (у вигляді): p2 = {k:.{decimals}f}*p1 {m:+.{decimals}f}")

def print_test(W, b):
    print("W =")
    print(W)
    print("b =")
    print(b)

    # ---------- НОВЕ: друк рівнянь ----------
    print_equations(W, b)

    print("\nТест (5 векторів):")
    for p in test_points:
        a = forward(W, b, p).flatten()
        print(f"p = {p}  ->  a = {a}")

def plot_field_stat_style(W, b, title, dots_n=6000):
    # 1) Випадкові точки (як в матстаті / Монте-Карло)
    P = np.random.uniform(LOW, HIGH, size=(2, dots_n))   # (2, N)
    A = forward(W, b, P)                                 # (2, N)
    classes = (A[0] * 2 + A[1])                           # (N,) 0..3

    plt.figure(figsize=(7, 7))

    # 2) Малюємо "хмару" точок
    plt.scatter(
        P[0], P[1],
        c=classes,
        s=10,             # розмір крапочок (можеш 5..15)
        alpha=0.45,       # прозорість
        marker=".",       # саме крапки
        vmin=0, vmax=3
    )

    # 3) Межі нейронів (лінії)
    xs = np.linspace(LOW, HIGH, 400)
    for i in range(S):
        w1, w2 = W[i, 0], W[i, 1]
        bi = b[i, 0]

        if abs(w2) < 1e-10:
            if abs(w1) > 1e-10:
                x_vert = -bi / w1
                plt.axvline(x_vert, linestyle="--", label=f"межа нейрона {i+1}")
        else:
            ys = (-w1 * xs - bi) / w2
            plt.plot(xs, ys, linestyle="--", label=f"межа нейрона {i+1}")

    # 4) Тестові точки (щоб їх було видно поверх хмари)
    for p in test_points:
        a = forward(W, b, p).flatten()
        plt.scatter(p[0], p[1], s=90, edgecolors="black", linewidths=1.2)
        plt.text(p[0] + 0.08, p[1] + 0.08, f"{a.tolist()}")

    plt.xlim(LOW, HIGH)
    plt.ylim(LOW, HIGH)
    plt.axhline(0, color="black", linewidth=1)
    plt.axvline(0, color="black", linewidth=1)
    plt.grid(True, linestyle="--")
    plt.xlabel("p1")
    plt.ylabel("p2")
    plt.title(title + f" (dots_n={dots_n})")
    plt.legend()
    plt.show()

# Основний запуск
W, b = init_uniform()
print(" Основний запуск ")
print_test(W, b)
plot_field_stat_style(W, b, "Варіант 8: статистичний вигляд (uniform)", dots_n=8000)

# Перестановка (інша ініціалізація)
W2, b2 = init_normal()
print("\n Перестановка ")
print_test(W2, b2)
plot_field_stat_style(W2, b2, "Варіант 8: статистичний вигляд (normal)", dots_n=8000)