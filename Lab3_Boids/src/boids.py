"""Лабораторная работа №3. Вариант 1. Моделирование движения стаи птиц (Boids, 2D).

Запуск:
    python boids.py            - интерактивная анимация (Matplotlib)
    python boids.py --exp      - серия экспериментов + графики/кадры в папку results/
"""
import argparse
import os
import numpy as np

# ---------------- Параметры (легко менять) ----------------
PARAMS = dict(
    n_agents=40,        # число птиц (>= 20)
    size=100.0,         # размер среды size x size
    steps=600,          # число шагов (>= 500)
    radius=12.0,        # радиус взаимодействия (соседи)
    sep_radius=4.0,     # радиус, внутри которого включается разделение
    w_coh=0.01,         # вес центрирования
    w_ali=0.05,         # вес выравнивания
    w_sep=0.10,         # вес разделения
    v_max=2.0,          # максимальная скорость
    boundary="wrap",    # 'wrap' - циклические границы, 'reflect' - отражение
    seed=1,
)


class Flock:
    """Стая птиц: хранит позиции и скорости, выполняет шаг симуляции."""

    def __init__(self, **kw):
        p = dict(PARAMS)
        p.update(kw)
        self.p = p
        rng = np.random.default_rng(p["seed"])
        n = p["n_agents"]
        self.pos = rng.uniform(0, p["size"], (n, 2))
        ang = rng.uniform(0, 2 * np.pi, n)
        self.vel = np.column_stack([np.cos(ang), np.sin(ang)]) * rng.uniform(0.5, p["v_max"], (n, 1))
        self.t = 0

    # --- вспомогательное: вектор разности с учётом тора ---
    def _diff(self):
        d = self.pos[None, :, :] - self.pos[:, None, :]      # d[i,j] = pos[j]-pos[i]
        if self.p["boundary"] == "wrap":
            L = self.p["size"]
            d = (d + L / 2) % L - L / 2
        return d

    def step(self):
        p = self.p
        n = p["n_agents"]
        d = self._diff()
        dist = np.linalg.norm(d, axis=2)
        np.fill_diagonal(dist, np.inf)
        acc = np.zeros((n, 2))
        for i in range(n):
            nb = dist[i] < p["radius"]
            if not nb.any():
                continue
            # 1. Центрирование: к центру масс соседей
            center = d[i, nb].mean(axis=0)              # смещение к центру соседей
            a_coh = center
            # 2. Выравнивание: к средней скорости соседей
            a_ali = self.vel[nb].mean(axis=0) - self.vel[i]
            # 3. Разделение: от слишком близких соседей
            close = dist[i] < p["sep_radius"]
            a_sep = -d[i, close].sum(axis=0) if close.any() else np.zeros(2)
            acc[i] = p["w_coh"] * a_coh + p["w_ali"] * a_ali + p["w_sep"] * a_sep
        # обновление скорости с ограничением v_max
        self.vel += acc
        sp = np.linalg.norm(self.vel, axis=1, keepdims=True)
        self.vel = np.where(sp > p["v_max"], self.vel / np.maximum(sp, 1e-9) * p["v_max"], self.vel)
        self.pos += self.vel
        # границы
        L = p["size"]
        if p["boundary"] == "wrap":
            self.pos %= L
        else:
            for k in range(2):
                low, high = self.pos[:, k] < 0, self.pos[:, k] > L
                self.pos[low, k] = -self.pos[low, k]
                self.pos[high, k] = 2 * L - self.pos[high, k]
                self.vel[low | high, k] *= -1
        self.t += 1

    # --- метрики ---
    def order(self):
        """Параметр порядка: 1 - все летят в одном направлении, ~0 - хаос."""
        sp = np.linalg.norm(self.vel, axis=1)
        u = self.vel / np.maximum(sp[:, None], 1e-9)
        return float(np.linalg.norm(u.mean(axis=0)))

    def nearest_dist(self):
        d = np.linalg.norm(self._diff(), axis=2)
        np.fill_diagonal(d, np.inf)
        return d.min(axis=1)

    def mean_nn(self):
        return float(self.nearest_dist().mean())

    def collisions(self, thr=1.0):
        """Число пар птиц ближе порога thr."""
        return int((self.nearest_dist() < thr).sum() // 2 + 0)

    def groups(self):
        """Число групп (компоненты связности по радиусу взаимодействия)."""
        d = np.linalg.norm(self._diff(), axis=2)
        adj = d < self.p["radius"]
        seen, g = set(), 0
        for s in range(self.p["n_agents"]):
            if s in seen:
                continue
            g += 1
            stack = [s]
            while stack:
                u = stack.pop()
                if u in seen:
                    continue
                seen.add(u)
                stack.extend(np.where(adj[u])[0].tolist())
        return g


def run_animation(**kw):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    f = Flock(**kw)
    L = f.p["size"]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect("equal")
    q = ax.quiver(f.pos[:, 0], f.pos[:, 1], np.ones(f.p["n_agents"]), np.zeros(f.p["n_agents"]),
                  color="tab:blue", angles="xy", scale_units="xy", scale=0.25, width=0.006)
    title = ax.set_title("")

    def upd(_):
        f.step()
        u = f.vel / np.maximum(np.linalg.norm(f.vel, axis=1, keepdims=True), 1e-9)
        q.set_offsets(f.pos); q.set_UVC(u[:, 0], u[:, 1])
        title.set_text(f"Шаг {f.t}/{f.p['steps']}  порядок={f.order():.2f}  групп={f.groups()}")
        return q, title
    anim = FuncAnimation(fig, upd, frames=f.p["steps"], interval=30, blit=False, repeat=False)
    plt.show()
    return anim


def snapshot(f, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = f.p["size"]
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect("equal")
    u = f.vel / np.maximum(np.linalg.norm(f.vel, axis=1, keepdims=True), 1e-9)
    ax.quiver(f.pos[:, 0], f.pos[:, 1], u[:, 0], u[:, 1], color="tab:blue", angles="xy",
              scale_units="xy", scale=0.25, width=0.008)
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def run_experiments(outdir="results"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    # базовый прогон: кадры в начале, середине и конце
    base = Flock()
    snapshot(base, f"{outdir}/frame_000.png", "Шаг 0")
    hist = {"order": [], "nn": []}
    for s in range(1, base.p["steps"] + 1):
        base.step()
        hist["order"].append(base.order()); hist["nn"].append(base.mean_nn())
        if s in (100, 600):
            snapshot(base, f"{outdir}/frame_{s:03d}.png", f"Шаг {s}")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(hist["order"]); ax[0].set_title("Параметр порядка (базовый)"); ax[0].set_xlabel("шаг"); ax[0].grid(alpha=.3)
    ax[1].plot(hist["nn"], color="tab:red"); ax[1].set_title("Ср. расстояние до ближайшего соседа"); ax[1].set_xlabel("шаг"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{outdir}/base_metrics.png", dpi=130); plt.close(fig)

    configs = [
        ("Э1 (база)",         dict()),
        ("Э2 радиус 5",       dict(radius=5.0)),
        ("Э3 радиус 25",      dict(radius=25.0)),
        ("Э4 w_sep=0.3",      dict(w_sep=0.30)),
        ("Э5 w_coh=0.05",     dict(w_coh=0.05)),
        ("Э6 w_ali=0.01",     dict(w_ali=0.01)),
        ("Э7 w_sep=0.0",      dict(w_sep=0.0)),
        ("Э8 отражение",      dict(boundary="reflect")),
    ]
    rows = []
    for name, kw in configs:
        orders, nns, cols, grps = [], [], [], []
        for seed in range(5):                    # усреднение по 5 запускам
            f = Flock(seed=seed, **kw)
            for _ in range(f.p["steps"]):
                f.step()
            orders.append(f.order()); nns.append(f.mean_nn()); cols.append(f.collisions()); grps.append(f.groups())
        rows.append((name, kw, np.mean(orders), np.mean(nns), np.mean(cols), np.mean(grps)))
        f = Flock(seed=0, **kw)
        for _ in range(f.p["steps"]):
            f.step()
        tag = name.split()[0]
        snapshot(f, f"{outdir}/exp_{tag}.png", name)
    import json
    with open(f"{outdir}/experiments.json", "w", encoding="utf-8") as fh:
        json.dump([dict(name=r[0], params=r[1], order=r[2], nn=r[3], collisions=r[4], groups=r[5]) for r in rows],
                  fh, ensure_ascii=False, indent=1)
    print(f"{'Эксперимент':18s}{'порядок':>9s}{'ср.NN':>8s}{'коллиз.':>9s}{'групп':>7s}")
    for r in rows:
        print(f"{r[0]:18s}{r[2]:9.2f}{r[3]:8.2f}{r[4]:9.1f}{r[5]:7.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", action="store_true", help="выполнить эксперименты без окна")
    a = ap.parse_args()
    run_experiments() if a.exp else run_animation()
