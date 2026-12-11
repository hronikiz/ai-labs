"""Лабораторная работа: генетический алгоритм. Вариант 7: f(x) = 1 - |2x - 1|, x in [0, 1].

Запуск:
    python ga.py                 - интерактивный ввод параметров (Enter = значение по умолчанию)
    python ga.py --exp           - три эксперимента из задания + доп. эксперимент, логи/графики в results/
    python ga.py --pc 0.9 --pm 0.1 --n 6 --g 40 --seed 5   - один запуск с параметрами
Хромосома: L = 4 бита (фиксировано), x = b / (2^L - 1).
Селекция - рулеточная, кроссовер - одноточечный, мутация - побитовая.
"""
import argparse
import json
import os
import random

L = 4                      # длина хромосомы (фиксирована)
EPS = 1e-9                 # защита от нулевой суммы приспособленностей


def f(x):
    """Целевая функция варианта 7."""
    return 1 - abs(2 * x - 1)


def decode(bits):
    """'0110' -> (b=6, x=6/15)."""
    b = int(bits, 2)
    return b, b / (2 ** L - 1)


def fitness(bits):
    return f(decode(bits)[1])


def roulette(pop, fits, rng):
    """Рулеточная селекция: вероятность выбора пропорциональна fitness.
    f >= 0 на [0,1], поэтому сдвиг f - f_min не нужен; EPS избегает нулевой суммы."""
    w = [v + EPS for v in fits]
    r = rng.uniform(0, sum(w))
    acc = 0.0
    for i, wi in enumerate(w):
        acc += wi
        if r <= acc:
            return i
    return len(pop) - 1


def run(N=4, pc=0.8, pm=0.05, G=30, seed=None, log=None):
    """Один запуск ГА. Возвращает словарь со статистикой. log - функция записи строки (или None)."""
    rng = random.Random(seed)
    out = (lambda s="": log(s)) if log else (lambda s="": None)
    pop = ["".join(rng.choice("01") for _ in range(L)) for _ in range(N)]
    history = []                       # по поколениям: популяция, x, f, min/avg/max
    best = (None, -1.0)                # лучшая хромосома за всё время
    for g in range(1, G + 1):
        dec = [decode(c) for c in pop]
        fits = [f(x) for _, x in dec]
        mn, av, mx = min(fits), sum(fits) / N, max(fits)
        history.append(dict(gen=g, pop=pop[:], b=[b for b, _ in dec], x=[x for _, x in dec],
                            fit=fits, min=mn, avg=av, max=mx))
        for c, v in zip(pop, fits):
            if v > best[1] + 1e-12:
                best = (c, v)
        out(f"Поколение: {g}")
        out("Популяция:")
        for i, (c, (b, x), v) in enumerate(zip(pop, dec, fits), 1):
            out(f"  {i}. Хромосома: {c} | Десятичное значение: {b} | x: {x:.4f} | fitness: {v:.4f}")
        if g < G:
            new = []
            out("Селекция и кроссовер (рулетка, одноточечный кроссовер):")
            pair = 0
            while len(new) < N:
                pair += 1
                i1, i2 = roulette(pop, fits, rng), roulette(pop, fits, rng)
                p1, p2 = pop[i1], pop[i2]
                out(f"  Пара {pair}: родитель 1 - особь №{i1 + 1} ({p1}), родитель 2 - особь №{i2 + 1} ({p2})")
                if rng.random() < pc:
                    cp = rng.randint(1, L - 1)
                    c1, c2 = p1[:cp] + p2[cp:], p2[:cp] + p1[cp:]
                    out(f"    Кроссовер выполнен: да, точка кроссовера: {cp}, потомки: {c1} и {c2}")
                else:
                    c1, c2 = p1, p2
                    out(f"    Кроссовер выполнен: нет, потомки копии родителей: {c1} и {c2}")
                new.extend([c1, c2])
            new = new[:N]
            out("Мутация (каждый бит с вероятностью p_m):")
            mutated = False
            for i in range(N):
                bits = list(new[i])
                for j in range(L):
                    if rng.random() < pm:
                        old = bits[j]
                        bits[j] = "1" if old == "0" else "0"
                        out(f"  Мутация в особи №{i + 1}, бит {j + 1} изменен с {old} на {bits[j]}")
                        mutated = True
                new[i] = "".join(bits)
            if not mutated:
                out("  Мутаций не произошло")
            pop = new
        out("Статистика поколения:")
        out(f"  Максимальный fitness: {mx:.4f}")
        out(f"  Минимальный fitness: {mn:.4f}")
        out(f"  Средний fitness: {av:.4f}")
        out()
    b, x = decode(best[0])
    return dict(history=history, best_chrom=best[0], best_b=b, best_x=x, best_f=best[1])


def brute_force():
    rows = [(format(b, "04b"), b, b / (2 ** L - 1), f(b / (2 ** L - 1))) for b in range(2 ** L)]
    m = max(r[3] for r in rows)
    return rows, m, [r for r in rows if abs(r[3] - m) < 1e-12]


def first_optimum_gen(res, opt):
    for h in res["history"]:
        if h["max"] >= opt - 1e-12:
            return h["gen"]
    return None


def multi(N, pc, pm, G, runs=1000):
    """Статистика по многим запускам: доля успехов и среднее поколение первого достижения оптимума."""
    _, opt, _ = brute_force()
    ok, gens, finals = 0, [], []
    for s in range(runs):
        r = run(N, pc, pm, G, seed=10_000 + s)
        fg = first_optimum_gen(r, opt)
        if fg is not None:
            ok += 1
            gens.append(fg)
        finals.append(r["history"][-1]["avg"])
    return dict(success=ok / runs, mean_gen=(sum(gens) / len(gens) if gens else None),
                mean_final_avg=sum(finals) / runs, runs=runs)


def plot(res, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = res["history"]
    g = [x["gen"] for x in h]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(g, [x["max"] for x in h], "o-", label="максимальный", color="tab:green")
    ax.plot(g, [x["avg"] for x in h], "s--", label="средний", color="tab:blue", alpha=.7, ms=3)
    ax.plot(g, [x["min"] for x in h], "^:", label="минимальный", color="tab:red", alpha=.7, ms=3)
    ax.axhline(brute_force()[1], color="gray", ls="--", lw=1, label="оптимум (перебор)")
    ax.set_xlabel("поколение"); ax.set_ylabel("fitness f(x)"); ax.set_ylim(-0.05, 1.05)
    ax.set_title(title, fontsize=10); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def print_summary(res):
    print(f"Лучшая хромосома: {res['best_chrom']} (b={res['best_b']}), x* = {res['best_x']:.4f}, f(x*) = {res['best_f']:.4f}")


EXPERIMENTS = [
    dict(name="Эксперимент 1", N=4, pc=0.8, pm=0.05, G=30, seed=1),
    dict(name="Эксперимент 2", N=4, pc=0.4, pm=0.01, G=30, seed=1),
    dict(name="Эксперимент 3", N=4, pc=0.9, pm=0.15, G=30, seed=1),
    dict(name="Эксперимент 4 (доп.)", N=10, pc=0.8, pm=0.05, G=30, seed=1),
]


def run_experiments(outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    rows, opt, opts = brute_force()
    print("Полный перебор 16 значений:")
    for r in rows:
        print(f"  {r[0]}  b={r[1]:2d}  x={r[2]:.4f}  f={r[3]:.4f}")
    print(f"Максимум f = {opt:.4f} при {[r[0] for r in opts]}\n")
    summary = []
    for k, e in enumerate(EXPERIMENTS, 1):
        lines = []
        res = run(e["N"], e["pc"], e["pm"], e["G"], e["seed"], log=lines.append)
        with open(f"{outdir}/log_exp{k}.txt", "w", encoding="utf-8") as fh:
            fh.write(f"{e['name']}: N={e['N']}, L={L}, p_c={e['pc']}, p_m={e['pm']}, G={e['G']}, seed={e['seed']}\n\n")
            fh.write("\n".join(lines))
        plot(res, f"{outdir}/plot_exp{k}.png", f"{e['name']}: N={e['N']}, p_c={e['pc']}, p_m={e['pm']}")
        st = multi(e["N"], e["pc"], e["pm"], e["G"])
        summary.append(dict(exp=e, history=res["history"], best_chrom=res["best_chrom"], best_x=res["best_x"],
                            best_f=res["best_f"], first_opt=first_optimum_gen(res, opt), multi=st))
        print(e["name"], end=": "); print_summary(res)
        print(f"   первое достижение оптимума: поколение {first_optimum_gen(res, opt)}; "
              f"по {st['runs']} запускам: успех {st['success']:.1%}, ср. поколение {st['mean_gen']}, ср. fitness в конце {st['mean_final_avg']:.3f}")
    json.dump(dict(brute=rows, opt=opt, summary=summary), open(f"{outdir}/experiments.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


def ask(prompt, default, cast, check):
    while True:
        s = input(f"{prompt} [{default}]: ").strip()
        try:
            v = cast(s) if s else default
            if check(v):
                return v
        except ValueError:
            pass
        print("  Некорректное значение, повторите ввод.")


def interactive():
    N = ask("Размер популяции N (2..20)", 4, int, lambda v: 2 <= v <= 20)
    pc = ask("Вероятность кроссовера p_c (0..1)", 0.8, float, lambda v: 0 <= v <= 1)
    pm = ask("Вероятность мутации p_m (0..1)", 0.05, float, lambda v: 0 <= v <= 1)
    G = ask("Число поколений G (>= 30)", 30, int, lambda v: v >= 30)
    seed = ask("Seed (целое)", 1, int, lambda v: True)
    return N, pc, pm, G, seed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", action="store_true")
    ap.add_argument("--n", type=int); ap.add_argument("--pc", type=float); ap.add_argument("--pm", type=float)
    ap.add_argument("--g", type=int, default=30); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.exp:
        run_experiments()
    else:
        if a.n is None or a.pc is None or a.pm is None:
            N, pc, pm, G, seed = interactive()
        else:
            N, pc, pm, G, seed = a.n, a.pc, a.pm, a.g, a.seed
        res = run(N, pc, pm, G, seed, log=print)
        print_summary(res)
        os.makedirs("results", exist_ok=True)
        plot(res, "results/plot_single.png", f"N={N}, p_c={pc}, p_m={pm}")
