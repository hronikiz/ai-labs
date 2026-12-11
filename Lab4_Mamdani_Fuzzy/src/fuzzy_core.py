"""Нечёткая система Мамдани: прогноз вероятности осадков (ЛР4, вариант 1).
Реализовано вручную на NumPy: фаззификация -> правила IF-THEN (min для AND, max для OR)
-> импликация (отсечение min) -> агрегация (max) -> дефаззификация (центроид)."""
import numpy as np

# ---------- функции принадлежности ----------
def trimf(x, a, b, c):
    x = np.asarray(x, float)
    left = (x - a) / (b - a) if b != a else (x >= b).astype(float)
    right = (c - x) / (c - b) if c != b else (x <= b).astype(float)
    return np.clip(np.minimum(left, right), 0, 1)

def trapmf(x, a, b, c, d):
    x = np.asarray(x, float)
    left = (x - a) / (b - a) if b != a else (x >= b).astype(float)
    right = (d - x) / (d - c) if d != c else (x <= c).astype(float)
    return np.clip(np.minimum(np.minimum(left, 1), right), 0, 1)

# ---------- лингвистические переменные ----------
VARIABLES = {
    "temperature": dict(label="Температура, °C", range=(-20, 40), terms={
        "низкая":   ("trap", (-20, -20, 0, 12)),
        "умеренная": ("tri", (5, 15, 25)),
        "высокая":  ("trap", (18, 28, 40, 40)),
    }),
    "humidity": dict(label="Влажность, %", range=(0, 100), terms={
        "низкая":  ("trap", (0, 0, 20, 45)),
        "средняя": ("tri", (30, 50, 70)),
        "высокая": ("trap", (55, 80, 100, 100)),
    }),
    "pressure": dict(label="Давление, гПа", range=(960, 1060), terms={
        "низкое":  ("trap", (960, 960, 985, 1005)),
        "среднее": ("tri", (995, 1013, 1030)),
        "высокое": ("trap", (1020, 1040, 1060, 1060)),
    }),
    "precip": dict(label="Вероятность осадков, %", range=(0, 100), terms={
        "низкая":  ("trap", (0, 0, 15, 40)),
        "средняя": ("tri", (25, 50, 75)),
        "высокая": ("trap", (60, 85, 100, 100)),
    }),
}

def mf(var, term, x):
    kind, p = VARIABLES[var]["terms"][term]
    return trimf(x, *p) if kind == "tri" else trapmf(x, *p)

# ---------- база правил ----------
# условие: список (переменная, терм); связка 'and' / 'or'; вывод: терм выходной переменной
RULES = [
    # 1-9: правила из задания
    dict(if_=[("temperature", "низкая"), ("humidity", "высокая")], op="and", then="высокая"),
    dict(if_=[("temperature", "умеренная"), ("humidity", "высокая")], op="and", then="высокая"),
    dict(if_=[("temperature", "высокая"), ("pressure", "высокое")], op="and", then="низкая"),
    dict(if_=[("temperature", "высокая"), ("humidity", "низкая")], op="and", then="низкая"),
    dict(if_=[("pressure", "низкое"), ("humidity", "высокая")], op="and", then="высокая"),
    dict(if_=[("pressure", "среднее"), ("humidity", "средняя")], op="and", then="средняя"),
    dict(if_=[("temperature", "низкая"), ("pressure", "низкое")], op="and", then="высокая"),
    dict(if_=[("temperature", "умеренная"), ("pressure", "высокое")], op="and", then="низкая"),
    dict(if_=[("temperature", "высокая"), ("humidity", "средняя")], op="and", then="средняя"),
    # 10-14: дополнительные правила для покрытия пространства входов
    dict(if_=[("humidity", "низкая")], op="and", then="низкая"),
    dict(if_=[("temperature", "умеренная"), ("humidity", "средняя")], op="and", then="средняя"),
    dict(if_=[("humidity", "высокая"), ("pressure", "среднее")], op="and", then="высокая"),
    dict(if_=[("humidity", "средняя")], op="and", then="средняя"),
    dict(if_=[("humidity", "высокая"), ("pressure", "высокое")], op="and", then="средняя"),
]

def rule_text(i):
    r = RULES[i]
    sep = " И " if r["op"] == "and" else " ИЛИ "
    cond = sep.join(f"{VARIABLES[v]['label'].split(',')[0].lower()} {t}" for v, t in r["if_"])
    return f"Если {cond}, то вероятность осадков {r['then']}"

# ---------- ввод и проверка ----------
class InputError(ValueError):
    pass

def validate(raw):
    """raw: dict name -> строка/число. Возвращает dict float или бросает InputError."""
    names = {"temperature": "температура", "humidity": "влажность", "pressure": "давление"}
    out = {}
    for k, nm in names.items():
        v = raw.get(k)
        if v is None or str(v).strip() == "":
            raise InputError(f"Не заполнено поле «{nm}».")
        try:
            val = float(str(v).replace(",", "."))
        except ValueError:
            raise InputError(f"Поле «{nm}» должно быть числом, получено: «{v}».")
        if not np.isfinite(val):
            raise InputError(f"Поле «{nm}» содержит недопустимое значение.")
        lo, hi = VARIABLES[k]["range"]
        if not lo <= val <= hi:
            raise InputError(f"Значение «{nm}» должно быть в диапазоне [{lo}; {hi}], введено {val:g}.")
        out[k] = val
    return out

# ---------- вывод Мамдани ----------
def fuzzify(inputs):
    return {v: {t: float(mf(v, t, inputs[v])) for t in VARIABLES[v]["terms"]}
            for v in ("temperature", "humidity", "pressure")}

def infer(inputs, n=1001):
    """Возвращает словарь с результатами всех этапов."""
    mu = fuzzify(inputs)
    lo, hi = VARIABLES["precip"]["range"]
    y = np.linspace(lo, hi, n)
    out_mf = {t: mf("precip", t, y) for t in VARIABLES["precip"]["terms"]}
    strengths = []
    agg = np.zeros_like(y)
    for r in RULES:
        degs = [mu[v][t] for v, t in r["if_"]]
        w = min(degs) if r["op"] == "and" else max(degs)         # AND = min, OR = max
        strengths.append(w)
        agg = np.maximum(agg, np.minimum(w, out_mf[r["then"]]))  # импликация min, агрегация max
    area = np.trapz(agg, y) if hasattr(np, "trapz") else np.trapezoid(agg, y)
    if area < 1e-9:
        return dict(mu=mu, strengths=strengths, y=y, agg=agg, out_mf=out_mf, result=None)
    result = float(np.trapz(agg * y, y) / area) if hasattr(np, "trapz") else float(np.trapezoid(agg * y, y) / area)
    return dict(mu=mu, strengths=strengths, y=y, agg=agg, out_mf=out_mf, result=result)

def category(p):
    if p < 33:
        return "низкая", "Осадки маловероятны. Зонт не нужен."
    if p < 66:
        return "средняя", "Возможны кратковременные осадки. Зонт лучше взять с собой."
    return "высокая", "Осадки весьма вероятны. Возьмите зонт и дождевик."

def forecast(raw):
    inp = validate(raw)
    res = infer(inp)
    res["inputs"] = inp
    if res["result"] is None:
        res["category"], res["text"] = None, "Ни одно правило не сработало — прогноз для этих значений невозможен."
    else:
        res["category"], res["text"] = category(res["result"])
    return res

SCENARIOS = {
    "1. Холодно, влажно, низкое давление": dict(temperature=2, humidity=90, pressure=980),
    "2. Жарко, сухо, высокое давление":    dict(temperature=32, humidity=25, pressure=1035),
    "3. Умеренно, влажность и давление средние": dict(temperature=15, humidity=50, pressure=1013),
    "4. Пограничный случай":               dict(temperature=22, humidity=65, pressure=1000),
}
