"""Интерфейс (Tkinter + Matplotlib) к нечёткой системе прогноза осадков."""
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import fuzzy_core as fc

COLORS = ["tab:blue", "tab:green", "tab:red", "tab:purple"]

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Нечёткий прогноз осадков (алгоритм Мамдани)")
        self.geometry("1280x940")
        left = ttk.Frame(self, padding=8); left.pack(side="left", fill="y")
        right = ttk.Frame(self, padding=4); right.pack(side="right", fill="both", expand=True)

        self.vars = {}
        box = ttk.LabelFrame(left, text="Входные данные", padding=8); box.pack(fill="x")
        for k in ("temperature", "humidity", "pressure"):
            lo, hi = fc.VARIABLES[k]["range"]
            ttk.Label(box, text=f"{fc.VARIABLES[k]['label']}  [{lo}…{hi}]").pack(anchor="w")
            v = tk.StringVar(); self.vars[k] = v
            e = ttk.Entry(box, textvariable=v, width=14); e.pack(anchor="w", pady=(0, 6))
            e.bind("<Return>", lambda _e: self.calc())
        ttk.Button(box, text="Рассчитать", command=self.calc).pack(fill="x", pady=2)
        ttk.Button(box, text="Очистить", command=self.clear).pack(fill="x", pady=2)

        sc = ttk.LabelFrame(left, text="Тестовые сценарии", padding=8); sc.pack(fill="x", pady=8)
        for name, vals in fc.SCENARIOS.items():
            ttk.Button(sc, text=name, command=lambda v=vals: self.load(v)).pack(fill="x", pady=1)

        res = ttk.LabelFrame(left, text="Результат", padding=8); res.pack(fill="x")
        self.lbl_num = ttk.Label(res, text="—", font=("Arial", 18, "bold")); self.lbl_num.pack(anchor="w")
        self.lbl_cat = ttk.Label(res, text="", font=("Arial", 11, "bold")); self.lbl_cat.pack(anchor="w")
        self.lbl_txt = ttk.Label(res, text="", wraplength=270, justify="left"); self.lbl_txt.pack(anchor="w", pady=4)

        rl = ttk.LabelFrame(left, text="Активации правил", padding=4); rl.pack(fill="both", expand=True, pady=6)
        self.tree = ttk.Treeview(rl, columns=("n", "w"), show="headings", height=15)
        self.tree.heading("n", text="№"); self.tree.heading("w", text="Степень")
        self.tree.column("n", width=40, anchor="center"); self.tree.column("w", width=90, anchor="center")
        self.tree.pack(fill="both", expand=True)

        self.fig = Figure(figsize=(8, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.draw(None)

    def load(self, vals):
        for k, v in vals.items():
            self.vars[k].set(str(v))
        self.calc()

    def clear(self):
        for v in self.vars.values():
            v.set("")
        self.lbl_num.config(text="—"); self.lbl_cat.config(text=""); self.lbl_txt.config(text="")
        self.tree.delete(*self.tree.get_children()); self.draw(None)

    def calc(self):
        try:
            res = fc.forecast({k: v.get() for k, v in self.vars.items()})
        except fc.InputError as e:
            messagebox.showerror("Ошибка ввода", str(e)); return
        if res["result"] is None:
            self.lbl_num.config(text="—"); self.lbl_cat.config(text="")
        else:
            self.lbl_num.config(text=f"{res['result']:.1f} %")
            self.lbl_cat.config(text=f"Категория: {res['category']}")
        self.lbl_txt.config(text=res["text"])
        self.tree.delete(*self.tree.get_children())
        for i, w in enumerate(res["strengths"], 1):
            self.tree.insert("", "end", values=(i, f"{w:.3f}"), tags=("on",) if w > 0 else ())
        self.tree.tag_configure("on", background="#d8f0d8")
        self.draw(res)

    def draw(self, res):
        self.fig.clear()
        keys = ["temperature", "humidity", "pressure", "precip"]
        axes = self.fig.subplots(2, 2).ravel()
        for ax, k in zip(axes, keys):
            lo, hi = fc.VARIABLES[k]["range"]
            x = np.linspace(lo, hi, 600)
            for c, t in zip(COLORS, fc.VARIABLES[k]["terms"]):
                ax.plot(x, fc.mf(k, t, x), color=c, label=t)
            ax.set_title(fc.VARIABLES[k]["label"], fontsize=10); ax.set_ylim(-0.02, 1.05)
            ax.grid(alpha=.3); ax.legend(fontsize=7, loc="upper right")
            if res and k != "precip":
                ax.axvline(res["inputs"][k], color="k", ls="--")
        if res:
            ax = axes[3]
            ax.fill_between(res["y"], res["agg"], color="orange", alpha=.45, label="агрегация")
            if res["result"] is not None:
                ax.axvline(res["result"], color="k", lw=2, label=f"центроид {res['result']:.1f}")
            ax.legend(fontsize=7, loc="upper right")
        self.fig.tight_layout(); self.canvas.draw_idle()

if __name__ == "__main__":
    App().mainloop()
