"""Лабораторная работа №6. Вариант 11. Распознаватель языка L(G) = { x^n y^n, n >= 1 }.

Грамматика G = (VN, VT, P, S):  VN = {S}, VT = {x, y}, S - начальный символ
    P = { 1. S -> xSy
          2. S -> xy }

Метод рекурсивного спуска: нетерминалу S соответствует функция parse_S.
Запуск:  python grammar.py            - ввод цепочек с клавиатуры (пустой ввод = пустая цепочка)
         python grammar.py --tests    - встроенные тесты
"""
import sys

VT = {"x", "y"}


class Parser:
    def __init__(self, text):
        self.s = text
        self.pos = 0
        self.depth = 0            # число применений правила 1 (для вывода)

    def peek(self):
        return self.s[self.pos] if self.pos < len(self.s) else None

    def expect(self, ch):
        """Терминал: сравнить текущий символ с ожидаемым и сдвинуться."""
        if self.peek() != ch:
            return False
        self.pos += 1
        return True

    def parse_S(self):
        """S -> x S y | x y.  Оба правила начинаются с 'x', поэтому после него смотрим на
        следующий символ: 'x' - выбираем правило 1 (рекурсия), 'y' - правило 2."""
        if not self.expect("x"):
            return False
        if self.peek() == "x":                 # правило 1: S -> x S y
            self.depth += 1
            if not self.parse_S():
                return False
            return self.expect("y")
        return self.expect("y")                # правило 2: S -> x y


def recognize(text):
    """Возвращает (принадлежит ли цепочка, пояснение)."""
    if text == "":
        return False, "пустая цепочка: в языке n >= 1, поэтому ε не принадлежит L(G)"
    bad = sorted({c for c in text if c not in VT})
    if bad:
        return False, "недопустимые символы (не из VT = {x, y}): " + ", ".join(repr(c) for c in bad)
    p = Parser(text)
    ok = p.parse_S() and p.pos == len(text)    # вся цепочка должна быть разобрана
    if ok:
        return True, "вывод: " + derivation(p.depth + 1)
    return False, "цепочка не соответствует правилам грамматики"


def derivation(n):
    """Вывод слова x^n y^n: S => xSy => xxSyy => ... => x^n y^n."""
    steps = ["S"]
    for k in range(1, n):
        steps.append("x" * k + "S" + "y" * k)
    steps.append("x" * n + "y" * n)
    return " => ".join(steps)


def report(text):
    ok, why = recognize(text)
    print(f"Цепочка '{text}': " + ("Цепочка принадлежит языку" if ok else "Цепочка не принадлежит языку"))
    print("   " + why)
    return ok


TESTS = [("xy", True), ("xxyy", True), ("xxxyyy", True), ("xxxxxxyyyyyy", True),
         ("xxy", False), ("xyy", False), ("yx", False), ("xyxy", False),
         ("", False), ("xxzyy", False), ("xxyyy", False), ("x", False)]

if __name__ == "__main__":
    if "--tests" in sys.argv:
        good = 0
        for t, exp in TESTS:
            good += report(t) == exp
        print(f"\nПройдено тестов: {good} из {len(TESTS)}")
    else:
        print("Введите цепочку из символов x и y (Ctrl+D / Ctrl+C для выхода).")
        while True:
            try:
                report(input("> "))
            except (EOFError, KeyboardInterrupt):
                break
