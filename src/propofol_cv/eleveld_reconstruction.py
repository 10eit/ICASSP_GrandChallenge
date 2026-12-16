"""Published PyTCI Eleveld parameters for reconstructing 1-Hz DOSE-I four-compartment PK states.

Reference equations and open-source implementation:
  Eleveld et al. (2018), British Journal of Anaesthesia 120(5):942-959.
  https://github.com/JMathiszig-Lee/PyTCI/blob/master/PyTCI/models/propofol.py
"""
from __future__ import annotations

import math
import numpy as np


def parameters(age: float, weight: float, height: float, sex: str):
    def ffm(a, w, h, male):
        bmi = round(w / (h / 100) ** 2, 1)
        lbm = round(9270 * w / ((6680 + 216 * bmi) if male else (8780 + 244 * bmi)), 1)
        maturity = (0.88 + 0.12 / (1 + (a / 13.4) ** -12.7)) if male else (1.11 - 0.11 / (1 + (a / 7.1) ** -1.1))
        return lbm * maturity

    def sig(x, c, p):
        return x**p / (x**p + c**p)

    pma, ref = age * 52 + 40, 35 * 52 + 40
    qm = sig(pma, 68.3, 1) / sig(ref, 68.3, 1)
    v1 = 6.28 * sig(weight, 33.6, 1) / sig(70, 33.6, 1)
    v2 = 25.5 * (weight / 70) * math.exp(-0.0156 * (age - 35))
    v3 = 273 * ffm(age, weight, height, sex == "male") / ffm(35, 70, 170, True)
    q1 = (1.79 if sex == "male" else 2.10) * (weight / 70) ** 0.75 * sig(pma, 42.3, 9.06) / sig(ref, 42.3, 9.06)
    q2 = 1.75 * (v2 / 25.5) ** 0.75 * (1 + 1.30 * (1 - qm))
    q3 = 1.11 * (v3 / 273) ** 0.75 * qm
    rates = np.array([q1 / v1, q2 / v1, q3 / v1, q2 / v2, q3 / v3, 0.146 * (weight / 70) ** -0.25]) / 60.0
    k10, k12, k13, k21, k31, ke = rates
    transition = np.array(
        [
            [1 - k10 - k12 - k13, k21, k31, 0.0],
            [k12, 1 - k21, 0.0, 0.0],
            [k13, 0.0, 1 - k31, 0.0],
            [ke, 0.0, 0.0, 1 - ke],
        ]
    )
    return v1, transition, rates
