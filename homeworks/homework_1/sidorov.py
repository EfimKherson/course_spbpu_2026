#!/usr/bin/env python3
"""
Расчёт распределения давления в нагнетательной скважине.

Входной JSON (по умолчанию input.json):
{
    "gamma_water": 0.9974,
    "md_vdp": 2764.05,
    "d_tub": 0.0659,
    "angle": 80.48,
    "roughness": 0.000309,
    "p_wh": 136.06,
    "t_wh": 26.10,
    "temp_grad": 2.28
}

Принятые единицы входных данных:
- gamma_water: относительная плотность;
- md_vdp: м;
- d_tub, roughness: м;
- angle: градусы к горизонтали (как в расчётной заготовке);
- p_wh: бар;
- t_wh: °C;
- temp_grad: °C на 100 м.

Выходной output.json содержит q_liq (м3/сут) и p_wf (бар).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


SECONDS_PER_DAY = 86400.0
PA_PER_BAR = 100000.0
GRAVITY = 9.81


def calc_ws(gamma_wat: float) -> float:
    """Оценка массовой доли солей по относительной плотности воды."""
    rho = gamma_wat * 1000.0
    if rho <= 992.0:
        return 0.0

    discriminant = 3838.77 * rho - 2.009 * rho**2
    if discriminant < 0:
        raise ValueError("Невозможно определить солесодержание: отрицательный подкоренной аргумент.")

    ws = (1.36545 * rho - math.sqrt(discriminant)) / rho
    return max(ws, 0.0)


def calc_rho_w(ws: float, temperature_k: float) -> float:
    """Плотность воды, кг/м3, по температуре и солесодержанию."""
    temperature_c = temperature_k - 273.15
    correction = 1.0 + temperature_c * 1e-4 * (
        0.269 * temperature_c**0.637 - 0.8
    )
    if correction <= 0:
        raise ValueError("Некорректная температурная поправка для плотности воды.")

    rho_standard = 1000.0 / (1.0009 - 0.7114 * ws + 0.2605 * ws**2)
    return rho_standard / correction


def calc_mu_w(ws: float, temperature_k: float, pressure_pa: float) -> float:
    """Динамическая вязкость воды, сП (корреляция Matthews & Russel)."""
    a = (
        109.574
        - 0.840564 * 1000.0 * ws
        + 3.13314 * 1000.0 * ws**2
        + 8.72213 * 1000.0 * ws**3
    )
    b = (
        1.12166
        - 2.63951 * ws
        + 6.79461 * ws**2
        + 54.7119 * ws**3
        - 155.586 * ws**4
    )

    temperature_f = 1.8 * (temperature_k - 273.15) + 32.0
    if temperature_f <= 0:
        raise ValueError("Температура вне диапазона корреляции вязкости.")

    pressure_mpa = pressure_pa * 1e-6
    viscosity = (
        a
        * (1.8 * temperature_k - 460.0) ** (-b)
        * (
            0.9994
            + 0.0058 * pressure_mpa
            + 0.6534e-4 * pressure_mpa**2
        )
    )
    return viscosity


def calc_n_re(rho_w: float, q_ms: float, mu_w_cp: float, d_tub: float) -> float:
    """Число Рейнольдса; вязкость на входе в сП."""
    if q_ms == 0:
        return 0.0
    velocity = q_ms / (math.pi * d_tub**2 / 4.0)
    mu_pa_s = mu_w_cp * 1e-3
    return rho_w * velocity * d_tub / mu_pa_s


def calc_ff_churchill(n_re: float, roughness: float, d_tub: float) -> float:
    """Коэффициент трения Дарси по корреляции Черчилля."""
    if n_re <= 0:
        return 0.0

    a = (
        -2.457
        * math.log((7.0 / n_re) ** 0.9 + 0.27 * roughness / d_tub)
    ) ** 16
    b = (37530.0 / n_re) ** 16
    return 8.0 * ((8.0 / n_re) ** 12 + 1.0 / (a + b) ** 1.5) ** (1.0 / 12.0)


def pressure_gradient(
    pressure_pa: float,
    temperature_k: float,
    q_ms: float,
    params: dict,
    ws: float,
) -> float:
    """dP/dL, Па/м. Гравитационная составляющая минус потери на трение."""
    rho = calc_rho_w(ws, temperature_k)
    if q_ms == 0:
        friction_gradient = 0.0
    else:
        mu = calc_mu_w(ws, temperature_k, pressure_pa)
        reynolds = calc_n_re(rho, q_ms, mu, params["d_tub"])
        friction_factor = calc_ff_churchill(
            reynolds, params["roughness"], params["d_tub"]
        )
        friction_gradient = (
            friction_factor * rho * q_ms**2 / params["d_tub"]**5
        )

    angle_rad = math.radians(params["angle"])
    gravity_gradient = rho * GRAVITY * math.sin(angle_rad)

    # Коэффициент 0.815 взят из предоставленной расчётной заготовки.
    return gravity_gradient - 0.815 * friction_gradient


def calc_p_wf(q_liq_m3_day: float, params: dict) -> float:
    """Забойное давление, бар."""
    q_ms = q_liq_m3_day / SECONDS_PER_DAY
    ws = calc_ws(params["gamma_water"])

    p_wh_pa = params["p_wh"] * PA_PER_BAR
    t_wh_k = params["t_wh"] + 273.15
    temperature_gradient = params["temp_grad"] * 1e-2  # К/м

    def ode(depth: float, state: np.ndarray) -> list[float]:
        pressure_pa, temperature_k = state
        dp_dl = pressure_gradient(
            pressure_pa, temperature_k, q_ms, params, ws
        )
        return [dp_dl, temperature_gradient]

    solution = solve_ivp(
        ode,
        (0.0, params["md_vdp"]),
        (p_wh_pa, t_wh_k),
        method="RK45",
        rtol=1e-8,
        atol=(1e-2, 1e-8),
    )

    if not solution.success:
        raise RuntimeError(f"Ошибка интегрирования: {solution.message}")

    bottomhole_pressure_pa = float(solution.y[0, -1])
    return bottomhole_pressure_pa / PA_PER_BAR


def load_input(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    required = {
        "gamma_water",
        "md_vdp",
        "d_tub",
        "angle",
        "roughness",
        "p_wh",
        "t_wh",
        "temp_grad",
    }
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Во входном JSON отсутствуют параметры: {', '.join(sorted(missing))}")

    for key in required:
        data[key] = float(data[key])

    if data["md_vdp"] <= 0 or data["d_tub"] <= 0:
        raise ValueError("Глубина и диаметр НКТ должны быть положительными.")
    if data["roughness"] < 0:
        raise ValueError("Шероховатость не может быть отрицательной.")
    if not 0 <= data["angle"] <= 90:
        raise ValueError("Угол к горизонтали должен находиться в диапазоне 0–90 градусов.")
    if data["p_wh"] < 0:
        raise ValueError("Устьевое давление не может быть отрицательным.")

    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Расчёт зависимости забойного давления от дебита."
    )
    parser.add_argument(
        "--input", default="input.json", help="Путь к JSON с исходными данными."
    )
    parser.add_argument(
        "--output", default="output.json", help="Путь к выходному JSON."
    )
    args = parser.parse_args()

    params = load_input(Path(args.input))
    q_liq = list(range(0, 401, 10))
    p_wf = [calc_p_wf(q, params) for q in q_liq]

    result = {
        "q_liq": q_liq,
        "p_wf": p_wf,
    }

    output_path = Path(args.output)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=4)

    print(f"Расчёт завершён. Результат записан в {output_path.resolve()}")
    print(f"Значение при Q = 0 м3/сут: Pwf = {p_wf[0]:.3f} бар")
    print(f"Значение при Q = 400 м3/сут: Pwf = {p_wf[-1]:.3f} бар")


if __name__ == "__main__":
    main()
