"""
Моделирование распределения давления в нагнетательной скважине.
Расчёт VLP: забойное давление (атм) vs дебит закачки (м3/сут).
"""

import json
import sys
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Свойства воды
# ---------------------------------------------------------------------------

def calc_ws(gamma_wat: float) -> float:
    """Солёность (массовая доля) из относительной плотности в с.у."""
    rho = gamma_wat * 1000.0
    inner = 3838.77 * rho - 2.009 * rho * rho
    if inner < 0:
        return 0.0
    ws = (1.0 / rho) * (1.36545 * rho - np.sqrt(inner))
    return ws if ws > 0 else 0.0


def calc_rho_w(ws: float, t_K: float) -> float:
    """Плотность воды, кг/м3. t — К. Сжимаемостью пренебрегаем."""
    rho_sc = 1000.0 * (1.0009 - 0.7114 * ws + 0.2605 * ws * ws) ** (-1)
    tc = t_K - 273.0
    denom = 1.0 + tc * 1e-4 * (0.269 * tc ** 0.637 - 0.8)
    return rho_sc / denom


def calc_mu_w(ws: float, t_K: float, p_Pa: float) -> float:
    """Вязкость воды по Matthews & Russel, сП. t — К, p — Па."""
    a = 109.574 - 840.564 * ws + 3133.14 * ws ** 2 + 8722.13 * ws ** 3
    b = (
        1.12166 - 2.63951 * ws + 6.79461 * ws ** 2
        + 54.7119 * ws ** 3 - 155.586 * ws ** 4
    )
    p_MPa = p_Pa * 1e-6
    return (
        a * (1.8 * t_K - 460.0) ** (-b)
        * (0.9994 + 0.0058 * p_MPa + 0.6534e-4 * p_MPa ** 2)
    )


def calc_n_re(rho: float, q_ms: float, mu_cP: float, d_tub: float) -> float:
    """Число Рейнольдса."""
    v = q_ms / (np.pi * d_tub ** 2 / 4.0)
    return rho * v * d_tub / mu_cP * 1000.0


def calc_ff_churchill(re: float, roughness: float, d_tub: float) -> float:
    """Коэффициент трения Дарси по Churchill."""
    a = (-2.457 * np.log((7.0 / re) ** 0.9 + 0.27 * (roughness / d_tub))) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + 1.0 / (a + b) ** 1.5) ** (1.0 / 12.0)


def calc_dp_dl_grav(rho: float, angle_deg: float) -> float:
    """
    Градиент давления на гравитацию, Па/м.
    angle_deg: угол наклона скважины к горизонтали, градусы (вертикаль = 90°, горизонталь = 0°)
    """
    return rho * 9.81 * np.sin(np.radians(angle_deg))


def calc_dp_dl_fric(
    rho: float,
    mu_cP: float,
    q_ms: float,
    d_tub: float,
    roughness: float,
) -> float:
    """
    Градиент давления на трение, Па/м.
    """
    if q_ms <= 0:
        return 0.0
    re = calc_n_re(rho, q_ms, mu_cP, d_tub)
    ff = calc_ff_churchill(re, roughness, d_tub)
    return ff * rho * q_ms ** 2 / d_tub ** 5


def calc_dp_dl(
    rho: float,
    mu_cP: float,
    angle_deg: float,
    q_ms: float,
    d_tub: float,
    roughness: float,
) -> float:
    """
    Полный градиент давления в НКТ, Па/м.

    Для нагнетательной скважины (поток вниз, интегрируем сверху вниз):
        dP/dL = + гравитация  −  трение
    """
    dp_grav = calc_dp_dl_grav(rho, angle_deg)
    dp_fric = calc_dp_dl_fric(rho, mu_cP, q_ms, d_tub, roughness)
    return dp_grav - 0.815 * dp_fric

# ---------------------------------------------------------------------------
# Интегрирование по стволу
# ---------------------------------------------------------------------------

def _integr_func(h, y, temp_grad, gamma_wat, angle_deg, q_ms, d_tub, roughness):
    """Правая часть ОДУ. temp_grad в °C/100м."""
    p, t = y
    ws = calc_ws(gamma_wat)
    rho = calc_rho_w(ws, t)
    mu = calc_mu_w(ws, t, p)
    dp_dl = calc_dp_dl(rho, mu, angle_deg, q_ms, d_tub, roughness)
    dt_dl = temp_grad * 1e-2  # °C/100м → °C/м
    return [dp_dl, dt_dl]


def calc_pipe(
    p_wh_Pa, t_wh_K, h0, md_vdp, temp_grad,
    gamma_wat, angle_deg, q_ms, d_tub, roughness, n_eval=200,
):
    """Возвращает (p_array [Па], t_array [К], h_array [м])."""
    h_eval = np.linspace(h0, md_vdp, n_eval)
    sol = solve_ivp(
        _integr_func,
        t_span=(h0, md_vdp),
        y0=[p_wh_Pa, t_wh_K],
        t_eval=h_eval,
        method="RK45",
        args=(temp_grad, gamma_wat, angle_deg, q_ms, d_tub, roughness),
        rtol=1e-8, atol=1e-4,
    )
    return sol.y[0], sol.y[1], sol.t


def calc_p_wf(
    p_wh_Pa, t_wh_K, h0, md_vdp, temp_grad,
    gamma_wat, angle_deg, q_ms, d_tub, roughness,
) -> float:
    """Забойное давление (на башмаке НКТ = верхние дыры перфорации), Па."""
    p, _, _ = calc_pipe(
        p_wh_Pa, t_wh_K, h0, md_vdp, temp_grad,
        gamma_wat, angle_deg, q_ms, d_tub, roughness,
    )
    return float(p[-1])


# ---------------------------------------------------------------------------
# Основной расчёт
# ---------------------------------------------------------------------------

def main(params_file: str = "1.json", output_json: str = "output.json"):
    with open(params_file, "r", encoding="utf-8") as f:
        prm = json.load(f)

    p_wh_Pa   = prm["p_wh"] * 101325.0       # атм → Па
    t_wh_K    = prm["t_wh"] + 273.0          # °C → К
    temp_grad = prm["temp_grad"]             # °C/100м
    gamma_wat = prm["gamma_water"]
    angle_deg = prm["angle"]                 # от горизонтали
    md_vdp    = prm["md_vdp"]
    d_tub     = prm["d_tub"]
    roughness = prm["roughness"]

    # Диапазон дебитов: 1..400 м3/сут
    q_grid = np.arange(1, 401, 1)

    p_wf_atm = []
    for q_sut in q_grid:
        q_ms = float(q_sut) / 86400.0
        p_pa = calc_p_wf(
            p_wh_Pa, t_wh_K, 0.0, md_vdp, temp_grad,
            gamma_wat, angle_deg, q_ms, d_tub, roughness,
        )
        p_wf_atm.append(p_pa / 101325.0)

    result = {"q_liq": q_grid.tolist(), "p_wf": p_wf_atm}
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent="\t", ensure_ascii=False)

    # VLP-график
    plt.figure(figsize=(8, 5))
    plt.plot(q_grid, p_wf_atm)
    plt.xlabel("Дебит закачиваемой жидкости, м³/сут")
    plt.ylabel("Забойное давление, атм")
    plt.title("VLP: забойное давление от дебита закачки")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("output_plot.png", dpi=120)
    plt.close()

    print(f"[OK] JSON: {output_json}")
    print(f"[OK] График: output_plot.png")
    print(f"P_wf(Q=1):   {p_wf_atm[0]:.3f} атм")
    print(f"P_wf(Q=400): {p_wf_atm[-1]:.3f} атм")


if __name__ == "__main__":
    params = sys.argv[1] if len(sys.argv) > 1 else "1.json"
    main(params)
