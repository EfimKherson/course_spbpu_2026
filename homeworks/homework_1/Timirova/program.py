import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from google.colab import files


# ---------------------------------------------------------------------------
# Исходные данные (параметры модели)
# ---------------------------------------------------------------------------
RAW_PARAMS = """
{"gamma_water": 1.0368694338193978, "md_vdp": 3103.9385524723707,
 "d_tub": 0.0803241605369353, "angle": 60.09524949631164,
 "roughness": 0.0005694032496649107, "p_wh": 169.62629023200577,
 "t_wh": 25.10705416792023, "temp_grad": 2.8305633946722457}
"""

P_ATM = 101325.0          # Па, нормальное атмосферное давление
G_ACC = 9.81              # м/с^2, ускорение свободного падения
T0_KELVIN = 273.0         # смещение шкалы Цельсий → Кельвин
SEC_PER_DAY = 86400.0     # секунд в сутках


# ---------------------------------------------------------------------------
# Свойства флюида
# ---------------------------------------------------------------------------
def water_salinity(gamma_w):
    """Массовая доля солей в воде по её относительной плотности."""
    rho = gamma_w * 1000.0
    disc = 3838.77 * rho - 2.009 * rho ** 2
    if disc < 0.0:
        return 0.0
    value = (1.36545 * rho - np.sqrt(disc)) / rho
    return max(value, 0.0)


def water_density(salinity, t_kelvin):
    """Плотность минерализованной воды, кг/м^3."""
    rho_std = 1000.0 / (1.0009 - 0.7114 * salinity + 0.2605 * salinity ** 2)
    t_celsius = t_kelvin - T0_KELVIN
    correction = 1.0 + t_celsius * 1e-4 * (
        0.269 * t_celsius ** 0.637 - 0.8
    )
    return rho_std / correction


def water_viscosity(salinity, t_kelvin, p_pascal):
    """Динамическая вязкость воды, сП."""
    s = salinity
    coef_a = 109.574 - 840.564 * s + 3133.14 * s ** 2 + 8722.13 * s ** 3
    coef_b = (1.12166 - 2.63951 * s + 6.79461 * s ** 2
              + 54.7119 * s ** 3 - 155.586 * s ** 4)
    p_mpa = p_pascal * 1e-6
    t_rankine = 1.8 * t_kelvin - 460.0
    p_factor = 0.9994 + 0.0058 * p_mpa + 0.6534e-4 * p_mpa ** 2
    return coef_a * t_rankine ** (-coef_b) * p_factor


# ---------------------------------------------------------------------------
# Гидравлика
# ---------------------------------------------------------------------------
def reynolds_number(rho, q_m3s, mu_cp, diameter):
    velocity = q_m3s / (0.25 * np.pi * diameter ** 2)
    return rho * velocity * diameter / mu_cp * 1000.0


def friction_factor_churchill(re, eps, diameter):
    """Коэффициент трения по корреляции Черчилля."""
    term_a = (-2.457 * np.log((7.0 / re) ** 0.9 + 0.27 * eps / diameter)) ** 16
    term_b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + (term_a + term_b) ** (-1.5)) ** (1.0 / 12.0)


def gravity_gradient(rho, angle_deg):
    return rho * G_ACC * np.sin(np.radians(angle_deg))


def friction_gradient(rho, mu_cp, q_m3s, diameter, eps):
    if q_m3s <= 0.0:
        return 0.0
    re = reynolds_number(rho, q_m3s, mu_cp, diameter)
    ff = friction_factor_churchill(re, eps, diameter)
    return ff * rho * q_m3s ** 2 / diameter ** 5


def pressure_gradient(rho, mu_cp, angle_deg, q_m3s, diameter, eps):
    """Суммарный градиент давления: гравитация минус трение."""
    return (gravity_gradient(rho, angle_deg)
            - 0.815 * friction_gradient(rho, mu_cp, q_m3s, diameter, eps))


# ---------------------------------------------------------------------------
# Интегрирование системы ОДУ
# ---------------------------------------------------------------------------
def _rhs(depth, state, temp_grad, gamma_w, angle_deg, q_m3s, diameter, eps):
    pressure, temperature = state
    sal = water_salinity(gamma_w)
    rho = water_density(sal, temperature)
    mu = water_viscosity(sal, temperature, pressure)
    dp_dh = pressure_gradient(rho, mu, angle_deg, q_m3s, diameter, eps)
    dt_dh = temp_grad * 1e-2
    return [dp_dh, dt_dh]


def solve_wellbore(p_wh, t_wh, h_start, h_end, temp_grad, gamma_w,
                   angle_deg, q_m3s, diameter, eps, n_points=200):
    grid = np.linspace(h_start, h_end, n_points)
    sol = solve_ivp(
        _rhs, (h_start, h_end), [p_wh, t_wh],
        t_eval=grid, method="RK45",
        args=(temp_grad, gamma_w, angle_deg, q_m3s, diameter, eps),
        rtol=1e-8, atol=1e-4,
    )
    return sol.y[0], sol.y[1], sol.t


def bottomhole_pressure(p_wh, t_wh, h_start, h_end, temp_grad, gamma_w,
                        angle_deg, q_m3s, diameter, eps):
    p_profile, _, _ = solve_wellbore(
        p_wh, t_wh, h_start, h_end, temp_grad, gamma_w,
        angle_deg, q_m3s, diameter, eps,
    )
    return float(p_profile[-1])


# ---------------------------------------------------------------------------
# Основной сценарий
# ---------------------------------------------------------------------------
def main():
    prm = json.loads(RAW_PARAMS)

    p_wh_pa = prm["p_wh"] * P_ATM
    t_wh_k = prm["t_wh"] + T0_KELVIN
    temp_grad = prm["temp_grad"]
    gamma_w = prm["gamma_water"]
    angle_deg = prm["angle"]
    h_end = prm["md_vdp"]
    diameter = prm["d_tub"]
    eps = prm["roughness"]

    rates = np.arange(1, 401, 1)
    p_wf_atm = []

    print("Выполняется расчёт профиля давления...")
    for rate in rates:
        q_m3s = float(rate) / SEC_PER_DAY
        p_pa = bottomhole_pressure(
            p_wh_pa, t_wh_k, 0.0, h_end, temp_grad, gamma_w,
            angle_deg, q_m3s, diameter, eps,
        )
        p_wf_atm.append(p_pa / P_ATM)

    with open("output.json", "w", encoding="utf-8") as f:
        json.dump({"q_liq": rates.tolist(), "p_wf": p_wf_atm},
                  f, indent="\t", ensure_ascii=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rates, p_wf_atm, color="tab:blue", linewidth=1.8)
    ax.set_xlabel("Дебит закачиваемой жидкости, м³/сут")
    ax.set_ylabel("Забойное давление, атм")
    ax.set_title("Кривая VLP: забойное давление от дебита закачки")
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    fig.savefig("output_plot.png", dpi=120)
    plt.show()

    print(f"Расчёт завершён. P_wf(Q=1) = {p_wf_atm[0]:.3f} атм, "
          f"P_wf(Q=400) = {p_wf_atm[-1]:.3f} атм")

    files.download("output.json")
    files.download("output_plot.png")


if __name__ == "__main__":
    main()
