import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from google.colab import files

# === ВАШИ ДАННЫЕ (скопированы из вашего сообщения) ===
json_data = """
{
  "gamma_water": 0.9867268896045713,
  "md_vdp": 2455.488558489585,
  "d_tub": 0.0674409981763102,
  "angle": 88.13841355675822,
  "roughness": 0.00020568635171041642,
  "p_wh": 123.89930690558487,
  "t_wh": 22.75053527076139,
  "temp_grad": 2.1742238941017424
}
"""
prm = json.loads(json_data)

# === ФУНКЦИИ РАСЧЕТА (как у ребят) ===
def calc_ws(gamma_wat):
    rho = gamma_wat * 1000.0
    inner = 3838.77 * rho - 2.009 * rho * rho
    if inner < 0: return 0.0
    ws = (1.0 / rho) * (1.36545 * rho - np.sqrt(inner))
    return ws if ws > 0 else 0.0

def calc_rho_w(ws, t_K):
    rho_sc = 1000.0 * (1.0009 - 0.7114 * ws + 0.2605 * ws * ws) ** (-1)
    tc = t_K - 273.0
    denom = 1.0 + tc * 1e-4 * (0.269 * tc ** 0.637 - 0.8)
    return rho_sc / denom

def calc_mu_w(ws, t_K, p_Pa):
    a = 109.574 - 840.564 * ws + 3133.14 * ws ** 2 + 8722.13 * ws ** 3
    b = 1.12166 - 2.63951 * ws + 6.79461 * ws ** 2 + 54.7119 * ws ** 3 - 155.586 * ws ** 4
    p_MPa = p_Pa * 1e-6
    return a * (1.8 * t_K - 460.0) ** (-b) * (0.9994 + 0.0058 * p_MPa + 0.6534e-4 * p_MPa ** 2)

def calc_n_re(rho, q_ms, mu_cP, d_tub):
    v = q_ms / (np.pi * d_tub ** 2 / 4.0)
    return rho * v * d_tub / mu_cP * 1000.0

def calc_ff_churchill(re, roughness, d_tub):
    a = (-2.457 * np.log((7.0 / re) ** 0.9 + 0.27 * (roughness / d_tub))) ** 16
    b = (37530.0 / re) ** 16
    return 8.0 * ((8.0 / re) ** 12 + 1.0 / (a + b) ** 1.5) ** (1.0 / 12.0)

def calc_dp_dl_grav(rho, angle_deg):
    return rho * 9.81 * np.sin(np.radians(angle_deg))

def calc_dp_dl_fric(rho, mu_cP, q_ms, d_tub, roughness):
    if q_ms <= 0: return 0.0
    re = calc_n_re(rho, q_ms, mu_cP, d_tub)
    ff = calc_ff_churchill(re, roughness, d_tub)
    return ff * rho * q_ms ** 2 / d_tub ** 5

def calc_dp_dl(rho, mu_cP, angle_deg, q_ms, d_tub, roughness):
    dp_grav = calc_dp_dl_grav(rho, angle_deg)
    dp_fric = calc_dp_dl_fric(rho, mu_cP, q_ms, d_tub, roughness)
    return dp_grav - 0.815 * dp_fric

def _integr_func(h, y, temp_grad, gamma_wat, angle_deg, q_ms, d_tub, roughness):
    p, t = y
    ws = calc_ws(gamma_wat)
    rho = calc_rho_w(ws, t)
    mu = calc_mu_w(ws, t, p)
    dp_dl = calc_dp_dl(rho, mu, angle_deg, q_ms, d_tub, roughness)
    dt_dl = temp_grad * 1e-2
    return [dp_dl, dt_dl]

def calc_pipe(p_wh_Pa, t_wh_K, h0, md_vdp, temp_grad, gamma_wat, angle_deg, q_ms, d_tub, roughness, n_eval=200):
    h_eval = np.linspace(h0, md_vdp, n_eval)
    sol = solve_ivp(_integr_func, (h0, md_vdp), [p_wh_Pa, t_wh_K], t_eval=h_eval, method="RK45",
                    args=(temp_grad, gamma_wat, angle_deg, q_ms, d_tub, roughness), rtol=1e-8, atol=1e-4)
    return sol.y[0], sol.y[1], sol.t

def calc_p_wf(p_wh_Pa, t_wh_K, h0, md_vdp, temp_grad, gamma_wat, angle_deg, q_ms, d_tub, roughness):
    p, _, _ = calc_pipe(p_wh_Pa, t_wh_K, h0, md_vdp, temp_grad, gamma_wat, angle_deg, q_ms, d_tub, roughness)
    return float(p[-1])

# === ОСНОВНОЙ РАСЧЕТ ===
p_wh_Pa   = prm["p_wh"] * 101325.0
t_wh_K    = prm["t_wh"] + 273.0
temp_grad = prm["temp_grad"]
gamma_wat = prm["gamma_water"]
angle_deg = prm["angle"]
md_vdp    = prm["md_vdp"]
d_tub     = prm["d_tub"]
roughness = prm["roughness"]

q_grid = np.arange(1, 401, 1)
p_wf_atm = []

print("Считаем...")
for q_sut in q_grid:
    q_ms = float(q_sut) / 86400.0
    p_pa = calc_p_wf(p_wh_Pa, t_wh_K, 0.0, md_vdp, temp_grad, gamma_wat, angle_deg, q_ms, d_tub, roughness)
    p_wf_atm.append(p_pa / 101325.0)

# Сохраняем JSON
result = {"q_liq": q_grid.tolist(), "p_wf": p_wf_atm}
with open("output.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent="\t", ensure_ascii=False)

# Строим график
plt.figure(figsize=(8, 5))
plt.plot(q_grid, p_wf_atm)
plt.xlabel("Дебит закачиваемой жидкости, м³/сут")
plt.ylabel("Забойное давление, атм")
plt.title("VLP: забойное давление от дебита закачки")
plt.grid(True)
plt.tight_layout()
plt.savefig("output_plot.png", dpi=120)
plt.show()

print(f"Готово! P_wf(Q=1): {p_wf_atm[0]:.3f} атм, P_wf(Q=400): {p_wf_atm[-1]:.3f} атм")

# Скачиваем файлы на компьютер
files.download('output.json')
files.download('output_plot.png')
