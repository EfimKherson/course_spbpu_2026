import json
import math
import sys
from pathlib import Path

ATM = 101325.0
ROOT = Path(__file__).resolve().parent


def salinity(gamma):
    rho = 1000.0 * gamma
    discriminant = 0.7114 ** 2 - 4 * 0.2605 * (1.0009 - 1000 / rho)
    if discriminant < 0:
        raise ValueError('Плотность вне области корреляции солёности')
    ws = (0.7114 - math.sqrt(discriminant)) / (2 * 0.2605)
    if not 0 <= ws <= 1:
        raise ValueError('Расчётная солёность вне диапазона 0–1')
    return ws


def properties(ws, temp_c, pressure_pa):
    if temp_c < 0:
        raise ValueError('Корреляция плотности требует температуру не ниже 0 °C')
    rho_std = 1000 / (1.0009 - 0.7114 * ws + 0.2605 * ws**2)
    rho = rho_std / (1 + temp_c * 1e-4 * (0.269 * temp_c**0.637 - 0.8))
    a = 109.574 - 840.564 * ws + 3133.14 * ws**2 + 8722.13 * ws**3
    b = 1.12166 - 2.63951 * ws + 6.79461 * ws**2 + 54.7119 * ws**3 - 155.586 * ws**4
    p_mpa = pressure_pa / 1e6
    temperature_factor = (1.8 * (temp_c + 273.0) - 460)**(-b)
    pressure_factor = 0.9994 + 0.0058 * p_mpa + 0.6534e-4 * p_mpa**2
    mu_cp = a * temperature_factor * pressure_factor
    if mu_cp <= 0 or not math.isfinite(mu_cp):
        raise ValueError('Некорректная вязкость воды')
    return rho, mu_cp * 0.001


def friction_factor(re, relative_roughness):
    a = (-2.457 * math.log((7 / re)**0.9 + 0.27 * relative_roughness))**16
    b = (37530 / re)**16
    return 8 * ((8 / re)**12 + (a + b)**(-1.5))**(1 / 12)


def bottom_pressure(data, q_day, steps=400):
    length, diameter = data['md_vdp'], data['d_tub']
    sine = math.sin(math.radians(data['angle']))
    ws = salinity(data['gamma_water'])
    q = q_day / 86400
    velocity = q / (math.pi * diameter**2 / 4)

    def gradient(depth, pressure):
        temp = data['t_wh'] + data['temp_grad'] * depth * sine / 100
        rho, mu = properties(ws, temp, pressure)
        re = rho * velocity * diameter / mu
        if re == 0:
            friction = 0
        else:
            factor = friction_factor(re, data['roughness'] / diameter)
            friction = factor * rho * velocity**2 / (2 * diameter)
        return rho * 9.81 * sine - friction

    h = length / steps
    p = data['p_wh'] * ATM
    for i in range(steps):
        depth = i * h
        k1 = gradient(depth, p)
        k2 = gradient(depth + h / 2, p + h * k1 / 2)
        k3 = gradient(depth + h / 2, p + h * k2 / 2)
        k4 = gradient(depth + h, p + h * k3)
        p += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return p / ATM


def main():
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / '2.json'
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'output.json'
    with input_path.open(encoding='utf-8') as file:
        data = json.load(file)
    if data['md_vdp'] <= 0 or data['d_tub'] <= 0 or data['roughness'] < 0 or not 0 <= data['angle'] <= 90:
        raise ValueError('Проверьте глубину, диаметр, шероховатость и угол 0–90°')
    rates = list(range(1, 401))
    pressures = [bottom_pressure(data, q) for q in rates]
    with output_path.open('w', encoding='utf-8') as file:
        json.dump({'q_liq': rates, 'p_wf': pressures}, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')
    print(f'Рассчитано {len(rates)} точек; результат: {output_path}')


if __name__ == '__main__':
    main()
