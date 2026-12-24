"""Зонд-4. По умолчанию обновляет graphics.png. Ключ --all повторяет весь расчёт."""
import argparse
import csv
import itertools
import json
import math
from bisect import bisect_right
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

BASE = Path(__file__).resolve().parent
DATA = BASE / "ksp_flight_data.csv"
OUT = BASE / "results"
G0 = 9.80665
LABELS = {"nominal": "Подъёмная сила вверх", "ballistic": "Баллистический сценарий"}
# Цвета соответствуют легенде графика для Земли.
COLORS = {"nominal": "#15738a", "ballistic": "#b64130"}
MU_EARTH = 3.986004418e14
R_EARTH = 6_371_000.0
MOON_SMA = 384_400_000.0
MU_KERBIN = 3.5316e12
R_KERBIN = 600_000.0
MUN_SMA = 12_000_000.0
ATM_KERBIN = 70_000.0
T_ROT = 21_549.425
OMEGA_KERBIN = 2 * math.pi / T_ROT
H_CHUTE = 5_000.0

# Параметры исходной модели Земли и капсулы 7К-Л1.
RHO0 = 1.225
H_SCALE = 7200.0
MASS = 3100.0
DIAMETER = 2.183
CD = 1.3
AREA = math.pi * (DIAMETER / 2) ** 2
V_ENTRY = 10_980.0
H_ENTRY = 100_000.0
H_STOP = 10_000.0


# Расчёты орбиты и спуска для Земли

def circular_speed(mu, r):
    """Скорость на круговой орбите радиуса r."""
    return math.sqrt(mu / r)


def vis_viva(mu, r, a):
    """Скорость на расстоянии r от центра при большой полуоси a."""
    return math.sqrt(mu * (2.0 / r - 1.0 / a))


def period(mu, a):
    """Период обращения (третий закон Кеплера)."""
    return 2.0 * math.pi * math.sqrt(a ** 3 / mu)


def sma_from_period(mu, T):
    """Большая полуось по периоду."""
    return (mu * (T / (2.0 * math.pi)) ** 2) ** (1.0 / 3.0)


def entry_conditions(pe_km, apo_km=8794.0):
    """Идеализированный вход на восток по экватору после коррекции в апоцентре."""
    rp = R_KERBIN + pe_km * 1000
    ra = R_KERBIN + apo_km * 1000
    r = R_KERBIN + ATM_KERBIN
    if not R_KERBIN <= rp < r < ra or not math.isfinite(ra):
        raise ValueError("Нужно 0 ≤ Pe < 70 км < Ap.")
    a = (rp + ra) / 2
    v = vis_viva(MU_KERBIN, r, a)
    # Сохранение момента импульса. Вычитаем переносную скорость атмосферы.
    tangential = ra * vis_viva(MU_KERBIN, ra, a) / r
    radial = -math.sqrt(max(0.0, v*v - tangential*tangential))
    relative = tangential - OMEGA_KERBIN*r
    return (v, math.degrees(math.atan2(radial, tangential)),
            math.hypot(radial, relative), math.degrees(math.atan2(radial, relative)))


def print_orbits(pe_km=40.0):
    # От начала повторного включения блока Д до входа, округлено до минуты.
    T_real = (6 * 24 + 22 + 38 / 60) * 3600.0
    r_park = R_EARTH + 190_000.0                        # опорная орбита ~190 км
    a = sma_from_period(MU_EARTH, T_real)
    r_apo = 2 * a - r_park
    dv = vis_viva(MU_EARTH, r_park, a) - circular_speed(MU_EARTH, r_park)
    v_entry = vis_viva(MU_EARTH, R_EARTH + 100_000.0, a)
    ratio = r_apo / MOON_SMA
    print("=== Оценка орбиты «Зонда-4» ===")
    print(f"Принятый период:         {T_real / 86400:.2f} сут")
    print(f"Апогей (высота):         {(r_apo - R_EARTH) / 1e6:.0f} тыс. км")
    print(f"Доля орбиты Луны:        {ratio:.3f}")
    print(f"Разгонный импульс:       {dv:.0f} м/с")
    print(f"На 100 км при той же орбитальной энергии (оценка):      {v_entry:.0f} м/с")
    for ap_km in (354_000, 400_000):
        a2 = (r_park + R_EARTH + ap_km * 1e3) / 2
        print(f"  при апогее {ap_km // 1000} тыс. км период составил бы {period(MU_EARTH, a2) / 86400:.1f} сут")

    # 2) Аналог в KSP: та же доля орбиты спутника
    r_park_k = R_KERBIN + 80_000.0
    r_apo_k = ratio * MUN_SMA
    a_k = (r_park_k + r_apo_k) / 2
    dv_k = vis_viva(MU_KERBIN, r_park_k, a_k) - circular_speed(MU_KERBIN, r_park_k)
    print("\n=== Аналог в KSP ===")
    print(f"Скорость на орбите 80 км: {circular_speed(MU_KERBIN, r_park_k):.0f} м/с")
    print(f"Апоцентр (высота):        {(r_apo_k - R_KERBIN) / 1e3:.0f} км")
    print(f"Разгонный импульс:        {dv_k:.0f} м/с")
    print(f"Период до коррекции:      {period(MU_KERBIN, a_k) / 3600:.1f} ч")
    v, gamma, v_surface, gamma_surface = entry_conditions(pe_km, (r_apo_k-R_KERBIN)/1000)
    print(f"Вход на 70 км после идеальной коррекции, Pe = {pe_km:g} км")
    print(f"  Инерциальная система:   {v:.1f} м/с, {gamma:.2f}°")
    print(f"  Относительно Кербина:   {v_surface:.1f} м/с, {gamma_surface:.2f}°")


def earth_density(h, scale=H_SCALE):
    return RHO0 * math.exp(-max(h, 0.0) / scale)


def simulate_earth(gamma_deg, k=0.0, v0=V_ENTRY, h0=H_ENTRY, t_max=8000.0, *, mass=MASS, scale=H_SCALE, cd=CD):
    """Прогон спуска.

    gamma_deg — угол входа в градусах (отрицательный);
    k — аэродинамическое качество L/D (0 — баллистический спуск,
        ~0.3 — подъёмная сила направлена вверх).
    Возвращает словарь с массивами t, V, gamma, h, range_km, n и итогами.
    """
    if not all(math.isfinite(x) and x > 0 for x in (v0, mass, scale, cd, t_max)):
        raise ValueError("Скорость, масса, масштаб высоты, Cd и время должны быть положительными.")
    if not (H_STOP < h0 < 1e6 and math.isfinite(gamma_deg) and math.isfinite(k)):
        raise ValueError("Проверьте начальную высоту, угол и качество.")
    beta = mass / (cd * AREA)          # баллистический коэффициент, кг/м^2

    def rhs(t, y):
        V, gam, h, th = y
        r = R_EARTH + h
        g = MU_EARTH / r ** 2
        D = 0.5 * earth_density(h, scale) * V * V / beta      # ускорение сопротивления
        L = k * D                                # ускорение подъёмной силы
        return [
            -D - g * math.sin(gam),
            (L - (g - V * V / r) * math.cos(gam)) / V,
            V * math.sin(gam),
            V * math.cos(gam) / r,
        ]

    def hit_stop(t, y):
        return y[2] - H_STOP
    hit_stop.terminal = True
    hit_stop.direction = -1

    def escaped(t, y):                 # ушёл слишком высоко — не вернётся быстро
        return y[2] - 1_000_000.0
    escaped.terminal = True
    escaped.direction = 1

    # При постоянном k перегрузка пропорциональна exp(−h/H) V².
    # Ищем максимум по смене знака d(ln n)/dt между узлами интегратора.
    def peak_event(t, y):
        speed, angle, height, _ = y
        drag = 0.5 * earth_density(height, scale) * speed**2 / beta
        vdot = -drag - MU_EARTH / (R_EARTH + height)**2 * math.sin(angle)
        return 2*vdot/speed - speed*math.sin(angle)/scale

    def turn(t, y):
        return y[1]

    peak_event.direction = -1
    sol = solve_ivp(rhs, (0.0, t_max), [v0, math.radians(gamma_deg), h0, 0.0],
                    events=[hit_stop, escaped, peak_event, turn], max_step=0.5,
                    rtol=1e-8, atol=1e-6)
    if not sol.success:
        raise ValueError(sol.message)
    V, gam, h, th = sol.y
    factor = 0.5 * math.hypot(1, k) / (beta * G0)
    n = RHO0 * np.exp(-h/scale) * V**2 * factor
    i = int(np.argmax(n))
    peak_g, peak_t, peak_h = n[i], sol.t[i], h[i]
    for t, y in zip(sol.t_events[2], sol.y_events[2]):
        value = earth_density(y[2], scale) * y[0]**2 * factor
        if value > peak_g:
            peak_g, peak_t, peak_h = value, t, y[2]
    # Только завершённые развороты. Граница 1000 км не является вершиной.
    turns = sol.y_events[3]
    bottom = turns[0, 2] if gamma_deg < 0 and len(turns) else math.nan
    apex = turns[1, 2] if gamma_deg < 0 and len(turns) > 1 else math.nan
    return {
        "t": sol.t, "V": V, "gamma": np.degrees(gam), "h": h,
        "range_km": th * R_EARTH / 1e3, "n": n,
        "peak_g": float(peak_g), "peak_t": float(peak_t), "peak_h_km": float(peak_h / 1e3),
        "first_min_km": float(bottom / 1e3), "skip_apex_km": float(apex / 1e3),
        "landed": sol.t_events[0].size > 0,
        "escaped": sol.t_events[1].size > 0,
        "t_end": float(sol.t[-1]),
    }


def find_gamma_for_g(target_g, k=0.0, lo=-9.0, hi=-4.5, **params):
    """Угол входа, при котором пиковая перегрузка равна target_g (бисекция)."""
    if not simulate_earth(lo, k, **params)["peak_g"] >= target_g >= simulate_earth(hi, k, **params)["peak_g"]:
        raise ValueError("Целевой пик вне интервала бисекции.")
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if simulate_earth(mid, k, **params)["peak_g"] > target_g:
            lo = mid
        else:
            hi = mid
    angle = 0.5 * (lo + hi)
    check = simulate_earth(angle, k, **params)
    if not check["landed"] or abs(check["peak_g"] - target_g) > 1e-5:
        raise ValueError("Не найден полный спуск с заданным пиком.")
    return angle


STAGES = (
    (4, '1-я ступень', 33.2, 13.2, 320, 2896),
    (3, 'блок Д', 7.4, 3.4, 345, 2614),
    (2, 'приборный отсек', 2.4, 1.9, 345, 793),
)


def print_delta_v():
    data = pd.DataFrame(STAGES, columns=["stage", "name", "m0_t", "mk_t", "isp_vac_s", "dv_game_ms"])
    data["dv_calc_ms"] = data["isp_vac_s"] * G0 * np.log(data["m0_t"] / data["mk_t"])
    print("Таблица ступеней из исходного проекта")
    print(data.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    available = data["dv_calc_ms"].sum()
    required = 3400 + 833 + 10
    print(f"Расчётный запас Δv: {available:.0f} м/с. Ориентир для миссии: {required} м/с.")


def save_graph(fig, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"График сохранён: {output}")


def plot_earth(output):
    gamma = find_gamma_for_g(20.0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    print(f"Земля. Угол входа, подобранный для баллистического пика 20 g: {gamma:.5f}°")

    peaks = {}
    for mode, lift in (("nominal", 0.3), ("ballistic", 0.0)):
        result = simulate_earth(gamma, k=lift)
        label = f"{LABELS[mode]} (L/D = {lift:g})".replace(".", ",")
        peaks[mode] = result["peak_g"]
        if math.isfinite(result["skip_apex_km"]):
            print(f"Первый минимум {result['first_min_km']:.2f} км, "
                  f"вершина отскока {result['skip_apex_km']:.2f} км")
        print(f"{label}: {result['peak_g']:.2f} g на высоте {result['peak_h_km']:.2f} км")
        axes[0].plot(result["t"], result["n"], color=COLORS[mode], label=label)
        axes[1].plot(result["t"], result["h"] / 1000, color=COLORS[mode])
    print(f"Снижение пика: {100*(1-peaks['nominal']/peaks['ballistic']):.2f}%")
    axes[0].set_ylabel("Перегрузка, g")
    axes[1].set_ylabel("Высота, км")
    for axis in axes:
        axis.set_xlabel("Время от высоты 100 км, с")
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper right")
    angle_text = f"{gamma:.3f}".replace(".", ",")
    fig.suptitle(f"«Зонд-4». Расчёт спуска для Земли при угле входа {angle_text}°")
    save_graph(fig, output)


def sensitivity(output):
    csv_path = output.with_suffix(".csv")
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as file:
            if not file.readline().startswith("variable,value_SI,mode,gamma_deg,"):
                raise ValueError(f"{csv_path}: сторонний CSV, выберите другое имя графика.")
    gamma = find_gamma_for_g(20)
    angles = np.linspace(-6.4, -5.95, 19)
    qualities = np.linspace(0, .35, 15)
    lifted = [simulate_earth(x, .3) for x in angles]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    axes[0].plot(angles, [simulate_earth(x)["peak_g"] for x in angles],
                 color=COLORS["ballistic"], label="L/D = 0")
    axes[0].plot(angles, [r["peak_g"] for r in lifted], label="L/D = 0,3", color=COLORS["nominal"])
    axes[0].legend()
    axes[1].plot(qualities, [simulate_earth(gamma, x)["peak_g"] for x in qualities],
                 color=COLORS["nominal"])
    axes[2].plot(angles, [r["skip_apex_km"] if r["landed"] else np.nan for r in lifted],
                 color=COLORS["nominal"])
    for j, ax in enumerate(axes):
        ax.grid(alpha=.25)
        ax.set_xlabel("L/D при угле −6,174°" if j == 1 else "Угол входа, °")
        ax.set_ylabel("Пиковая перегрузка, g" if j < 2 else "Вершина отскока, км (L/D = 0,3)")
    fig.suptitle("Земля. Чувствительность спуска к углу входа и подъёмной силе")
    save_graph(fig, output)
    rows = []
    for key, values in (("mass", [2480, 3720]), ("scale", [6500, 8000]),
                        ("cd", [1.04, 1.56]), ("base", [0])):
        for value in values:
            params = {key: value} if key != "base" else {}
            calibrated = find_gamma_for_g(20, **params)
            for mode, angle in [("fixed", gamma), ("refit", calibrated)]:
                for k in (0, .3):
                    r = simulate_earth(angle, k, **params)
                    rows.append([key, value, mode, angle, k,
                                 params.get("mass", MASS)/(params.get("cd", CD)*AREA),
                                 r["peak_g"], r["peak_h_km"], r["landed"]])
    table = pd.DataFrame(rows, columns=["variable","value_SI","mode","gamma_deg","k",
                                         "beta_kg_m2","peak_g","peak_km","reached_10km"])
    table.to_csv(csv_path, index=False, float_format="%.7f")
    print(table.round(3).to_string(index=False))

SERIES = (
    ("altitude", 1e-3, "Высота, км"),
    ("speed", 1.0, "Скорость, м/с"),
    ("g_force", 1.0, "Перегрузка, g"),
)


def plot_samples(ax, df, column, factor, **kwargs):
    # Не соединять прямой линией неснятый участок при перемотке времени.
    x, y = df.t.to_numpy(), df[column].to_numpy(dtype=float)*factor
    gaps = np.flatnonzero(np.diff(x) > 5) + 1
    ax.plot(np.insert(x.astype(float), gaps, np.nan), np.insert(y, gaps, np.nan), **kwargs)


def orbit_check(df):
    """Сравнить орбиту в конце записи с расчётом по vis-viva и Кеплеру."""
    last = df.iloc[-1]
    r = R_KERBIN + last["altitude"]
    a = R_KERBIN + (last["apoapsis"] + last["periapsis"]) / 2.0
    v_calc = math.sqrt(MU_KERBIN * (2.0 / r - 1.0 / a))
    # в CSV скорость относительно поверхности; добавляем вращение планеты
    # (верно для запуска на восток с экватора)
    v_game = math.hypot(last["horizontal_speed"] + 2 * math.pi * r / T_ROT, last["vertical_speed"])
    err = abs(v_game - v_calc) / v_calc * 100
    period = 2 * math.pi * math.sqrt(a ** 3 / MU_KERBIN)
    print("\nРасчёт против игры (конец записи)")
    print(f"  Орбита: {last['apoapsis'] / 1e3:.1f} x {last['periapsis'] / 1e3:.1f} км")
    print(f"  Орбитальная скорость: расчёт {v_calc:.0f} м/с, игра {v_game:.0f} м/с, расхождение {err:.2f} %")
    print(f"  Период по Кеплеру: {period / 60:.1f} мин")
    print(f"  Пик перегрузки: {df['g_force'].max():.2f} g на {df.loc[df['g_force'].idxmax(), 't']:.0f}-й секунде")


def plot_launch(records, output):
    launches = records[records.phase.eq("launch")]
    if launches.empty:
        raise ValueError("Нет записи старта.")
    flight = launches[launches.run_id.eq(launches.run_id.iloc[-1])].reset_index(drop=True)
    flight["t"] = flight.ut - flight.ut.iloc[0]
    if flight.empty:
        raise ValueError("В CSV пока нет данных выведения.")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    for axis, (column, factor, label) in zip(axes, SERIES):
        plot_samples(axis, flight, column, factor, color=COLORS["nominal"])
        axis.set_xlabel("Время от начала записи, с")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    fig.suptitle("Кербин. Телеметрия выведения")
    save_graph(fig, output)
    last = flight.iloc[-1]
    if last["periapsis"] >= ATM_KERBIN and last["altitude"] <= 200_000:
        orbit_check(flight)


# Протокол. Условия отбора заданы до обработки девяти спусков.
H_ATM, H_END = ATM_KERBIN, H_CHUTE
ANGLES = (-20.0, 0.0, 20.0)

# Направление подъёмной силы. Ниже Q_MIN знак не оценивается: силы там сравнимы с округлением
# и шумом, а доля этого участка в импульсе подъёмной силы пробного полёта +20° равна 0,06 %.
Q_MIN = 100.0          # Па
Q_LOSS = 1e4           # Па, верхняя граница участка проверки ориентации
K_MIN = 0.005          # В пробных полётах |L_up|/D при 0° до 0,0001, при +20° от 0,028 (q ≥ 100 Па)
LATERAL_MAX = 0.10     # боковая сила / |L_up|
SHARE = 0.99           # какая доля замеров участка обязана удовлетворять условию
OFFSET_REF = {-20.0: 19.4, 0.0: 0.5, 20.0: 19.4}   # Углы из пробных спусков
OFFSET_TOL = 1.0       # градус
MAX_GAP = 0.5          # с, максимальный интервал в пробных записях 0,24 с
MIN_COVERAGE = 0.95    # полнота записи. Применяется до расчёта доли правильных знаков

# Скорость, угол и масса на 70 км в обоих пробных полётах. Сдвиг угла на 0,005° меняет
# первый пик на 0,003 g, то есть примерно на восьмую часть допуска прогноза.
START = {"speed": (2946.11, 0.5), "gamma": (-12.5733, 0.005), "mass": (1290.0, 0.5)}

DIP_TIME = 160.0       # с, первое погружение ищется до этого момента и выше 30 км
ZONES = {"hump1": (18.5e3, 24e3), "hump2": (14e3, 17.2e3)}
MAIN = ("dip_g", "h200_km", "t5_s", "climb_km")
METRICS = MAIN + ("hump1_g", "hump2_g")
# Пределы из предварительного прогноза, зафиксированные до первого спуска при −20°.
PREDICTION = {"dip_g": (1.011, 1.061), "h200_km": (33.8, 36.8), "t5_s": (322, 352),
              "climb_km": (0, 0.3), "hump1_g": (2.51, 2.67), "hump2_g": (2.67, 2.88)}
ESSENTIAL = ["ut", "altitude", "speed", "vertical_speed", "horizontal_speed", "g_force", "density",
             "drag", "lift_up", "lift_abs", "basis_valid", "offset_deg", "trim_deg", "mass"]
TEXT = {"run_id", "scenario", "phase", "event", "x_warp_mode"}


def no_gap(f, lo, hi, until=math.inf):
    """Нет ли длинного пропуска, задевающего слой высот lo–hi до момента until."""
    t, h = f.t.to_numpy(), f.altitude.to_numpy()
    long = np.diff(t) > MAX_GAP
    touches = (np.minimum(h[1:], h[:-1]) < hi) & (np.maximum(h[1:], h[:-1]) > lo) & (t[:-1] < until)
    return not (long & touches).any()


def peak(f, lo, hi, until=math.inf):
    """Наибольшая перегрузка внутри одного участка. Возвращает значения и состояние."""
    out = {"g": math.nan, "t": math.nan, "km": math.nan, "q": math.nan}
    idx = np.flatnonzero(((f.altitude > lo) & (f.altitude < hi) & (f.t < until)).to_numpy())
    if len(idx) < 3:
        return out, "нет замеров"
    if not no_gap(f, lo, hi, until):
        return out, "пропуск в записи"
    if idx[-1] == len(f) - 1:
        return out, "запись оборвана на участке"
    if idx[0] == 0 and f.altitude.iloc[0] < 0.98 * hi:
        return out, "запись начата внутри участка"
    g = f.g_force.to_numpy()[idx]
    best = np.flatnonzero(g == g.max())
    if best[0] == 0 or best[-1] == len(g) - 1:
        return out, "максимум на границе участка"
    row = f.iloc[idx[best[0]]]
    return {"g": row.g_force, "t": row.t, "km": row.altitude / 1e3, "q": row.q}, "есть"


def crossing(x, y, target):
    """Линейная интерполяция y там, где убывающий x впервые проходит target."""
    hits = np.flatnonzero(x <= target)
    if not len(hits):
        return math.nan
    i = hits[0]
    if x[i] == target:
        return float(y[i])
    if i == 0:
        return math.nan
    w = (x[i-1] - target) / (x[i-1] - x[i])
    return y[i-1] + w * (y[i] - y[i-1])


def lift_window(f):
    """Участок от q ≥ 100 Па до первого q ≥ 10 кПа, выше 5 км."""
    q = f.q.to_numpy()
    strong = np.flatnonzero((q >= Q_LOSS) & (f.altitude.to_numpy() > H_END))
    end = strong[0] if len(strong) else len(f)
    return (np.arange(len(f)) < end) & (q >= Q_MIN) & (f.altitude.to_numpy() > H_END), len(strong) > 0


def direction_check(up, total, drag, angle):
    """Доля замеров с правильным направлением и доля с малой боковой силой."""
    if not angle:
        return float(np.mean(total / drag <= K_MIN)), math.nan
    good = (np.sign(up) == np.sign(angle)) & (np.abs(up) / drag >= K_MIN)
    side = np.sqrt(np.maximum(total**2 - up**2, 0))
    return float(np.mean(good)), float(np.mean(side <= LATERAL_MAX * np.abs(up)))


def vectors(f, name, parts="xyz"):
    return f[[f"x_{name}_{p}" for p in parts]].to_numpy(float)


def same_tick(f):
    """Проекции по векторам одного такта: L_up, |L|, D и угол носа со знаком."""
    def unit(a):
        size = np.linalg.norm(a, axis=1, keepdims=True)
        return np.divide(a, size, out=np.full_like(a, np.nan), where=size > 1e-9)
    dot = lambda a, b: np.sum(a * b, axis=1)
    h, r, nose, force = unit(vectors(f, "vel")), unit(vectors(f, "pos")), unit(vectors(f, "nose")), vectors(f, "force")
    n = unit(r - dot(r, h)[:, None] * h)
    axial = dot(force, h)
    normal = force - axial[:, None] * h
    parts = vectors(f, "drag") + vectors(f, "lift") + vectors(f, "side")
    magnitude = np.linalg.norm(force, axis=1)
    return dict(up=dot(normal, n), total=np.linalg.norm(normal, axis=1), drag=-axial,
                angle=np.degrees(np.arctan2(dot(nose, n), -dot(nose, h))),
                residual=np.linalg.norm(parts - force, axis=1) / np.maximum(magnitude, 1e-9))


def check_streams(f, window, angle, out, reasons, notes):
    """Проверки, для которых нужны поля x_..."""
    if not any(c.startswith("x_") for c in f):
        notes.append("старый формат. Ускорение времени и доступный момент не проверены")
        return
    warp = f[(f.altitude < H_ATM) & (f.altitude > H_END)]
    if (("x_warp_mode" in warp and warp.x_warp_mode.isin(["physics", "rails"]).any())
            or ("x_warp_rate" in warp and (warp.x_warp_rate > 1).any())
            or ("x_warp_physics" in warp and (warp.x_warp_physics > 0).any())):
        reasons.append("в атмосфере включалось ускорение времени")
    vectors_required = [f"x_{v}_{c}" for v in ("vel", "pos", "nose", "force", "drag", "lift", "side")
                        for c in "xyz"]
    required = ["x_ut", "x_q", "x_warp_mode", "x_warp_rate", "x_warp_physics", *vectors_required]
    missing = [c for c in required if c not in f]
    if missing:
        reasons.append("неполный заголовок расширенной записи. Нет полей " + ", ".join(missing))
        return
    # Поток должен двигаться вместе с основной записью. Повтор одного среза
    # не засчитывается как новое измерение, время сравнивается по модулю.
    delta = (warp.ut - warp.x_ut).abs()
    fresh = delta.le(MAX_GAP) & ~warp.x_ut.duplicated()
    mode_known = (warp.x_warp_mode == "none") & warp.x_warp_rate.eq(1) & warp.x_warp_physics.eq(0)
    out["x_lag_max_s"] = float(delta.max())
    out["x_clock_share"] = float((fresh & mode_known).mean())
    if out["x_clock_share"] < MIN_COVERAGE or (warp.x_ut.dropna().diff() < 0).any():
        reasons.append("время или режим ускорения потока не подтверждены на 95 % участка 70–5 км")
    part = f[window]
    full = part[fresh.reindex(part.index, fill_value=False)
                & part.x_q.between(Q_MIN, Q_LOSS, inclusive="left")
                & np.isfinite(part[vectors_required].to_numpy(float)).all(axis=1)]
    s = same_tick(full)
    valid = (s["drag"] > 0) & np.isfinite(np.stack(list(s.values()))).all(axis=0)
    out["x_filled"] = int(valid.sum()) / max(len(part), 1)
    if out["x_filled"] < MIN_COVERAGE or valid.sum() < 50:
        reasons.append(f"пригодные срезы потока составляют {out['x_filled']:.1%} участка проверки ориентации")
        return
    s = {k: a[valid] for k, a in s.items()}
    out["x_lift_up_drag"] = float(np.median(s["up"] / s["drag"]))
    out["x_signed_angle"] = float(np.median(s["angle"]))
    out["x_direction_share"], out["x_side_ok_share"] = direction_check(s["up"], s["total"], s["drag"], angle)
    if out["x_direction_share"] < SHARE:
        reasons.append("срез одного такта не подтверждает направление подъёмной силы")
    if angle and out["x_side_ok_share"] < SHARE:
        reasons.append("потоки показывают превышение допустимой доли боковой силы")
    if angle and np.mean(np.sign(s["angle"]) == np.sign(angle)) < SHARE:
        reasons.append("потоки не подтверждают знак отклонения носа в 99 % замеров")
    if np.median(s["residual"]) > 0.01:
        notes.append("сумма drag, lift и side_force не равна полной силе")


def find_loss(f, window, out):
    """Первое устойчивое (не короче 1 с) отклонение угла от своей медианы более чем на 2°."""
    ref = f.offset_deg[window].median()
    away = ((f.offset_deg - ref).abs() > 2).to_numpy() & (f.q >= Q_MIN).to_numpy() & (f.altitude > H_END).to_numpy()
    away &= f.basis_valid.eq(1).to_numpy()
    t = f.t.to_numpy()
    start = None
    for i in range(len(f)):
        if not away[i]:
            start = None
        elif start is None or t[i] - t[i-1] > MAX_GAP:
            start = i
        elif t[i] - t[start] >= 1:
            row = f.iloc[start]
            out.update(loss_t_s=row.t, loss_q_kPa=row.q / 1e3, loss_speed=row.speed,
                       loss_q_sin_Pa=row.q * math.sin(math.radians(row.offset_deg)))
            if {"x_ctl_pitch", "x_ctl_yaw", "x_ut"}.issubset(f.columns):
                after = f[(f.t >= row.t) & (f.t <= row.t + 10)]
                after = after[(after.ut - after.x_ut).abs().le(MAX_GAP)].drop_duplicates("x_ut")
                control = after[["x_ctl_pitch", "x_ctl_yaw"]].dropna().abs().max(axis=1)
                out["loss_saturated_share"] = float((control >= 0.98).mean()) if len(control) else math.nan
            return


def analyze_flight(run_id, raw):
    """Один полёт. Возвращает словарь показателей, причин отказа и примечаний."""
    reasons, notes = [], []
    out = {"run_id": run_id, "angle": math.nan, "reasons": reasons, "notes": notes,
           "status": {"dip": "нет замеров", "hump1": "нет замеров", "hump2": "нет замеров"}}
    out.update({m: math.nan for m in METRICS})
    f = raw[raw.phase == "entry"]
    if f.empty:
        return None
    begin = f.index[f.event == "начало спуска"]
    if len(begin):
        if len(begin) > 1:
            reasons.append("один run_id содержит несколько начал спуска")
            return out
        f = f.loc[begin[0]:]
    else:
        notes.append("нет события «начало спуска»")
    bad = ~np.isfinite(f[ESSENTIAL].to_numpy(dtype=float)).all(axis=1)
    bad |= ((f.g_force < 0) | (f.mass <= 0) | (f.speed < 0) | (f.density < 0)
            | (f.drag < 0) | (f.lift_abs < 0) | (f.lift_up.abs() > f.lift_abs + .002)).to_numpy()
    if bad.any():
        notes.append(f"отброшено строк с отсутствующими или некорректными значениями — {int(bad.sum())}")
    f = f[~bad]
    if len(f) and (np.diff(f.ut) < 0).any():
        reasons.append("время в записи идёт назад")
        return out
    f = f.drop_duplicates("ut").reset_index(drop=True)
    below = np.flatnonzero(f.altitude < H_ATM)
    if not len(below):
        reasons.append("нет замеров ниже 70 км")
        return out
    first = below[0]
    f["t"] = f.ut - f.ut[first]
    f["q"] = 0.5 * f.density * f.speed**2
    f["gamma"] = np.degrees(np.arctan2(f.vertical_speed, f.horizontal_speed))

    started = first > 0 and f.t[first] - f.t[first-1] <= MAX_GAP
    if started:
        pair = f.iloc[[first-1, first]]
        for name, (ref, tol) in START.items():
            value = crossing(pair.altitude.to_numpy(), pair[name].to_numpy(), H_ATM)
            out[f"start_{name}"] = value
            if abs(value - ref) > tol:
                reasons.append(f"начальные условия: {name} = {value:.4f} вместо {ref} ± {tol}")
    else:
        reasons.append("вход на 70 км не записан, начальные условия не проверить")
    f = f.loc[first:].reset_index(drop=True)
    out.update(samples=len(f), step_s=float(np.median(np.diff(f.ut))) if len(f) > 1 else math.nan)

    angles = f.trim_deg[f.altitude > H_END].unique()
    if len(angles) != 1 or angles[0] not in ANGLES:
        reasons.append(f"заданный угол {', '.join(f'{a:g}' for a in angles)}° не относится к серии −20°, 0°, +20°")
        angle = None
    else:
        angle = out["angle"] = float(angles[0])
        expected_mode = "nominal" if angle else "ballistic"
        if "scenario" in f and (f.scenario[f.altitude > H_END] != expected_mode).any():
            reasons.append("режим записи не соответствует заданному углу")

    # Каждый показатель требует только своего участка записи.
    leaves = np.flatnonzero(f.altitude > H_ATM)
    if len(leaves):
        reasons.append("после входа аппарат снова вышел выше 70 км")
        f = f.loc[:leaves[0]]
    # До конца первого погружения время нужно лишь приблизительно, поэтому пик считается
    # и без точного момента входа.
    for name, args in {"dip": (30e3, H_ATM, DIP_TIME), "hump1": ZONES["hump1"], "hump2": ZONES["hump2"]}.items():
        value, out["status"][name] = peak(f, *args)
        out.update({f"{name}_g": value["g"], f"{name}_t_s": value["t"] if started else math.nan,
                    f"{name}_km": value["km"], f"{name}_q_kPa": value["q"] / 1e3})
    t, h = f.t.to_numpy(), f.altitude.to_numpy()
    reached = (h <= H_END).any()
    stop = int(np.argmax(h <= H_END)) if reached else len(h) - 1
    max_gap = np.diff(t[:stop + 1]).max(initial=0)
    out["max_gap_s"] = max_gap
    if max_gap > MAX_GAP:
        notes.append(f"наибольший пропуск {max_gap:.2f} с")
    if not reached:
        reasons.append(f"нет полного спуска до 5 км. Запись обрывается на высоте {h[-1]/1e3:.1f} км")
    if started and t[-1] >= 200:
        i = int(np.searchsorted(t, 200))
        if abs(t[i] - 200) < 1e-8 or t[i] - t[i-1] <= MAX_GAP:
            out["h200_km"] = float(np.interp(200, t, h)) / 1e3
    if started and reached:
        if stop > 0 and t[stop] - t[stop-1] <= MAX_GAP:
            out["t5_s"] = crossing(h, t, H_END)
        else:
            notes.append("пропуск на пересечении 5 км")
    if (h < 25e3).any() and no_gap(f, 25e3, H_ATM):
        up = np.flatnonzero((f.vertical_speed > 0) & (f.altitude > H_END) & (f.altitude < 69e3))
        out["climb_km"] = (h[up[0]:stop+1].max() - h[:up[0]+1].min()) / 1e3 if len(up) and up[0] <= stop else 0.0

    if angle is None:
        return out
    window, reached_loss = lift_window(f)
    usable = (f.basis_valid == 1) & (f.drag > 0)
    if "drag_cos" in f:
        usable &= f.drag_cos.between(-1.00001, -.95)
    part = f[window & usable]
    out["window_total"], out["window_used"] = int(window.sum()), len(part)
    if "drag_cos" in f and (window & ~f.drag_cos.between(-1.00001, -.95).to_numpy()).sum() > .05 * window.sum():
        reasons.append("направление сопротивления не согласуется со скоростью")
    if len(part) < 50 or not reached_loss:
        reasons.append("нет записи от 100 Па до 10 кПа, направление подъёмной силы не проверить")
        return out
    steps = np.diff(part.t)
    # Не терять пропуски на концах окна, в том числе перед первым надёжным замером.
    clock = f.t[window]
    elapsed = clock.iloc[-1] - clock.iloc[0]
    missing_ends = (part.t.iloc[0] - clock.iloc[0]) + (clock.iloc[-1] - part.t.iloc[-1])
    lost = (steps[steps > MAX_GAP].sum() + missing_ends) / elapsed
    if lost > 1 - MIN_COVERAGE:
        reasons.append(f"на участке проверки ориентации потеряно {lost:.0%} времени")
    if len(part) < MIN_COVERAGE * len(clock):
        reasons.append("менее 95 % замеров имеют корректный базис и направление сопротивления")
    out["window_offset_deg"] = part.offset_deg.median()
    out["lift_up_drag"] = (part.lift_up / part.drag).median()
    out["low_q_skipped"] = int(((f.q < Q_MIN) & (f.altitude > H_END)).sum())
    direction, side = direction_check(part.lift_up.to_numpy(), part.lift_abs.to_numpy(), part.drag.to_numpy(), angle)
    out["direction_share"], out["side_ok_share"] = direction, side
    if direction < SHARE:
        reasons.append(f"ожидаемое направление подъёмной силы лишь в {direction:.1%} замеров" if angle else
                       f"подъёмная сила не мала в {1-direction:.1%} замеров")
    if side < SHARE:
        reasons.append(f"боковая сила больше 10 % от вертикальной в {1-side:.1%} замеров")
    if ((part.offset_deg - OFFSET_REF[angle]).abs() <= OFFSET_TOL).mean() < SHARE:
        reasons.append(f"угол до 10 кПа отличается от {OFFSET_REF[angle]}° более чем на {OFFSET_TOL:g}°")
    late = f[(f.t > part.t.iloc[-1]) & (f.q >= Q_MIN) & (f.altitude > H_END) & (f.drag > 0)]
    if angle and len(late):
        out["direction_share_after"] = float(np.mean(np.sign(late.lift_up) == np.sign(angle)))
    check_streams(f, window, angle, out, reasons, notes)
    find_loss(f, window & usable.to_numpy(), out)
    return out

ORDER = (20, 0, -20)
LABEL = {20: "+20°", 0: "0°", -20: "−20° (дополнительно)"}
COLOR = {20: "#087389", 0: "#374758", -20: "#b44b25"}
STYLE = {20: "-", 0: (0, (5, 2)), -20: (0, (2, 1.5))}


def read_flights(path):
    """Архив и девять основных записей читаются отдельно. Новые полёты имеют свой журнал."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = set(["run_id", "phase", "event", "x_ut", *ESSENTIAL]) - set(raw)
    if missing or raw.run_id.eq("").any():
        raise ValueError(f"Проверьте идентификаторы и столбцы записи {sorted(missing)}")
    if "dataset" in raw:
        if not raw.dataset.isin(["archive", "series"]).all():
            raise ValueError("Неизвестный вид записи.")
        items = [json.loads(x) for x in raw.log_event if x]
        old = raw[raw.dataset == "archive"].drop(columns=["dataset", "log_event"])
        old = old.loc[:, :"event"].copy()
        series = raw[raw.dataset == "series"].drop(columns=["dataset", "log_event"])
    else:
        items = [json.loads(x) for x in path.with_suffix(".meta.jsonl").read_text(
            encoding="utf-8-sig").splitlines() if x.strip()]
        old, series = pd.DataFrame(), raw
    for df in (old, series):
        for name in set(df) - TEXT:
            df[name] = pd.to_numeric(df[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    flights = {key: block.reset_index(drop=True)
               for key, block in series.groupby("run_id", sort=False)}
    check_log(flights, items)
    return old, flights


def check_log(frames, items):
    if {r["run_id"] for r in items} != set(frames):
        raise ValueError("Разные идентификаторы спусков в CSV и журнале.")
    for run_id, raw in frames.items():
        events = [s for s in items if s["run_id"] == run_id]
        if [s["kind"] for s in events] != ["start", "end"]:
            raise ValueError(f"{run_id}: проверьте начало и конец записи.")
        start, end = events
        if end["exception"] is not None or not start["recording"]:
            raise ValueError(f"{run_id}: запись завершилась с ошибкой.")
        if start["server"] != start["client"] or start["client"] != "0.7.0":
            raise ValueError(f"{run_id}: другая версия kRPC.")
        if start["parts"] != items[0]["parts"] or start["command_deg"] != raw.trim_deg.iloc[-1]:
            raise ValueError(f"{run_id}: состав аппарата или команда расходятся с журналом.")
        if not raw.event.eq("приводнение").any() or raw.event.eq("начало спуска").sum() != 1:
            raise ValueError(f"{run_id}: нет полной записи одного спуска.")
        # После отключения автопилота у парашюта его показания недоступны.
        if set(end["ended_streams"]) - {"ap_error", "ap_attitude_error"}:
            raise ValueError(f"{run_id}: есть другие отключившиеся потоки.")


def trajectory(raw):
    f = raw.loc[raw.event.eq("начало спуска").idxmax():].drop_duplicates("ut").copy()
    f = f[f.phase == "entry"].reset_index(drop=True)
    i = np.flatnonzero(f.altitude < H_ATM)[0]
    j = np.flatnonzero(f.altitude <= H_END)[0]
    f = f.iloc[i:j+1].reset_index(drop=True)
    f["t"] = f.ut - f.ut.iloc[0]
    f["q"] = .5 * f.density * f.speed**2
    return f


def angle_audit(f, result):
    """Дополнительная оценка по отношению к команде. Не меняет valid."""
    command = result["angle"]
    window, _ = lift_window(f)
    use = window & f.basis_valid.eq(1) & (f.drag > 0) & f.drag_cos.between(-1.00001, -.95)
    legacy = f[use]
    accepted = (legacy.offset_deg - OFFSET_REF[command]).abs() <= OFFSET_TOL
    fresh = f.x_ut.notna() & (f.ut - f.x_ut).abs().le(MAX_GAP) & ~f.x_ut.duplicated()
    part = f[window & fresh & f.x_q.between(Q_MIN, Q_LOSS, inclusive="left")]
    s = same_tick(part)
    ok = (s["drag"] > 0) & np.isfinite(np.stack(list(s.values()))).all(axis=0)
    signed = s["angle"][ok]
    if len(legacy) != result["window_used"] or not len(signed):
        raise ValueError("Не удалось воспроизвести участок проверки угла.")
    if not np.isclose(np.median(signed), result["x_signed_angle"], atol=1e-8, rtol=0):
        raise ValueError("Разные выборки для расчёта знакового угла.")
    extra = np.abs(signed - command) <= 1.
    return dict(original_n=len(accepted), original_pass_n=int(accepted.sum()),
                original_percent=100*accepted.mean(), stream_n=len(signed),
                command_pass_n=int(extra.sum()), command_percent=100*extra.mean(),
                angle_min=signed.min(), angle_max=signed.max())


def analyze(frames):
    rows, tracks = [], {}
    for run_id, raw in frames.items():
        r = analyze_flight(run_id, raw)
        if r is None:
            continue
        if (r["angle"] not in ORDER or any(r["status"][m] != "есть" for m in r["status"])
            or not np.isfinite([r[k] for k in METRICS]).all()
            or "x_signed_angle" not in r or r["notes"]):
            raise ValueError(f"{run_id}: проверьте запись через первичный журнал.")
        # Негодные полёты с любыми иными нарушениями здесь не усредняются.
        valid = not r["reasons"]
        only_angle = (r["angle"] == -20 and len(r["reasons"]) == 1
                      and r["reasons"][0].startswith("угол до 10 кПа отличается"))
        tr = trajectory(raw)
        audit = angle_audit(tr, r)
        group = "основная" if valid else "исключён"
        if only_angle and audit["command_percent"] >= 100 * SHARE:
            group = "дополнительная"
        row = dict(run_id=run_id, angle=int(r["angle"]), valid=valid, group=group,
                   reason=" / ".join(r["reasons"]))
        row.update({k: v for k, v in r.items() if k not in ("run_id", "angle", "reasons", "notes", "status")})
        row.update(audit)
        rows.append(row)
        if group != "исключён":
            tracks.setdefault((group, int(r["angle"])), []).append(tr)
    if not rows:
        raise ValueError("Спуски не найдены.")
    df = pd.DataFrame(rows)
    summary = []
    for (group, a), subset in df[df.group != "исключён"].groupby(["group", "angle"], sort=False):
        for metric in (*METRICS, "x_signed_angle", "x_lift_up_drag"):
            v = subset[metric]
            summary.append(dict(group=group, angle=a, metric=metric, n=v.size,
                                mean=v.mean(), sd=0. if len(v)>1 and v.nunique()==1 else v.std(ddof=1),
                                low=v.min(), high=v.max()))
    return df, pd.DataFrame(summary), tracks


def forecast_check(df):
    """Сверка с границами протокола отдельно от допуска каждого полёта."""
    checks = []
    for _, row in df[df.angle == -20].iterrows():
        for metric, (lo, hi) in PREDICTION.items():
            value = row[metric]
            checks.append(dict(run_id=row.run_id, valid=row.valid, metric=metric,
                               lower=lo, measured=value, upper=hi, inside=lo <= value <= hi))
    return pd.DataFrame(checks, columns=["run_id", "valid", "metric", "lower", "measured", "upper", "inside"])


def save_table(df, path):
    df.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.9g")


def plot_tracks(tracks, path, angles=False):
    """Первые записи каждой группы. Все повторы участвуют в своих сводных таблицах."""
    ink = "#16384b"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.65))
    fig.subplots_adjust(left=.077, right=.985, bottom=.175, top=.765, wspace=.25)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(color="#dce4e8", lw=.85)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#bac8ce")
        ax.tick_params(labelsize=12, colors=ink, length=0, pad=7)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−")))
        ax.set_xlabel("Время после входа, с", size=13, color=ink, labelpad=5)
    if angles:
        a.set(ylim=(18.24, 20.86), yticks=[18.4, 19, 19.5, 20, 20.4, 20.8])
        a.axhspan(18.4, 20.4, color="#e5f3ed", zorder=-1)
        a.axhline(20.4, color="#4c7f64", lw=1.2)
        a.text(.55, .16, "Допуск 18,4–20,4°", transform=a.transAxes, ha="center",
               color="#256244", fontsize=13)
        b.axhline(0, color="#92a4b5", lw=1.15)
        b.set_ylim(-.085, .085)
        ylabels = ("Модуль угла, °", "Отношение Lᵤₚ/D")
        titles = ("Отклонение от ретрограда", "Направление подъёмной силы")
    else:
        a.set(ylim=(0, 72), yticks=range(0, 71, 10))
        a.axvline(200, color="#778a9a", lw=1.15, ls=":")
        b.set_ylim(0, 3.05)
        ylabels = ("Высота, км", "Перегрузка, g")
        titles = ("Траектория капсулы", "Три пика перегрузки")
    for ax, title, ylabel in zip((a, b), titles, ylabels):
        ax.set_title(title, fontsize=15, color=ink, weight="bold", pad=10)
        ax.set_ylabel(ylabel, size=13, color=ink, labelpad=6)
    for (group, angle), flight_list in sorted(tracks.items(), key=lambda p: -p[0][1]):
        f = flight_list[0]
        label = LABEL[angle] if group != "основная" else f"{angle:+d}°" if angle else "0°"
        params = dict(color=COLOR[angle], label=label, lw=2.3, ls=STYLE[angle])
        if angles:
            window, _ = lift_window(f)
            w = f[window & f.basis_valid.eq(1) & f.drag.gt(0)]
            if angle:
                a.plot(w.t, w.offset_deg, **params)
            b.plot(w.t, w.lift_up / w.drag, **params)
        else:
            a.plot(f.t, f.altitude * .001, **params)
            a.scatter(200, np.interp(200, f.t, f.altitude) * .001, c=COLOR[angle],
                      s=31, edgecolors="white", linewidths=.7, zorder=5)
            b.plot(f.t, f.g_force, **params)
    for ax in (a, b):
        ax.set_xlim(left=0)
    h, labels = b.get_legend_handles_labels()
    fig.legend(h, labels, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1),
               ncol=3, fontsize=13, handlelength=3.0, labelcolor=ink)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=210, facecolor="white")
    plt.close(fig)


def write_series_tables(df, summary, output):
    for suffix, table in [("runs", df), ("summary", summary), ("forecast", forecast_check(df))]:
        save_table(table, output.with_name(output.stem + "_" + suffix + ".csv"))


def write_results(frames, output, detailed):
    df, summary, tracks = analyze(frames)
    if not tracks:
        raise ValueError("Нет полных спусков в выбранных группах. Проверьте первичный протокол.")
    plot_tracks(tracks, output)
    if detailed:
        plot_tracks(tracks, output.with_name(output.stem + "_angles.png"), angles=True)
        write_series_tables(df, summary, output)
    print(f"Прошли исходный отбор {int(df.valid.sum())} из {len(df)}.")
    cols = ["group", "angle", *METRICS]
    print(df[cols].round(4).to_string(index=False))
    primary = df[df.valid].groupby("angle", sort=False)[list(METRICS)].mean()
    if {0, 20}.issubset(primary.index):
        change = 100 * (primary.loc[20, "dip_g"] / primary.loc[0, "dip_g"] - 1)
        altitude = primary.loc[20, "h200_km"] - primary.loc[0, "h200_km"]
        print(f"+20° относительно 0°. Первый пик {change:+.2f}%, высота через 200 с {altitude:+.3f} км.")
    if (df.angle == -20).any() and not (df.valid & df.angle.eq(-20)).any():
        print("При −20° нет зачётных спусков. Совпадение с диапазонами рассматривается отдельно.")


# Восстановление движения по двум пробным записям. Модель вращающегося Кербина.
MU, R, OMEGA = MU_KERBIN, R_KERBIN, OMEGA_KERBIN
RUNS = {"+20": "5b33a164", "0": "670d8c9c"}

def pilot_flights(raw):
    flights = {}
    for name, prefix in RUNS.items():
        f = raw[raw.run_id.str.startswith(prefix)].reset_index(drop=True)
        f = f.loc[f.index[f.event == "начало спуска"][0]:]
        f = f[(f.altitude < H_ATM) & (f.altitude > H_END - 100)].reset_index(drop=True)
        f["t"] = f.ut - f.ut.iloc[0]
        f["gamma"] = np.arctan2(f.vertical_speed, f.horizontal_speed)
        flights[name] = f
    return flights


class Table:
    """Кусочно-линейная функция. log=True: интерполяция и экстраполяция ln y."""

    def __init__(self, x, y, log=False):
        self.x, self.log = [float(v) for v in x], log
        self.y = [math.log(v) if log else float(v) for v in y]

    def __call__(self, q):
        x, y = self.x, self.y
        if not self.log:
            if q <= x[0]:
                return y[0]
            if q >= x[-1]:
                return y[-1]
        i = min(max(bisect_right(x, q), 1), len(x) - 1)
        v = y[i-1] + (y[i] - y[i-1]) * (q - x[i-1]) / (x[i] - x[i-1])
        return math.exp(v) if self.log else v


def tables(f, dlnv=.02, dh=200., stat="median", kind="linear", lag=0., drag="V,rhoV"):
    """Таблицы одного полёта. lag (с): на сколько сила прочитана раньше h и V."""
    a = f[(f.altitude < 69e3) & (f.density > 0)].copy()
    force = np.interp(a.t + lag, a.t, a.drag)
    a["cda"] = 2 * force / (a.density * a.speed**2)
    x = np.log(a.density * a.speed)
    out = {"s": lambda _: 1.}
    if drag == "V,rhoV":
        # Участок почти постоянной скорости: от входа до ρV = 1 кг/(м²·с).
        leg = a[(a.t < 60) & (x < .05)]
        e = leg.groupby(np.floor(x[leg.index] / .25)).cda.median()
        nodes = (e.index.to_numpy() + .5) * .25
        ref = np.interp(0, nodes, e)
        table = Table(np.r_[nodes[nodes < 0], 0], np.r_[e.to_numpy()[nodes < 0] / ref, 1])
        out["s"] = lambda rv: table(math.log(rv)) if rv > 0 else table.y[0]
        a["cda"] /= [out["s"](v) for v in a.density * a.speed]
    a["k"] = a.lift_up / a.drag
    g = a.groupby(np.floor(np.log(a.speed) / dlnv))[["speed", "cda", "k", "mass"]].agg(stat)
    g = g.reset_index(drop=True).sort_values("speed").drop_duplicates("speed")
    for c in ("cda", "k", "mass"):
        x, y = g.speed.to_numpy(), g[c].to_numpy()
        if kind == "pchip":
            from scipy.interpolate import PchipInterpolator
            fine = np.linspace(x[0], x[-1], 3000)
            x, y = fine, PchipInterpolator(x, y)(fine)
        elif kind == "nearest":
            mid = (x[1:] + x[:-1]) / 2
            x, y = np.ravel(np.column_stack((np.r_[x[0], mid + 1e-6], np.r_[mid, x[-1] + 1]))), np.repeat(y, 2)
        out[c] = Table(x, y)
    b = a.groupby(np.floor(a.altitude / dh)).agg(h=("altitude", "mean"), rho=("density", "mean"))
    out["rho"] = Table(b.h, b.rho, log=True)
    return out


def start_of(f):
    s = f.iloc[0]
    return float(s.speed), float(s.gamma), float(s.altitude)


def forces(tab, k, v, h, cda_scale=1.):
    """Торможение D (м/с²), качество k и скоростной напор q."""
    if h >= H_ATM:
        return 0., 0., 0.
    rho = tab["rho"](h)
    q = .5 * rho * v * v
    return q * cda_scale * tab["cda"](v) * tab["s"](rho*v) / tab["mass"](v), k(v, q), q


def fly(start, tab, k, dt=.05, t_max=4000., cda_scale=1.):
    """Возвращает массив строк t, V, γ, h, n, q. k — функция k(V, q)."""
    def force(v, h):
        return forces(tab, k, v, h, cda_scale)

    def rhs(v, gam, h):
        r = R + h
        d, kk, _ = force(v, h)
        g = MU / (r * r) - OMEGA**2 * r
        s, c = math.sin(gam), math.cos(gam)
        return -d - g*s, (kk*d - (g - v*v/r)*c)/v + 2*OMEGA, v*s

    y, t, rows = tuple(start), 0., []
    while True:
        d, kk, q = force(y[0], y[2])
        rows.append((t, *y, d * math.hypot(1, kk) / G0, q))
        if y[2] <= H_END or t >= t_max:
            return np.array(rows)
        a = rhs(*y)
        b = rhs(*(u + dt/2*w for u, w in zip(y, a)))
        c = rhs(*(u + dt/2*w for u, w in zip(y, b)))
        e = rhs(*(u + dt*w for u, w in zip(y, c)))
        y = tuple(u + dt/6*(p + 2*q_ + 2*r_ + s_) for u, p, q_, r_, s_ in zip(y, a, b, c, e))
        t += dt


MODEL_METRICS = ("dip_g", "dip_km", "hump1_g", "hump2_g", "peak_g", "climb_km", "h200_km", "t5_s", "q_max_kPa")


def metrics(o):
    """Одинаковые показатели для расчёта и телеметрии (столбцы t, V, γ, h, n, q)."""
    t, _, gam, h, n, q = o.T
    # Первое погружение — до локального минимума n, затем два горба торможения.
    first = np.argmax(np.where((h > 30e3) & (t < 160), n, 0))
    up = np.flatnonzero((gam > 0) & (h < 69e3))
    climb = (h[up[0]:].max() - h[:up[0]+1].min())/1e3 if len(up) else 0.
    late = np.arange(len(t)) > first
    zone = lambda lo, hi: n[late & (h > lo) & (h < hi)].max(initial=0.)
    i = np.flatnonzero(h <= H_END)
    t5 = t[-1] if not len(i) else np.interp(-H_END, -h[i[0]-1:i[0]+1], t[i[0]-1:i[0]+1])
    return dict(dip_g=n[first], dip_km=h[first]/1e3, hump1_g=zone(18.5e3, 24e3), hump2_g=zone(14e3, 17.2e3),
                peak_g=n.max(), climb_km=climb, h200_km=np.interp(200, t, h)/1e3, t5_s=t5, q_max_kPa=q.max()/1e3)


def measured(f):
    return metrics(np.column_stack((f.t, f.speed, f.gamma, f.altitude, f.g_force, .5*f.density*f.speed**2)))


def cases(flights, dt=.05, **opt):
    """Полный набор: воспроизведения, прогноз 0° по полёту +20° и мысленные опыты."""
    p, z = (tables(flights[m], **opt) for m in ("+20", "0"))
    kp, off = (lambda v, q: p["k"](v)), (lambda v, q: 0.)
    s, s0 = start_of(flights["+20"]), start_of(flights["0"])
    return {"+20 воспроизведение": fly(s, p, kp, dt),
            "0 воспроизведение": fly(s0, z, off, dt),
            "0 по таблицам +20": fly(s0, p, off, dt),
            "0 плюс k от +20": fly(s, z, kp, dt),
            "-20 симметричный": fly(s, p, lambda v, q: -p["k"](v), dt)}


def k_models(p, flights):
    """Поведение подъёмной силы после потери ориентации: главная неизвестная прогноза."""
    f = flights["+20"]
    a = f[f.density > 0]
    held = float((a.lift_up/a.drag)[(a.t > 400) & (a.t < 430)].median())
    v_loss = float(np.interp(432, a.t, a.speed))
    v_back = 330.
    return {"по скорости, как +20": lambda v, q: -p["k"](v),
            "срыв при q>10 кПа": lambda v, q: -(p["k"](max(v, v_loss)) if q < 1e4 else p["k"](min(v, 950.))),
            "ориентация удержана": lambda v, q: -(held if v_back < v < v_loss else p["k"](v)),
            "после срыва k=0": lambda v, q: -(0. if v_back < v < v_loss else p["k"](v))}


def cmd_predict(flights, output=None):
    """Полный перебор источников неопределённости для −20°."""
    p, z = tables(flights["+20"]), tables(flights["0"])
    s = start_of(flights["+20"])
    rows = []
    for (kn, k), c, e, m in itertools.product(k_models(p, flights).items(), (.98, 1., 1.02), (.9, 1., 1.1), ("+20", "0")):
        tab = {**p, "mass": (p if m == "+20" else z)["mass"]}
        o = fly(s, tab, lambda v, q: e*k(v, q), dt=.1, cda_scale=c)
        rows.append(dict(k_model=kn, cda=c, k_scale=e, mass_from=m, **metrics(o)))
    t = pd.DataFrame(rows)
    central = t[(t.k_model == "по скорости, как +20") & (t.cda == 1) & (t.k_scale == 1) & (t.mass_from == "+20")].iloc[0]
    out = pd.DataFrame({"center": central[list(MODEL_METRICS)].astype(float), "min": t[list(MODEL_METRICS)].min(), "max": t[list(MODEL_METRICS)].max()})
    print(out.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nЦентральные CdA, k, масса; разные модели срыва:")
    print(t[(t.cda == 1) & (t.k_scale == 1) & (t.mass_from == "+20")].drop(columns=["cda", "k_scale", "mass_from"]).round(3).to_string(index=False))
    if output:
        out.to_csv(output, index_label="metric", float_format="%.4f")


def write_model_table(trials, path):
    model = {f"{a} телеметрия": measured(f) for a, f in trials.items()}
    model.update({k: metrics(v) for k, v in cases(trials).items()})
    save_table(pd.DataFrame.from_dict(model, orient="index").rename_axis("case").reset_index(), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="пять графиков и пять таблиц")
    mode.add_argument("--predict", action="store_true", help="72 варианта прогноза для −20°")
    mode.add_argument("--earth", action="store_true", help="только расчёт Земли")
    parser.add_argument("--csv", type=Path, default=DATA, help="новая серия с журналом")
    args = parser.parse_args()
    if args.earth:
        OUT.mkdir(exist_ok=True)
        return plot_earth(OUT / "graphics.png")
    old, frames = read_flights(args.csv)
    if (args.all or args.predict) and old.empty:
        parser.error("Для полного расчёта нужен исходный сборный CSV с пробными полётами.")
    original = args.csv.resolve() == DATA.resolve()
    if original and not args.all and not args.predict:
        return write_results(frames, BASE / "graphics.png", False)
    folder = OUT if original else OUT / "new"
    folder.mkdir(parents=True, exist_ok=True)
    if args.predict:
        return cmd_predict(pilot_flights(old), folder / "prediction.csv")
    write_results(frames, folder / "compare.png", args.all)
    if args.all:
        print_orbits()
        print_delta_v()
        plot_earth(folder / "graphics.png")
        sensitivity(folder / "sensitivity.png")
        plot_launch(old, folder / "launch.png")
        write_model_table(pilot_flights(old), folder / "model_check.csv")


if __name__ == "__main__":
    main()
