"""Управление полётом в KSP и запись всех этапов в отдельные CSV.

Перед полётом запустите сервер kRPC в игре. Список команд доступен через python autopilot.py --help.
"""
import argparse
import csv
import difflib
import json
import math
import time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
G0 = 9.80665
SAVE_NAME = "before_entry"
PE_TOLERANCE = 1000.0  # м, допуск фактического перицентра относительно запрошенного
DEFAULT_PE_KM = {"nominal": 40.0, "ballistic": 40.0}

COLUMNS = [
    "run_id", "scenario", "ut", "mission_time", "phase", "altitude", "speed",
    "vertical_speed", "horizontal_speed", "latitude", "longitude", "g_force",
    "density", "drag", "lift_up", "lift_abs", "basis_valid", "offset_deg", "drag_cos", "trim_deg", "mass", "pitch", "heading", "roll", "apoapsis",
    "periapsis", "event",
]


def norm(vector):
    return math.sqrt(sum(value * value for value in vector))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def unit(v):
    m = norm(v)
    if not math.isfinite(m) or m < 1e-9:
        return None
    return tuple(x/m for x in v)


def flow_basis(position, velocity):
    """Единичная скорость и нормаль вверх. У вертикали нормаль неопределённа."""
    h, up = unit(velocity), unit(position)
    if h is None or up is None or norm(velocity) < 50:
        return None
    c = dot(up, h)
    if abs(c) > 0.995:
        return None
    n = unit(tuple(u-c*x for u, x in zip(up, h)))
    return (h, n) if n else None


def target(basis, trim_deg):
    h, n = basis
    a = math.radians(trim_deg)
    return tuple(-math.cos(a)*x + math.sin(a)*y for x, y in zip(h, n))


def aero_sample(v, frame, force, drag):
    """Проекции полной аэродинамической силы в системе вращающейся планеты."""
    basis = flow_basis(v.position(frame), v.velocity(frame))
    invalid = (0.0, 0.0, 0, 0.0, 0.0)
    if not basis:
        return invalid
    h, n = basis
    nose = unit(v.direction(frame))
    if not nose:
        return invalid
    # В новых версиях kRPC боковая сила выделена из Flight.lift.
    # Вычитаем продольную часть без привязки к крену аппарата.
    axial = dot(force, h)
    normal = tuple(f - axial*x for f, x in zip(force, h))
    angle = math.degrees(math.acos(max(-1, min(1, -dot(h, nose)))))
    cos_d = dot(drag, h)/norm(drag) if norm(drag) else 0.0
    return dot(normal, n), norm(normal), 1, angle, cos_d


def shutdown(v):
    for action in (lambda: setattr(v.control, "throttle", 0.0),
                   lambda: disengage(v.auto_pilot)):
        try:
            action()
        except Exception as exc:
            print(f"Проверьте управление вручную: {exc}")


class Telemetry:
    """Добавляет строки в общий CSV. run_id отделяет повторные запуски."""

    columns = COLUMNS

    def __init__(self, conn, path, scenario=""):
        self.conn = conn
        self.vessel = conn.space_center.active_vessel
        self.flight = self.vessel.flight(self.vessel.orbit.body.reference_frame)
        self.path = path
        self.scenario = scenario
        self.run_id = uuid4().hex
        self.last_ut = None
        self.trim_deg = 0.0
        self.file = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+", newline="", encoding="utf-8")
        try:
            self.file.seek(0)
            header = next(csv.reader(self.file), None)
            if header is not None and header != self.columns:
                raise ValueError(f"{self.path}: другой формат CSV. Укажите новый путь через --csv.")
            self.file.seek(0, 2)
            self.writer = csv.writer(self.file)
            if header is None:
                self.writer.writerow(self.columns)
                self.file.flush()
        except BaseException:
            self.file.close()
            raise
        return self

    def __exit__(self, *_):
        self.file.close()
        if self.last_ut is not None:
            print(f"Телеметрия сохранена: {self.path} (запуск {self.run_id[:8]})")

    def log(self, phase, event=""):
        ut = self.conn.space_center.ut
        if not event and self.last_ut is not None and ut - self.last_ut < 0.1:
            return
        f, v = self.flight, self.vessel
        met = v.met
        drag = f.drag
        up, magnitude, valid, offset, cos_d = (0.0, 0.0, 0, 0.0, 0.0)
        if phase == "entry":
            up, magnitude, valid, offset, cos_d = aero_sample(
                v, v.orbit.body.reference_frame, f.aerodynamic_force, drag)
        self.writer.writerow([
            self.run_id, self.scenario, round(ut, 3), round(met, 3), phase,
            round(f.mean_altitude, 1), round(f.speed, 2), round(f.vertical_speed, 2),
            round(f.horizontal_speed, 2), round(f.latitude, 5), round(f.longitude, 5),
            round(f.g_force, 3), f.atmosphere_density, round(norm(drag), 3),
            round(up, 3), round(magnitude, 3), valid, round(offset, 3),
            round(cos_d, 5), self.trim_deg, round(v.mass, 1), round(f.pitch, 2),
            round(f.heading, 2), round(f.roll, 2), round(v.orbit.apoapsis_altitude, 1),
            round(v.orbit.periapsis_altitude, 1), event,
        ])
        self.file.flush()
        self.last_ut = ut
        if event:
            print(f"[{met:8.1f} с] {event}")


# Автопилот и орбитальные манёвры

def engage(ap):
    """Включить автопилот."""
    if callable(getattr(type(ap), "engage", None)):
        ap.engage()
    else:
        ap.engaged = True


def disengage(ap):
    """Выключить автопилот."""
    if callable(getattr(type(ap), "disengage", None)):
        ap.disengage()
    else:
        ap.engaged = False


def autostage(vessel, tm, phase, min_stage=2):
    """Сбросить ступень, если у работающих двигателей кончилось топливо.

    Ниже min_stage не идём: дальше только отстрел приборного отсека и парашют.
    """
    engines = [e for e in vessel.parts.engines if e.active]
    if not any(e.has_fuel for e in engines):
        if vessel.control.current_stage <= min_stage:
            raise RuntimeError("Нет тяги на последней разрешённой ступени. Проверьте двигатели и топливо.")
        vessel.control.activate_next_stage()
        tm.log(phase, "разделение ступени")
        time.sleep(1.0)


def burn_time(vessel, dv):
    """Время работы двигателя для импульса dv (формула Циолковского)."""
    thrust = vessel.available_thrust
    isp = vessel.specific_impulse * G0
    if thrust <= 0 or isp <= 0:
        raise RuntimeError("Нет работающего двигателя: проверь ступень и топливо.")
    m0 = vessel.mass
    m1 = m0 / math.exp(abs(dv) / isp)
    return (m0 - m1) / (thrust / isp)


def point(vessel, frame, direction):
    """Развернуть корабль в заданном направлении и дождаться разворота."""
    ap = vessel.auto_pilot
    vessel.control.sas = False
    ap.reference_frame = frame
    ap.target_direction = direction
    engage(ap)
    deadline = time.monotonic() + 60
    while True:
        time.sleep(0.1)
        if abs(ap.error) <= 1:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("За 60 с аппарат не вышел на заданное направление.")


def execute_node(sc, vessel, node, tm, phase, stage_on_empty=True):
    """Выполнить манёвр по узлу: развернуться, дождаться времени, отработать импульс."""
    dv = node.remaining_delta_v
    lead = burn_time(vessel, dv) / 2.0
    point(vessel, node.reference_frame, (0, 1, 0))
    if node.ut - lead - 15 > sc.ut:
        sc.warp_to(node.ut - lead - 15)
        point(vessel, node.reference_frame, (0, 1, 0))
    while sc.ut < node.ut - lead:
        tm.log(phase)
        time.sleep(0.05)
    tm.log(phase, f"двигатель включён, импульс {dv:.1f} м/с")
    deadline = sc.ut + max(120, 6 * lead)
    best = node.remaining_delta_v
    while True:
        if sc.ut > deadline:
            raise RuntimeError("Превышено расчётное время манёвра.")
        rem = node.remaining_delta_v
        if rem < 0.2 or rem > best + 0.5:      # выполнили или начали перелетать
            break
        best = min(best, rem)
        accel = max(vessel.available_thrust / vessel.mass, 1e-3)
        # к концу манёвра газ уменьшается, чтобы не перелететь
        vessel.control.throttle = max(0.02, min(1.0, rem / (accel * 2.0)))
        if stage_on_empty:
            autostage(vessel, tm, phase)
        tm.log(phase)
        time.sleep(0.02)
    vessel.control.throttle = 0.0
    node.remove()
    tm.log(phase, "двигатель выключен")
    # Остаток узла не измеряет фактически сообщённый импульс.
    return rem


def set_periapsis(sc, vessel, target_alt, tm, phase, tolerance=500.0):
    """Сдвинуть перицентр к target_alt (м). Оценка изменения скорости включает влияние гравитации.

    Удобнее всего делать в апоцентре: там нужен самый маленький импульс.
    """
    orbit = vessel.orbit
    pe = orbit.periapsis_altitude
    if abs(pe - target_alt) < tolerance:
        return 0.0
    lower = pe > target_alt
    point(vessel, vessel.orbital_reference_frame, (0, -1, 0) if lower else (0, 1, 0))
    v0 = vessel.orbit.speed
    start = sc.ut
    tm.log(phase, f"коррекция: перицентр {pe / 1000:.1f} -> {target_alt / 1000:.1f} км")
    while True:
        pe = vessel.orbit.periapsis_altitude
        if (lower and pe <= target_alt) or (not lower and pe >= target_alt):
            break
        if vessel.available_thrust <= 0 or sc.ut - start > 120:
            raise RuntimeError("Коррекция прервана. Проверьте тягу и орбиту.")
        accel = max(vessel.available_thrust / vessel.mass, 1e-3)
        # чем ближе к цели, тем меньше газ (в апоцентре 1 м/с сдвигает перицентр примерно на 6–7 км)
        vessel.control.throttle = max(0.01, min(1.0, abs(pe - target_alt) / (accel * 13_000.0)))
        tm.log(phase)
        time.sleep(0.02)
    vessel.control.throttle = 0.0
    dv = abs(vessel.orbit.speed - v0)
    tm.log(phase, f"коррекция выполнена: перицентр {vessel.orbit.periapsis_altitude / 1000:.1f} км, около {dv:.1f} м/с")
    return dv


def time_from_periapsis(mu, a, e, r):
    """Время от прохождения радиуса r до перицентра на эллиптической орбите (уравнение Кеплера)."""
    if not (mu > 0 and a > 0 and 0 < e < 1 and a*(1-e)-1e-5 <= r <= a*(1+e)+1e-5):
        raise ValueError("Для расчёта времени нужен пересекаемый радиус на эллиптической орбите.")
    cos_e = (1.0 - r / a) / e
    E = math.acos(max(-1.0, min(1.0, cos_e)))
    M = E - e * math.sin(E)
    return M / math.sqrt(mu / a ** 3)


def ut_at_altitude_inbound(sc, orbit, body, altitude):
    """Момент, когда корабль, приближаясь к перицентру, опустится до высоты altitude.

    Возвращает None, если перицентр выше этой высоты.
    """
    r = body.equatorial_radius + altitude
    if not 0 <= orbit.eccentricity < 1:
        raise RuntimeError("Траектория не эллиптическая. Проверьте возврат к Кербину.")
    if orbit.periapsis >= r or orbit.apoapsis < r:
        return None
    t_peri = sc.ut + orbit.time_to_periapsis
    ut = t_peri - time_from_periapsis(body.gravitational_parameter, orbit.semi_major_axis,
                                       orbit.eccentricity, r)
    return max(ut, sc.ut)


# Выведение на опорную орбиту

TARGET_ALT = 80_000        # м, высота опорной орбиты
TURN_START = 250           # м, начало разворота
TURN_END = 50_000          # м, конец разворота
TURN_SHAPE = 0.4           # <1: ракета наклоняется быстрее в начале (меньше импульс скругления)
HEADING = 90               # градусов: на восток


def launch(conn, _args, tm):
    sc = conn.space_center
    vessel = sc.active_vessel
    body = vessel.orbit.body
    mu = body.gravitational_parameter
    flight = vessel.flight(body.reference_frame)
    ap = vessel.auto_pilot

    # --- старт ---
    vessel.control.sas = False
    vessel.control.rcs = False
    vessel.control.throttle = 1.0
    engage(ap)
    ap.target_pitch_and_heading(90, HEADING)
    for n in (3, 2, 1):
        print(n)
        time.sleep(1)
    vessel.control.activate_next_stage()
    tm.log("launch", "старт")

    # --- подъём с гравитационным разворотом ---
    launch_start = sc.ut
    while vessel.orbit.apoapsis_altitude < TARGET_ALT:
        if sc.ut - launch_start > 600:
            raise RuntimeError("За 600 с не удалось достичь целевого апоцентра.")
        alt = flight.mean_altitude
        if alt < TURN_START:
            pitch = 90.0
        elif alt < TURN_END:
            pitch = 90.0 * (1.0 - ((alt - TURN_START) / (TURN_END - TURN_START)) ** TURN_SHAPE)
        else:
            pitch = 0.0
        ap.target_pitch_and_heading(pitch, HEADING)
        if vessel.orbit.apoapsis_altitude > 0.9 * TARGET_ALT:
            vessel.control.throttle = 0.25          # точная доводка апоцентра
        autostage(vessel, tm, "launch", min_stage=3)
        tm.log("launch")
        time.sleep(0.05)
    vessel.control.throttle = 0.0
    tm.log("launch", "двигатель выключен, апоцентр набран")

    # --- полёт по инерции до выхода из атмосферы ---
    while flight.mean_altitude < body.atmosphere_depth:
        if flight.vertical_speed < 0:
            raise RuntimeError("Корабль начал снижение до выхода из атмосферы.")
        tm.log("launch")
        time.sleep(0.1)

    # --- расчёт импульса скругления (уравнение vis-viva) ---
    r = vessel.orbit.apoapsis
    a1 = vessel.orbit.semi_major_axis
    v1 = math.sqrt(mu * (2.0 / r - 1.0 / a1))       # скорость в апоцентре сейчас
    v2 = math.sqrt(mu / r)                          # нужная круговая скорость
    dv = v2 - v1
    # время работы двигателя (формула Циолковского, по текущей ступени)
    F = vessel.available_thrust
    isp = vessel.specific_impulse * G0
    m0 = vessel.mass
    duration = (m0 - m0 / math.exp(dv / isp)) / (F / isp) if F > 0 and isp > 0 else 60.0
    print(f"Импульс скругления {dv:.0f} м/с, время работы {duration:.0f} с")
    tm.log("launch", f"расчёт скругления: {dv:.0f} м/с")

    # --- скругление: тяга по направлению движения, пока перицентр не выйдет из атмосферы ---
    # (без заранее рассчитанного манёвра: так работает и при смене ступени посреди импульса)
    burn_ut = sc.ut + vessel.orbit.time_to_apoapsis - duration / 2
    point(vessel, vessel.orbital_reference_frame, (0, 1, 0))
    if burn_ut - sc.ut > 10:
        sc.warp_to(burn_ut - 10)
        point(vessel, vessel.orbital_reference_frame, (0, 1, 0))
    while sc.ut < burn_ut:
        tm.log("launch")
        time.sleep(0.05)
    vessel.control.throttle = 1.0
    tm.log("launch", "скругление: двигатель включён")
    pe_goal = TARGET_ALT - 5_000
    burn_start = sc.ut
    while vessel.orbit.periapsis_altitude < pe_goal:
        if sc.ut - burn_start > max(300, 3 * duration):
            raise RuntimeError("Скругление затянулось. Проверьте орбиту.")
        if vessel.orbit.periapsis_altitude > pe_goal - 10_000:
            vessel.control.throttle = 0.3           # доводка
        autostage(vessel, tm, "launch", min_stage=3)
        tm.log("launch")
        time.sleep(0.02)
    vessel.control.throttle = 0.0
    disengage(ap)
    vessel.control.sas = True
    tm.log("launch", "на орбите")
    print(f"Орбита: {vessel.orbit.apoapsis_altitude / 1000:.1f} x "
          f"{vessel.orbit.periapsis_altitude / 1000:.1f} км")
    for _ in range(100):                             # ещё 10 с данных на орбите
        tm.log("launch")
        time.sleep(0.1)


# Перелёт и атмосферный спуск

def angle_ahead(vessel, mun, frame):
    """На сколько радиан Муна впереди корабля по ходу движения (0..2π)."""
    rv = vessel.position(frame)
    vv = vessel.velocity(frame)
    rm = mun.position(frame)
    cos_a = sum(a * b for a, b in zip(rv, rm)) / (norm(rv) * norm(rm))
    ang = math.acos(max(-1.0, min(1.0, cos_a)))
    # Радиальная скорость на слегка эллиптической орбите не задаёт направление отсчёта.
    ahead = dot(rm, vv) - dot(rm, rv)*dot(vv, rv)/dot(rv, rv) > 0
    return (ang if ahead else -ang) % (2 * math.pi)


def transfer(conn, args, tm):
    sc = conn.space_center
    vessel = sc.active_vessel
    kerbin = vessel.orbit.body
    mun = sc.bodies["Mun"]
    mu = kerbin.gravitational_parameter
    R = kerbin.equatorial_radius

    if not args.skip_transfer:
        if vessel.orbit.periapsis_altitude < kerbin.atmosphere_depth:
            raise SystemExit("Корабль не на орбите: сначала запустите команду launch.")
        # 1. Момент разгона: корабль между Кербином и Муной -> апоцентр с противоположной стороны
        frame = kerbin.non_rotating_reference_frame
        w_v = 2 * math.pi / vessel.orbit.period
        w_m = 2 * math.pi / mun.orbit.period
        t_align = angle_ahead(vessel, mun, frame) / (w_v - w_m)
        if t_align < 120:  # запас для разворота и первой половины импульса
            t_align += 2 * math.pi / (w_v - w_m)
        ut_burn = sc.ut + t_align
        # 2. Импульс по уравнению vis-viva
        r = vessel.orbit.radius_at(ut_burn)
        a_now = vessel.orbit.semi_major_axis
        a_new = (r + R + args.apoapsis_km * 1000) / 2
        dv = math.sqrt(mu * (2 / r - 1 / a_new)) - math.sqrt(mu * (2 / r - 1 / a_now))
        print(f"Разгон через {t_align / 60:.1f} мин, импульс {dv:.0f} м/с (расчёт vis-viva)")
        node = vessel.control.add_node(ut_burn, prograde=dv)
        tm.log("transfer", f"узел разгона: {dv:.0f} м/с")
        residual = execute_node(sc, vessel, node, tm, "transfer")
        if residual > 1:
            raise RuntimeError(f"Остаток манёвра {residual:.2f} м/с. Проверьте орбиту.")
        apo = vessel.orbit.apoapsis_altitude
        err = (apo - args.apoapsis_km * 1000) / (args.apoapsis_km * 1000) * 100
        print(f"Апоцентр: {apo / 1000:.0f} км (цель {args.apoapsis_km:.0f} км, {err:+.1f} %), "
              f"период {vessel.orbit.period / 3600:.2f} ч")
        tm.log("transfer", f"апоцентр {apo / 1000:.0f} км")
        if vessel.orbit.next_orbit is not None:
            raise RuntimeError("Ожидается смена сферы влияния. Проверьте траекторию до коррекции.")

    # 3. Полёт к апоцентру и коррекция перицентра (как коррекция 6 марта 1968)
    wait = vessel.orbit.time_to_apoapsis - 60
    if wait > 0:
        sc.warp_to(sc.ut + wait)
    tm.log("transfer", "в апоцентре")
    dv_corr = set_periapsis(sc, vessel, args.periapsis_km * 1000, tm, "transfer")
    print(f"Коррекция: около {dv_corr:.1f} м/с, "
          f"перицентр {vessel.orbit.periapsis_altitude / 1000:.1f} км")
    disengage(vessel.auto_pilot)
    vessel.control.sas = True
    for _ in range(20):
        tm.log("transfer")
        time.sleep(0.1)
    check_periapsis(vessel, args.periapsis_km * 1000)
    if vessel.orbit.periapsis_altitude >= kerbin.atmosphere_depth:
        raise RuntimeError("После коррекции вход в атмосферу невозможен. Проверьте орбиту.")
    sc.save(SAVE_NAME)
    print(f"Игра сохранена: {SAVE_NAME}.sfs")


KSC_LAT, KSC_LON = -0.0972, -74.5577        # стартовый стол KSC


def distance_km(lat1, lon1, lat2, lon2, radius_m):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    c = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    return radius_m * math.acos(max(-1.0, min(1.0, c))) / 1000


def check_periapsis(vessel, target_m):
    pe = vessel.orbit.periapsis_altitude
    if not math.isfinite(pe) or abs(pe - target_m) > PE_TOLERANCE:
        raise RuntimeError(f"Перицентр {pe/1000:.2f} км, цель {target_m/1000:g} км. "
                           "Проверьте --periapsis-km или подготовьте общее сохранение заново.")


def reentry(conn, args, tm):
    target_km = args.periapsis_km
    if target_km is None:
        target_km = DEFAULT_PE_KM[args.mode]
    pe_target = target_km * 1000
    sc = conn.space_center
    vessel = sc.active_vessel
    body = vessel.orbit.body
    atm = body.atmosphere_depth
    R = body.equatorial_radius
    VS = sc.VesselSituation

    # Все спуски используют одну орбиту из сохранения before_entry.
    vessel.control.throttle = 0.0
    if not args.load and tm.flight.mean_altitude > atm + 200_000:
        set_periapsis(sc, vessel, pe_target, tm, "entry", tolerance=PE_TOLERANCE)
    check_periapsis(vessel, pe_target)
    if vessel.orbit.periapsis_altitude >= atm:
        raise RuntimeError("Траектория не пересекает атмосферу.")
    print(f"Перицентр: {vessel.orbit.periapsis_altitude / 1000:.1f} км")

    # 2. Перемотать время до высоты ~100 км
    if tm.flight.mean_altitude > atm + 30_000:
        ut = ut_at_altitude_inbound(sc, vessel.orbit, body, atm + 30_000)
        if ut is None:
            raise RuntimeError("Не найден момент подхода к атмосфере.")
        if ut > sc.ut:
            sc.warp_to(ut)

    # 3. Отделить всё, где есть двигатели (блок Д, если остался, и приборный отсек),
    #    пока не останется одна капсула. Не больше трёх нажатий — на случай ошибки в ступенях.
    if not args.no_separation:
        for _ in range(3):
            if not vessel.parts.engines:
                break
            if vessel.control.current_stage <= 1:
                raise RuntimeError("Автоотделение остановлено перед последней ступенью. Проверьте корабль.")
            vessel.control.activate_next_stage()
            time.sleep(1.0)
            vessel = sc.active_vessel
            tm.vessel, tm.flight = vessel, vessel.flight(body.reference_frame)
            tm.log("entry", "отделение приборного отсека" if not vessel.parts.engines else "отделение ступени")
        if vessel.parts.engines:
            raise RuntimeError("После трёх отделений остались двигатели. Проверьте ступени.")
    tm.trim_deg = args.trim_deg if args.mode == "nominal" else 0.0
    tm.log("entry", "начало спуска")
    flight = tm.flight
    ap = vessel.auto_pilot

    # 4. Ориентация
    frame = body.reference_frame
    vessel.control.sas = False
    ap.reference_frame = frame

    def steer():
        velocity = vessel.velocity(frame)
        basis = flow_basis(vessel.position(frame), velocity)
        if basis:
            ap.target_direction = target(basis, tm.trim_deg)
        elif unit(velocity) and norm(velocity) > 1:
            ap.target_direction = tuple(-x for x in unit(velocity))

    steer()
    engage(ap)
    tm.log("entry", f"отклонение от ретрограда {tm.trim_deg:g}°")

    # 5. Спуск
    inside, passes, apo_done, chute = False, 0, False, False
    peak_g, peak_alt = 0.0, 0.0
    while True:
        sit = vessel.situation
        if sit in (VS.landed, VS.splashed):
            tm.log("entry", "посадка" if sit == VS.landed else "приводнение")
            break
        if not chute:
            steer()
        alt = flight.mean_altitude
        if alt < atm and not inside:
            inside, passes = True, passes + 1
            tm.log("entry", f"вход в атмосферу №{passes}")
        elif alt >= atm and inside:
            inside = False
            tm.log("entry", "выход из атмосферы")
            ut_next = ut_at_altitude_inbound(sc, vessel.orbit, body, atm + 5_000)
            if ut_next is not None and ut_next - sc.ut > 60:
                sc.warp_to(ut_next)
                steer()
                engage(ap)
                continue
        g = flight.g_force
        if not chute and 5000 <= alt < atm and g > peak_g:
            peak_g, peak_alt = g, alt
        if args.mode == "ballistic" and passes and not apo_done and alt < 15_000:
            tm.log("entry", "АПО: условная отметка исторического события")
            apo_done = True
        if not chute and alt < 5_000 and flight.speed < 300:
            disengage(ap)
            vessel.control.parachutes = True
            tm.log("entry", "парашют")
            chute = True
        tm.log("entry")
        time.sleep(0.05)

    dist = distance_km(flight.latitude, flight.longitude, KSC_LAT, KSC_LON, R)
    print(f"\nСценарий: {args.mode}")
    print(f"  Входов в атмосферу: {passes}")
    print(f"  Пиковая перегрузка: {peak_g:.2f} g на высоте {peak_alt / 1000:.1f} км")
    print(f"  Место посадки: {flight.latitude:.3f}°, {flight.longitude:.3f}°, {dist:.0f} км от KSC")


# Проверка установленной версии kRPC

EXPECTED_CONSTANTS = {  # значения для расчётов Кербина в ksp_graphics.py
    "gravitational_parameter": 3.5316e12,
    "equatorial_radius": 600_000.0,
    "atmosphere_depth": 70_000.0,
}


def check_game(conn):
    print("kRPC сервер:", conn.krpc.get_status().version)
    sc = conn.space_center
    kerbin = sc.bodies["Kerbin"]
    mun = sc.bodies["Mun"]
    real = {
        "gravitational_parameter": kerbin.gravitational_parameter,
        "equatorial_radius": kerbin.equatorial_radius,
        "atmosphere_depth": kerbin.atmosphere_depth,
    }
    print("\nКонстанты Кербина (игра / в расчёте):")
    for key, value in real.items():
        diff = abs(value - EXPECTED_CONSTANTS[key]) / EXPECTED_CONSTANTS[key] * 100
        print(f"  {key:<24} {value:>16.6g}  {EXPECTED_CONSTANTS[key]:>16.6g}  ({diff:.3f} %)")
    print(f"  период вращения          {kerbin.rotational_period:>16.3f} с")
    print(f"  скорость вращения        {kerbin.rotational_speed:>16.6g} рад/с")
    print(f"  плотность у поверхности  {kerbin.density_at(0):>16.4f} кг/м^3")
    print(f"  плотность на 40 км       {kerbin.density_at(40_000):>16.6f} кг/м^3")
    print(f"  орбита Муны              {mun.orbit.semi_major_axis / 1000:>16.0f} км, "
          f"период {mun.orbit.period / 3600:.1f} ч")
    try:
        v = sc.active_vessel
        print(f"\nАктивный корабль: {v.name}, масса {v.mass / 1000:.2f} т, "
              f"тяга {v.available_thrust / 1000:.0f} кН, ступень {v.control.current_stage}")
    except Exception:
        print("\nАктивного корабля нет (это нормально, если ты в космоцентре).")
    print(f"\nПервая космическая на 80 км: {math.sqrt(real['gravitational_parameter'] / (real['equatorial_radius'] + 80_000)):.0f} м/с")


API_FIELDS = {
    "space_center": ["active_vessel", "bodies", "ut", "warp_to", "save", "load", "VesselSituation"],
    "body": ["reference_frame", "non_rotating_reference_frame", "gravitational_parameter",
             "equatorial_radius", "atmosphere_depth", "rotational_period", "rotational_speed",
             "density_at", "orbit", "position"],
    "orbit": ["body", "apoapsis", "apoapsis_altitude", "periapsis", "periapsis_altitude",
              "semi_major_axis", "eccentricity", "period", "time_to_apoapsis",
              "time_to_periapsis", "radius_at", "speed", "next_orbit"],
    "vessel": ["name", "mass", "available_thrust", "specific_impulse", "met", "orbit", "flight",
               "parts", "control", "auto_pilot", "situation", "orbital_reference_frame",
               "position", "velocity", "direction"],
    "parts": ["engines"],
    "engine": ["active", "has_fuel"],
    "control": ["sas", "rcs", "throttle", "activate_next_stage", "add_node",
                "parachutes", "current_stage"],
    "auto_pilot": ["target_pitch_and_heading", "reference_frame", "target_direction", "error"],
    "flight": ["mean_altitude", "speed", "vertical_speed", "horizontal_speed", "latitude",
               "longitude", "g_force", "atmosphere_density", "drag", "aerodynamic_force", "pitch",
               "heading", "roll"],
    "node": ["reference_frame", "remaining_delta_v", "remove", "ut"],
    "VesselSituation": ["landed", "splashed"],
}


def check_api_fields(label, obj, names, problems):
    have = [n for n in dir(obj) if not n.startswith("_")]
    for n in names:
        if n not in have:
            near = difflib.get_close_matches(n, have, n=3, cutoff=0.5)
            problems.append(f"  {label}.{n} — нет; похоже: {', '.join(near) or '—'}")


def check_api(conn, krpc):
    print("kRPC сервер:", conn.krpc.get_status().version, "| клиент:", getattr(krpc, "__version__", "?"))
    sc = conn.space_center
    v = sc.active_vessel
    body = v.orbit.body
    problems = []
    check_api_fields("space_center", sc, API_FIELDS["space_center"], problems)
    check_api_fields("body", body, API_FIELDS["body"], problems)
    check_api_fields("orbit", v.orbit, API_FIELDS["orbit"], problems)
    check_api_fields("vessel", v, API_FIELDS["vessel"], problems)
    check_api_fields("parts", v.parts, API_FIELDS["parts"], problems)
    engines = v.parts.engines
    if engines:
        check_api_fields("engine", engines[0], API_FIELDS["engine"], problems)
    check_api_fields("control", v.control, API_FIELDS["control"], problems)
    ap = v.auto_pilot
    check_api_fields("auto_pilot", ap, API_FIELDS["auto_pilot"], problems)
    methods = all(callable(getattr(type(ap), name, None)) for name in ("engage", "disengage"))
    if not (methods or "engaged" in dir(ap)):
        problems.append("  auto_pilot: нет пары engage()/disengage() или свойства engaged")
    check_api_fields("flight", v.flight(body.reference_frame), API_FIELDS["flight"], problems)
    if not problems:
        f = v.flight(body.reference_frame)
        drag = unit(f.drag)
        velocity = unit(v.velocity(body.reference_frame))
        if f.speed >= 50 and drag and velocity and norm(f.drag) > 1:
            if dot(drag, velocity) > -0.95:
                problems.append("  Сопротивление не противоположно скорости. Проверьте оси.")
        else:
            print("Проверка направления сопротивления отложена до анализа спуска.")
    if hasattr(sc, "VesselSituation"):
        check_api_fields("VesselSituation", sc.VesselSituation, API_FIELDS["VesselSituation"], problems)
    # Проверяем интерфейс, не создавая узел на стартовом столе.
    if hasattr(sc, "Node"):
        check_api_fields("node", sc.Node, API_FIELDS["node"], problems)
    else:
        problems.append("  нет SpaceCenter.Node")
    if problems:
        print("Замечания проверки kRPC:")
        print("\n".join(problems))
        raise SystemExit(1)
    else:
        print("Проверены доступные поля API. Манёвры и работа механизмов требуют проверки в полёте.")


# Дополнительные поля телеметрии kRPC

XYZ = ("x", "y", "z")
AXES = ("pitch_pos", "roll_pos", "yaw_pos", "pitch_neg", "roll_neg", "yaw_neg")
EXT_FIELDS = {  # поле: имена составляющих, () — одно число
    "ut": (), "altitude": (), "speed": (), "vertical_speed": (), "g_force": (), "density": (),
    "q": (), "mach": (), "t_air": (), "p_air": (), "aoa": (), "sideslip": (),
    "force": XYZ, "drag": XYZ, "lift": XYZ, "side": XYZ,
    "pos": XYZ, "vel": XYZ, "nose": XYZ, "rot": ("x", "y", "z", "w"), "omega": XYZ,
    "mass": (), "inertia": ("pitch", "roll", "yaw"),
    "torque": AXES, "torque_wheels": AXES, "torque_rcs": AXES,
    "ctl_pitch": (), "ctl_yaw": (), "ctl_roll": (), "rcs": (), "sas": (),
    "ap_error": (), "ap_attitude_error": ("pitch", "yaw", "roll"), "ap_target": XYZ,
    "warp_mode": (), "warp_rate": (), "warp_physics": (), "charge": (), "ablator": (),
}
NEEDS_AUTOPILOT = {"ap_error", "ap_attitude_error"}  # до включения автопилота сервер отвечает ошибкой
REQUIRED_KRPC = "0.7.0"
OPTIONAL_ON_CHECK = NEEDS_AUTOPILOT | {"ap_target", "charge", "ablator", "aoa", "sideslip"}
EXT_COLUMNS = [f"x_{name}" + (f"_{part}" if part else "")
               for name, parts in EXT_FIELDS.items() for part in (parts or ("",))]
WIDE_COLUMNS = COLUMNS + EXT_COLUMNS
AP_SETTINGS = ("update_mode", "auto_tune", "time_to_peak", "overshoot", "max_angular_velocity",
               "target_smoothing_time", "soft_start_time", "stopping_angle_threshold",
               "stopping_velocity_threshold", "pitch_yaw_attenuation_angle", "roll_attenuation_angle",
               "roll_start_angle", "roll_engage_angle", "target_roll",
               "pitch_pid_gains", "yaw_pid_gains", "roll_pid_gains")


def ext_calls(sc, vessel, frame):
    """Вызовы kRPC 0.7.0 для потоков: функция и аргументы. Только чтение."""
    flight, control, ap = vessel.flight(frame), vessel.control, vessel.auto_pilot
    resources = vessel.resources

    def prop(obj, **names):
        return {key: (getattr, obj, name) for key, name in names.items()}

    return {
        **prop(sc, ut="ut", warp_mode="warp_mode", warp_rate="warp_rate", warp_physics="physics_warp_factor"),
        **prop(flight, altitude="mean_altitude", speed="speed", vertical_speed="vertical_speed",
               g_force="g_force", density="atmosphere_density", q="dynamic_pressure", mach="mach",
               t_air="static_air_temperature", p_air="static_pressure", aoa="angle_of_attack",
               sideslip="sideslip_angle", force="aerodynamic_force", drag="drag", lift="lift", side="side_force"),
        **prop(vessel, mass="mass", inertia="moment_of_inertia", torque="available_torque",
               torque_wheels="available_reaction_wheel_torque", torque_rcs="available_rcs_torque"),
        **prop(control, ctl_pitch="pitch", ctl_yaw="yaw", ctl_roll="roll", rcs="rcs", sas="sas"),
        **prop(ap, ap_error="error", ap_attitude_error="attitude_error", ap_target="target_direction"),
        "pos": (vessel.position, frame), "vel": (vessel.velocity, frame), "nose": (vessel.direction, frame),
        "rot": (vessel.rotation, frame), "omega": (vessel.angular_velocity, frame),
        "charge": (resources.amount, "ElectricCharge"), "ablator": (resources.amount, "Ablator"),
    }


def cells(value, count):
    """Развернуть значение потока в ячейки CSV. Нет значения — пустые ячейки, не нули."""
    flat = []

    def walk(item):
        if isinstance(item, (tuple, list)):
            for part in item:
                walk(part)
        elif hasattr(item, "name"):
            flat.append(item.name)
        elif isinstance(item, bool):
            flat.append(int(item))
        elif isinstance(item, float):
            flat.append(f"{item:.8g}" if abs(item) < 1e5 else f"{item:.12g}")
        else:
            flat.append(item)

    if value is not None:
        walk(value)
    return flat if len(flat) == count else [""] * count


class StreamRecorder:
    """Последний полный срез потоков.

    Копируем значения после обработки сообщения клиента. Метка x_ut относится к
    потокам. Базовые поля читаются отдельно, и их ut может отличаться от x_ut.
    """

    def __init__(self, conn, vessel, frame):
        self.values, self.frame, self.updates, self.problems = {}, {}, 0, {}
        conn.add_stream_update_callback(self._publish)
        for name, (func, *args) in ext_calls(conn.space_center, vessel, frame).items():
            try:
                stream = conn.add_stream(func, *args)
                stream.add_end_callback(lambda exc, name=name: self._ended(name, exc))
                stream.add_callback(lambda value, name=name: self.values.__setitem__(name, value))
            except Exception as exc:
                self._ended(name, exc)

    def _ended(self, name, exc):
        self.values[name] = None
        self.problems.setdefault(name, f"{type(exc).__name__}: {exc}")

    def _publish(self):
        self.frame = dict(self.values)
        self.updates += 1

    def row(self):
        frame = self.frame
        return [cell for name, parts in EXT_FIELDS.items() for cell in cells(frame.get(name), len(parts) or 1)]


class WideWriter:
    """Дописывает срез потоков к строке, которую собирает исходный Telemetry.log."""

    def __init__(self, writer, telemetry):
        self.writer, self.telemetry = writer, telemetry

    def writerow(self, row):
        recorder = self.telemetry.recorder
        self.writer.writerow(row + (recorder.row() if recorder else [""] * len(EXT_COLUMNS)))


class ExtendedTelemetry(Telemetry):
    columns = WIDE_COLUMNS
    recorder = None

    def __enter__(self):
        super().__enter__()
        self.writer = WideWriter(self.writer, self)
        self.meta_path = self.path.with_name(self.path.stem + ".meta.jsonl")
        return self

    def log(self, phase, event=""):
        super().log(phase, event)
        # reentry() пишет это событие сразу после включения автопилота, на высоте около 100 км.
        if self.recorder is None and event.startswith("отклонение от ретрограда"):
            try:
                self.recorder = StreamRecorder(self.conn, self.vessel, self.vessel.orbit.body.reference_frame)
            except Exception as exc:
                print(f"Расширенная запись недоступна, основная продолжается: {exc}")
            try:
                self.write_meta("start", recording=self.recorder is not None, **self.settings())
            except Exception as exc:
                print(f"Не удалось сохранить настройки. Запись CSV продолжается. {exc}")

    def settings(self):
        """Настройки, при которых сделан полёт. Ничего не меняет."""
        import krpc
        v = self.vessel

        def read(func):
            try:
                value = func()
                if isinstance(value, float) and not math.isfinite(value):
                    return None
                return getattr(value, "name", value)
            except Exception as exc:
                return f"нет данных: {exc}"

        return dict(server=read(lambda: self.conn.krpc.get_status().version), client=krpc.__version__,
                    vessel=read(lambda: v.name), parts=read(lambda: [p.name for p in v.parts.all]),
                    resources=read(lambda: v.resources.names), command_deg=self.trim_deg,
                    autopilot={name: read(lambda: getattr(v.auto_pilot, name)) for name in AP_SETTINGS})

    def write_meta(self, kind, **data):
        def clean(value):
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [clean(x) for x in value]
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return value

        payload = clean(dict(run_id=self.run_id, kind=kind, **data))
        with self.meta_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(payload, ensure_ascii=False, default=str, allow_nan=False) + "\n")

    def __exit__(self, *exc):
        super().__exit__(*exc)
        if self.recorder:
            try:
                self.write_meta("end", stream_updates=self.recorder.updates, ended_streams=dict(self.recorder.problems),
                                exception=exc[0].__name__ if exc[0] else None)
            except OSError as err:
                print(f"Не удалось дописать журнал настроек. {err}")
            if self.recorder.problems:
                print("Завершились потоки:", ", ".join(self.recorder.problems))
                print("После выключения автопилота завершение потоков его ошибок ожидаемо.")


def stream_check(conn, krpc):
    """Открыть все потоки на текущем корабле и показать значения. Кораблём не управляет."""
    server = conn.krpc.get_status().version
    print("kRPC сервер:", server, "| клиент:", krpc.__version__)
    vessel = conn.space_center.active_vessel
    recorder = StreamRecorder(conn, vessel, vessel.orbit.body.reference_frame)
    before = recorder.updates
    time.sleep(1)
    first_ut = recorder.frame.get("ut")
    time.sleep(1)
    print(f"Обновлений потоков в секунду: {(recorder.updates-before)/2:.0f}")
    frame, bad, optional = recorder.frame, [], []
    if first_ut is None or frame.get("ut") is None or not frame["ut"] > first_ut:
        bad.append("время KSP не меняется. Проверьте паузу и подключение к игре")
    for name, parts in EXT_FIELDS.items():
        row = cells(frame.get(name), len(parts) or 1)
        text = recorder.problems.get(name, "нет значения") if row[0] == "" else row
        if any(str(c).strip().lower() in {"", "nan", "inf", "-inf"} for c in row):
            (optional if name in OPTIONAL_ON_CHECK else bad).append(name)
        print(f"  {name:<18} {text}")
    print("Поля ap_error и ap_attitude_error появляются после включения автопилота.")
    if optional:
        print("Пока нет значений дополнительных полей:", ", ".join(optional))
    if server != krpc.__version__:
        bad.append("версии клиента и сервера различаются")
    if krpc.__version__ != REQUIRED_KRPC:
        bad.append(f"нужен клиент {REQUIRED_KRPC}")
    if bad:
        raise SystemExit("Не готово: " + ", ".join(bad))
    print("Расширенная запись готова.")


ANGLES = (-20.0, 0.0, 20.0)


def check_output(path):
    """Проверить место записи до загрузки сохранения. Ничего не перезаписывать."""
    if path.suffix.lower() != ".csv" or path.name.lower() == "ksp_flight_data.csv":
        raise ValueError("Для новой серии укажите отдельный CSV, например new_series.csv.")
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open(encoding="utf-8", newline="") as src:
        if next(csv.reader(src), None) != WIDE_COLUMNS:
            raise ValueError(f"{path}: другой формат. Выберите новый CSV через --csv перед reentry.")
    with path.open("rb") as src:
        src.seek(-1, 2)
        if src.read(1) not in (b"\r", b"\n"):
            raise ValueError("Оборвана последняя строка CSV. Сохраните его и выберите новый файл через --csv.")


def main():
    parser = argparse.ArgumentParser(description="Зонд-4. Полёты в KSP с kRPC 0.7.0.")
    parser.add_argument("--csv", type=Path, help="отдельная запись нового полёта")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="связь и параметры Кербина")
    commands.add_parser("api-check", help="проверка функций управления")
    commands.add_parser("stream-check", help="проверка расширенной записи")
    commands.add_parser("launch", help="выведение на орбиту").set_defaults(action=launch)
    change = commands.add_parser("transfer", help="разгон и замена сохранения before_entry")
    change.set_defaults(action=transfer)
    change.add_argument("--apoapsis-km", type=float, default=8794.)
    change.add_argument("--periapsis-km", type=float, default=40.)
    change.add_argument("--skip-transfer", action="store_true")
    entry = commands.add_parser("reentry", help="загрузить before_entry и выполнить спуск")
    entry.set_defaults(action=reentry, load=True)
    entry.add_argument("--angle", type=float, choices=ANGLES, required=True)
    entry.add_argument("--periapsis-km", type=float, default=40.)
    entry.add_argument("--no-separation", action="store_true")
    args = parser.parse_args()
    descent = args.command == "reentry"
    if hasattr(args, "periapsis_km") and not 0 <= args.periapsis_km < 70:
        parser.error("Нужен перицентр от 0 до 70 км, не включая 70.")
    if args.command == "transfer" and not (math.isfinite(args.apoapsis_km) and args.apoapsis_km > 80):
        parser.error("Апоцентр перелёта должен быть выше 80 км.")
    if descent:
        args.mode = "nominal" if args.angle else "ballistic"
        args.trim_deg = args.angle
    if args.csv is None:
        args.csv = OUTPUT_DIR / ("new_series.csv" if descent else "new_orbit.csv")
    if args.csv.resolve() == Path(__file__).with_name("ksp_flight_data.csv").resolve():
        parser.error("Выберите отдельный CSV для новых полётов.")

    try:
        import krpc
    except ImportError:
        parser.exit(1, "Установите krpc==0.7.0 для связи с игрой.\n")
    try:
        if descent:
            check_output(args.csv)
        with closing(krpc.connect(name=f"Zond-4 {args.command}")) as conn:
            if args.command == "check":
                return check_game(conn)
            if args.command == "api-check":
                return check_api(conn, krpc)
            if args.command == "stream-check":
                return stream_check(conn, krpc)
            if krpc.__version__ != REQUIRED_KRPC or conn.krpc.get_status().version != REQUIRED_KRPC:
                raise RuntimeError(f"Проверьте версии клиента и сервера kRPC {REQUIRED_KRPC}.")
            if descent:
                conn.space_center.load(SAVE_NAME)
                time.sleep(5)
            recorder = ExtendedTelemetry if descent else Telemetry
            with recorder(conn, args.csv, getattr(args, "mode", "")) as tm:
                try:
                    args.action(conn, args, tm)
                except BaseException:
                    shutdown(tm.vessel)
                    raise
    except KeyboardInterrupt:
        print("Запись остановлена пользователем.")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
