"""2022+ Toyota Tundra (SecOC EPS running the r4p patch): platform rules, gear message, and the steering frames the stock
SecOC path sends with a placeholder key. r4p makes the EPS deliver these frames whatever their MAC is, so only the
freshness fields have to be right."""
import math

from opendbc.car import DT_CTRL, structs
from opendbc.car.secoc import add_mac
from opendbc.car.toyota import interface as toyota_interface
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, CarControllerParams, ToyotaFlags, ToyotaSafetyFlags, TUNDRA_LTA_ANGLE_LIMITS
from opendbc.sunnypilot.car.toyota.values import ToyotaSafetyFlagsSP

PLACEHOLDER_KEY = bytes(16)
SYNC = {"TRIP_CNT": 7, "RESET_CNT": 5, "AUTHENTICATOR": 0}


def _ci():
  # sunnypilot: interfaces take a CarParamsSP beside CarParams
  CP = CarInterface.get_non_essential_params(CAR.TOYOTA_TUNDRA)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, CAR.TOYOTA_TUNDRA)
  return CarInterface(CP, CP_SP)


def test_params_lateral_only_and_key_required(monkeypatch):
  monkeypatch.setattr(toyota_interface, "tundra_key_present", lambda: True)
  CP = CarInterface.get_non_essential_params(CAR.TOYOTA_TUNDRA)
  assert CP.secOcRequired
  assert not CP.alphaLongitudinalAvailable     # no openpilot longitudinal toggle
  assert not CP.openpilotLongitudinalControl
  assert not CP.dashcamOnly                    # key present, non-release branch


def test_no_key_means_dashcam_only(monkeypatch):
  monkeypatch.setattr(toyota_interface, "tundra_key_present", lambda: False)
  CP = CarInterface.get_non_essential_params(CAR.TOYOTA_TUNDRA)
  assert CP.dashcamOnly                        # card makes it passive: noOutput safety, no frames sent


def test_key_file_detection(tmp_path):
  missing, short, good = tmp_path / "a", tmp_path / "b", tmp_path / "c"
  short.write_text("00" * 8 + "\n")
  good.write_text("00" * 16 + "\n")
  assert not toyota_interface.tundra_key_present((str(missing),))
  assert not toyota_interface.tundra_key_present((str(short),))
  assert toyota_interface.tundra_key_present((str(missing), str(good)))


def test_gear_from_tundra_gear_message():
  CI = _ci()
  packer = CI.CC.packer
  t = 0
  for raw, gear in ((0x80, "park"), (0x40, "reverse"), (0x20, "neutral"), (0x10, "drive")):
    addr, dat, bus = packer.make_can_msg("TUNDRA_GEAR", 0, {"GEAR": raw})
    for _ in range(3):                 # a few frames, 10 ms apart, as on the bus
      t += 10_000_000
      CS, _ = CI.update([(t, [(addr, dat, bus)])])   # sunnypilot: update returns (CarState, CarStateSP)
    assert str(CS.gearShifter) == gear, (hex(raw), CS.gearShifter)


def test_engaged_frames_carry_add_mac_freshness_with_any_key():
  CI = _ci()
  CI.CC.secoc_key = PLACEHOLDER_KEY
  CC = structs.CarControl()
  CC.enabled = CC.latActive = True
  CC = CC.as_reader()
  CC_SP = structs.CarControlSP()                      # sunnypilot: apply takes a CarControlSP
  lka, now = [], 0
  for _ in range(6):
    CI.update([])
    CI.CS.secoc_synchronization = dict(SYNC)
    _, sends = CI.apply(CC, CC_SP, now)
    lka += [bytes(d) for a, d, _ in sends if a == 0x2E4]
    now += int(DT_CTRL * 1e9)
  assert len(lka) == 6
  for i, f in enumerate(lka):
    assert (f[4] >> 6) == i & 3                            # MSG_CNT_LOWER per message
    assert ((f[4] >> 4) & 3) == SYNC["RESET_CNT"] & 3      # RESET_FLAG from 0x00F
    # the frame is exactly add_mac's under the placeholder key
    _, ref, _ = add_mac(PLACEHOLDER_KEY, SYNC["TRIP_CNT"], SYNC["RESET_CNT"], i, (0x2E4, f[:4] + bytes(4), 0))
    assert f == ref


# The Tundra EPS takes up to 50 counts per STEERING_LKA message (above |360|) before it faults, so the Tundra ramps its
# torque 40 per frame both ways; every other Toyota keeps 15 up / 25 down. The panda learns it from a sunnypilot flag.
OTHER_TORQUE_TOYOTAS = (CAR.TOYOTA_RAV4_PRIME, CAR.TOYOTA_RAV4_TSS2, CAR.TOYOTA_COROLLA_TSS2)


def test_tundra_steer_rate_is_40_both_ways():
  params = CarControllerParams(CarInterface.get_non_essential_params(CAR.TOYOTA_TUNDRA))
  assert (params.STEER_DELTA_UP, params.STEER_DELTA_DOWN, params.STEER_MAX, params.STEER_ERROR_MAX) == (40, 40, 1500, 350)


def test_other_toyotas_keep_stock_steer_rate():
  for car in OTHER_TORQUE_TOYOTAS:
    params = CarControllerParams(CarInterface.get_non_essential_params(car))
    assert (params.STEER_DELTA_UP, params.STEER_DELTA_DOWN) == (15, 25), car


def test_only_tundra_sets_steer_rate_safety_flag():
  for car in (CAR.TOYOTA_TUNDRA,) + OTHER_TORQUE_TOYOTAS:
    CP = CarInterface.get_non_essential_params(car)
    CP_SP = CarInterface.get_non_essential_params_sp(CP, car)
    assert bool(CP_SP.safetyParam & ToyotaSafetyFlagsSP.TUNDRA_STEER_RATE) == (car == CAR.TOYOTA_TUNDRA), car


def test_tundra_carcontroller_frames_pass_its_panda_safety():
  """Hard torque swings through the real Tundra carcontroller: every frame it sends passes the panda safety with the
  Tundra flag, the STEERING_LKA steps reach 40 and never pass it (the EPS faults above 50)."""
  import numpy as np
  from opendbc.car.toyota.values import EPS_SCALE
  from opendbc.safety.tests.libsafety import libsafety_py

  CP = CarInterface.get_non_essential_params(CAR.TOYOTA_TUNDRA)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, CAR.TOYOTA_TUNDRA)
  CI = CarInterface(CP, CP_SP)
  CI.CC.secoc_key = PLACEHOLDER_KEY
  safety = libsafety_py.libsafety
  safety.set_current_safety_param_sp(CP_SP.safetyParam)
  cfg = CP.safetyConfigs[-1]
  assert safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam) == 0
  safety.init_tests()
  safety.set_controls_allowed(True)

  rng = np.random.default_rng(0)
  asks = np.concatenate([np.repeat([1., -1., 0.5, -0.2, 1., 0.], 60),   # steps both ways, through zero
                         rng.uniform(-1, 1, 400),                        # a new ask every frame
                         np.sin(np.arange(400) * 0.3)])
  scale = EPS_SCALE[CAR.TOYOTA_TUNDRA] / 100.
  sent, eps, t = [], 0., 0
  CC_SP = structs.CarControlSP()
  for i, ask in enumerate(asks):
    safety.set_timer(i * 10_000)       # panda clock in microseconds, 100 Hz: the real-time limit counts 250 ms windows
    # the EPS follows the command 5 frames late at 0.76 (drive 000001ad), and stops following for a while (band test)
    target = 0.76 * sent[-5] if len(sent) >= 5 and not 900 <= i < 960 else 0.
    eps += (target - eps) * 0.5
    addr, dat, bus = CI.CC.packer.make_can_msg("STEER_TORQUE_SENSOR", 0, {"STEER_TORQUE_EPS": eps / scale})
    assert safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
    CI.update([(t, [(addr, dat, bus)])])
    CI.CS.secoc_synchronization = dict(SYNC)
    CC = structs.CarControl(enabled=True, latActive=True)
    CC.actuators.torque = float(ask)
    _, sends = CI.apply(CC.as_reader(), CC_SP, t)
    for a, d, b in sends:
      assert safety.safety_tx_hook(libsafety_py.make_CANPacket(a, b % 4, d)), (i, hex(a), d.hex())
      if a == 0x2E4:
        sent.append(int.from_bytes(d[1:3], "big", signed=True))
    t += int(DT_CTRL * 1e9)

  steps = np.abs(np.diff(sent))
  assert len(sent) == len(asks)
  assert steps.max() == 40, steps.max()
  assert max(abs(s) for s in sent) > 1000


# LTA (angle) steering, opt-in with the file /data/tundra_lta. The Tundra EPS takes the LTA angle and both request bits from
# STEERING_LTA_2 (0x131), and only flags and the TORQUE_WIND_DOWN / PERCENTAGE gains from STEERING_LTA (0x191).
def _lta_params(monkeypatch, on=True):
  monkeypatch.setattr(toyota_interface, "tundra_key_present", lambda: True)
  monkeypatch.setattr(toyota_interface, "tundra_lta_requested", lambda: on)
  CP = CarInterface.get_non_essential_params(CAR.TOYOTA_TUNDRA)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, CAR.TOYOTA_TUNDRA)
  return CP, CP_SP


def test_lta_file_switches_tundra_to_angle_control(monkeypatch):
  CP, _ = _lta_params(monkeypatch, on=True)
  assert CP.steerControlType == structs.CarParams.SteerControlType.angle
  assert CP.flags & ToyotaFlags.ANGLE_CONTROL
  assert CP.safetyConfigs[0].safetyParam & ToyotaSafetyFlags.LTA
  assert CP.safetyConfigs[0].safetyParam & ToyotaSafetyFlags.SECOC


def test_no_lta_file_keeps_torque(monkeypatch):
  CP, _ = _lta_params(monkeypatch, on=False)
  assert CP.steerControlType == structs.CarParams.SteerControlType.torque
  assert not CP.flags & ToyotaFlags.ANGLE_CONTROL
  assert not CP.safetyConfigs[0].safetyParam & ToyotaSafetyFlags.LTA


def test_lta_file_detection(tmp_path):
  f = tmp_path / "tundra_lta"
  assert not toyota_interface.tundra_lta_requested((str(f),))
  f.write_text("")
  assert toyota_interface.tundra_lta_requested((str(f),))


def test_lta_file_only_switches_the_tundra(monkeypatch):
  monkeypatch.setattr(toyota_interface, "tundra_lta_requested", lambda: True)
  for car in OTHER_TORQUE_TOYOTAS:
    CP = CarInterface.get_non_essential_params(car)
    assert CP.steerControlType == structs.CarParams.SteerControlType.torque, car


def _decode_lta_2(d):
  return {"req2": d[0] & 1, "b0_1": (d[0] >> 1) & 1, "b0_2": (d[0] >> 2) & 1, "req": (d[0] >> 3) & 1,
          "counter": d[1] & 0x3F, "angle": int.from_bytes(d[2:4], "big", signed=True)}


def _angle_msgs(packer, meas, driver=0, rate=0.):
  """The wheel at meas degrees on both angle sensors: STEER_TORQUE_SENSOR (0.0573 deg) and STEER_ANGLE_SENSOR, whose
  1.5 deg STEER_ANGLE plus 0.1 deg STEER_FRACTION is what carstate reads until its angle offset is learned, turning at
  rate deg/s (STEER_ANGLE_SENSOR STEER_RATE, carstate's steeringRateDeg)."""
  coarse = 1.5 * round(meas / 1.5)
  frac = min(max(round(meas - coarse, 1), -0.7), 0.7)
  return [packer.make_can_msg("STEER_TORQUE_SENSOR", 0, {"STEER_ANGLE": meas, "STEER_ANGLE_INITIALIZING": 0,
                                                          "STEER_TORQUE_DRIVER": driver}),
          packer.make_can_msg("STEER_ANGLE_SENSOR", 0, {"STEER_ANGLE": coarse, "STEER_FRACTION": frac, "STEER_RATE": rate})]


def test_tundra_lta_frames_pass_its_panda_safety(monkeypatch):
  """Angle steps, holds past the 94.9 deg cap, and sweeps through the real Tundra carcontroller in LTA mode, with the
  wheel following the command: every frame passes the panda safety with the SecOC and LTA flags; 0x131 carries the same
  angle as 0x191 with both request bits set and B0[1], B0[2] clear; its counter steps by one; the angle stays within
  94.9461 deg (1657 counts), under the EPS's 100.0 deg fault line."""
  import numpy as np
  from opendbc.safety.tests.libsafety import libsafety_py

  CP, CP_SP = _lta_params(monkeypatch)
  CI = CarInterface(CP, CP_SP)
  CI.CC.secoc_key = PLACEHOLDER_KEY
  packer = CI.CC.packer
  safety = libsafety_py.libsafety
  safety.set_current_safety_param_sp(CP_SP.safetyParam)
  cfg = CP.safetyConfigs[-1]
  assert safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam) == 0
  safety.init_tests()

  # at 20 km/h the Tundra's angle rate limit is 1.6 deg per LTA frame (50 Hz), so reaching the cap from zero takes ~1.2 s
  holds = [(20., 100), (-20., 150), (120., 800), (-120., 1500), (0., 700)]
  targets = np.concatenate([np.zeros(50)] + [np.full(n, a) for a, n in holds] + [60 * np.sin(np.arange(600) * 0.02)])
  v_kph, meas, t = 20., 0., 0
  lta, lta2 = [], []
  CC_SP = structs.CarControlSP()
  for i, target in enumerate(targets):
    safety.set_timer(i * 10_000)
    active = i >= 25                                   # a quarter second inactive first: the angle must follow the wheel
    safety.set_controls_allowed(active)
    msgs = _angle_msgs(packer, meas) + [packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": v_kph
                                                                                  for w in ("FL", "FR", "RL", "RR")})]
    for addr, dat, bus in msgs:
      assert safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat)), (i, hex(addr))
    CI.update([(t, msgs)])
    CI.CS.secoc_synchronization = dict(SYNC)
    CC = structs.CarControl(enabled=active, latActive=active)
    CC.actuators.steeringAngleDeg = float(target)
    _, sends = CI.apply(CC.as_reader(), CC_SP, t)
    for a, d, b in sends:
      assert safety.safety_tx_hook(libsafety_py.make_CANPacket(a, b % 4, d)), (i, hex(a), d.hex())
      if a == 0x191:
        lta.append((active, int.from_bytes(d[1:3], "big", signed=True), d[0] & 1))
      elif a == 0x131:
        lta2.append((active, _decode_lta_2(d)))
    if lta2 and lta2[-1][0]:
      meas = lta2[-1][1]["angle"] * 0.0573            # the wheel follows the last angle command
    t += int(DT_CTRL * 1e9)

  assert len(lta2) == len(lta) == len(targets) // 2
  for (act, ang, req), (act2, f) in zip(lta, lta2, strict=True):
    assert f["angle"] == ang and f["req"] == f["req2"] == req == int(act2)
    assert f["b0_1"] == f["b0_2"] == 0
  steps = np.diff([f["counter"] for _, f in lta2]) % 64
  assert set(steps) == {1}
  assert max(abs(f["angle"]) for _, f in lta2) == 1657
  assert min(f["angle"] for _, f in lta2) == -1657


def test_tundra_lta_driver_override_frames_pass_its_panda_safety(monkeypatch):
  """The driver turns the wheel hard (driver torque over openpilot's 500 override limit) while openpilot is engaged in
  LTA mode: openpilot drops both request bits, and every frame it sends still passes the panda safety, whose inactive
  check wants the angle at the measured wheel angle."""
  import numpy as np
  from opendbc.safety.tests.libsafety import libsafety_py

  CP, CP_SP = _lta_params(monkeypatch)
  CI = CarInterface(CP, CP_SP)
  CI.CC.secoc_key = PLACEHOLDER_KEY
  packer = CI.CC.packer
  safety = libsafety_py.libsafety
  safety.set_current_safety_param_sp(CP_SP.safetyParam)
  cfg = CP.safetyConfigs[-1]
  assert safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam) == 0
  safety.init_tests()
  safety.set_controls_allowed(True)

  meas, t, released = 0., 0, 0
  CC_SP = structs.CarControlSP()
  for i in range(900):
    safety.set_timer(i * 10_000)
    override = 200 <= i < 600
    driver = 800 if override else 0
    if override:
      meas = min(meas + 0.5, 60.)                     # the driver winds the wheel 50 deg/s, faster than openpilot may
    msgs = _angle_msgs(packer, meas, driver) + [packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": 30.
                                                                                          for w in ("FL", "FR", "RL", "RR")})]
    for addr, dat, bus in msgs:
      assert safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat)), (i, hex(addr))
    CI.update([(t, msgs)])
    CI.CS.secoc_synchronization = dict(SYNC)
    CC = structs.CarControl(enabled=True, latActive=True)
    CC.actuators.steeringAngleDeg = 0.                # openpilot keeps asking for straight ahead
    _, sends = CI.apply(CC.as_reader(), CC_SP, t)
    for a, d, b in sends:
      assert safety.safety_tx_hook(libsafety_py.make_CANPacket(a, b % 4, d)), (i, hex(a), d.hex(), meas)
      if a == 0x131 and override and not _decode_lta_2(d)["req"]:
        released += 1
    lta2 = [d for a, d, _ in sends if a == 0x131]
    if i >= 600 and lta2:
      meas = _decode_lta_2(lta2[-1])["angle"] * 0.0573   # after the override the wheel follows openpilot again
    t += int(DT_CTRL * 1e9)
  assert released > 150                                 # the request bits stay off through the override


# The LTA torque gate: openpilot sets TORQUE_WIND_DOWN to 0 once the EPS's torque reading (steeringTorqueEps) reaches it,
# and the panda enforces the same number. Stock Toyota is STEER_MAX (1500). The Tundra uses 3000, above what its EPS
# reads at its own LTA clamp, so the EPS's clamp is the limit (Davis 2026-12-23: "max me out on torque").
def test_tundra_lta_gate_is_3000_others_1500(monkeypatch):
  CP, _ = _lta_params(monkeypatch)
  assert CarControllerParams(CP).LTA_MAX_EPS_TORQUE == 3000
  assert CarControllerParams(CP).STEER_MAX == 1500             # the LKA cap stays: the EPS faults past 1500 counts
  for car in OTHER_TORQUE_TOYOTAS:
    params = CarControllerParams(CarInterface.get_non_essential_params(car))
    assert params.LTA_MAX_EPS_TORQUE == params.STEER_MAX == 1500, car


def test_only_tundra_sets_lta_torque_safety_flag():
  for car in (CAR.TOYOTA_TUNDRA,) + OTHER_TORQUE_TOYOTAS:
    CP = CarInterface.get_non_essential_params(car)
    CP_SP = CarInterface.get_non_essential_params_sp(CP, car)
    assert bool(CP_SP.safetyParam & ToyotaSafetyFlagsSP.TUNDRA_LTA_TORQUE) == (car == CAR.TOYOTA_TUNDRA), car


def test_tundra_lta_wind_down_gate_at_3000(monkeypatch):
  """Steady EPS torque readings through the real carcontroller in LTA mode: TORQUE_WIND_DOWN stays 100 below 3000 and
  drops to 0 above it, and every frame passes the panda safety with the Tundra's flags."""
  from opendbc.car.toyota.values import EPS_SCALE
  from opendbc.safety.tests.libsafety import libsafety_py

  CP, CP_SP = _lta_params(monkeypatch)
  CI = CarInterface(CP, CP_SP)
  CI.CC.secoc_key = PLACEHOLDER_KEY
  packer = CI.CC.packer
  safety = libsafety_py.libsafety
  safety.set_current_safety_param_sp(CP_SP.safetyParam)
  cfg = CP.safetyConfigs[-1]
  assert safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam) == 0
  safety.init_tests()
  safety.set_controls_allowed(True)
  scale = EPS_SCALE[CAR.TOYOTA_TUNDRA] / 100.

  twd, t, i = {}, 0, 0
  CC_SP = structs.CarControlSP()
  for level in (1000., 2500., 2900., 3100., 3400., 1400.):
    for _ in range(40):
      safety.set_timer(i * 10_000)
      msgs = [packer.make_can_msg("STEER_TORQUE_SENSOR", 0, {"STEER_ANGLE": 0., "STEER_ANGLE_INITIALIZING": 0,
                                                              "STEER_TORQUE_EPS": level / scale}),
              packer.make_can_msg("STEER_ANGLE_SENSOR", 0, {"STEER_ANGLE": 0.}),
              packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": 50. for w in ("FL", "FR", "RL", "RR")})]
      for addr, dat, bus in msgs:
        assert safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
      CI.update([(t, msgs)])
      CI.CS.secoc_synchronization = dict(SYNC)
      CC = structs.CarControl(enabled=True, latActive=True)
      _, sends = CI.apply(CC.as_reader(), CC_SP, t)
      for a, d, b in sends:
        assert safety.safety_tx_hook(libsafety_py.make_CANPacket(a, b % 4, d)), (i, level, hex(a), d.hex())
        if a == 0x191:
          twd.setdefault(level, set()).add(d[5])
      t += int(DT_CTRL * 1e9)
      i += 1
  assert twd == {1000.: {100}, 2500.: {100}, 2900.: {100}, 3100.: {0}, 3400.: {0}, 1400.: {100}}, twd


# The Tundra's LTA angle rates (Davis 2026-12-23: "a realistic amount of wheel speed ... on the higher end of the scale").
# Its EPS faults when the wheel turns faster than 100 deg/s hands-off (STEER_ANGLE_SENSOR STEER_RATE) or the angle moves
# more than 2.87 deg in one 0x131 frame; ISO 11270 lateral jerk is 5.0 m/s^3.
def test_tundra_lta_angle_limits_others_stock(monkeypatch):
  CP, _ = _lta_params(monkeypatch)
  assert CarControllerParams(CP).ANGLE_LIMITS == TUNDRA_LTA_ANGLE_LIMITS
  for car in OTHER_TORQUE_TOYOTAS:
    assert CarControllerParams(CarInterface.get_non_essential_params(car)).ANGLE_LIMITS == CarControllerParams.ANGLE_LIMITS, car


def test_tundra_lta_rate_table():
  """Per LTA frame (50 Hz), at every 0.01 m/s from 0 to 45 m/s: at most 1.6 deg (80 deg/s of wheel); never below the stock
  Toyota rates; and the wind-up rate keeps lateral jerk at or under 5.0 m/s^3 with the Tundra's wheelbase and steer ratio.
  The unwind rate is the same up to 22 m/s, then eases to stock's 0.26 by 38.5 m/s."""
  import math
  import numpy as np
  stock = CarControllerParams.ANGLE_LIMITS
  CP = CarInterface.get_non_essential_params(CAR.TOYOTA_TUNDRA)
  for v in np.arange(0., 45.005, 0.01):
    up = np.interp(v, *TUNDRA_LTA_ANGLE_LIMITS.ANGLE_RATE_LIMIT_UP)
    down = np.interp(v, *TUNDRA_LTA_ANGLE_LIMITS.ANGLE_RATE_LIMIT_DOWN)
    assert max(up, down) <= 1.6 + 1e-9, v
    assert up >= np.interp(v, *stock.ANGLE_RATE_LIMIT_UP) - 1e-9 and down >= np.interp(v, *stock.ANGLE_RATE_LIMIT_DOWN) - 1e-9, v
    jerk = v ** 2 * math.radians(up * 50) / (CP.steerRatio * CP.wheelbase)
    assert jerk <= 5.0, (v, jerk)
  assert TUNDRA_LTA_ANGLE_LIMITS.STEER_ANGLE_MAX == stock.STEER_ANGLE_MAX


def test_only_tundra_sets_lta_rate_safety_flag():
  for car in (CAR.TOYOTA_TUNDRA,) + OTHER_TORQUE_TOYOTAS:
    CP = CarInterface.get_non_essential_params(car)
    CP_SP = CarInterface.get_non_essential_params_sp(CP, car)
    assert bool(CP_SP.safetyParam & ToyotaSafetyFlagsSP.TUNDRA_LTA_RATE) == (car == CAR.TOYOTA_TUNDRA), car


# The Tundra EPS faults LTA (LTA_STATE 21 or 25 for a frame, then 9 for about 2 s) when the wheel turns fast while LTA is
# on: 23 times on 2026-12-24, every time while openpilot was still requesting, with the driver turning the wheel or the
# wheel spinning back after a turn. So openpilot hands the wheel over: no LTA request while the driver's torque is at
# MAX_LTA_DRIVER_TORQUE_ALLOWANCE (150) or more or the wheel turns at LTA_MAX_STEER_RATE (90 deg/s) or faster, back on
# once both have stayed clear for LTA_RESUME_FRAMES (0.2 s); the angle follows the wheel meanwhile.
def _lta_stretches(monkeypatch, stretches, meas=10.):
  """Through the real carcontroller in LTA mode at 5 m/s, openpilot engaged and asking for 0 deg, the wheel held at meas
  deg: 40 frames (20 LTA frames) per (driver torque, wheel rate) stretch. Every frame passes the panda safety. Returns
  per stretch the 0x131 frames as (request, angle counts)."""
  from opendbc.safety.tests.libsafety import libsafety_py

  CP, CP_SP = _lta_params(monkeypatch)
  CI = CarInterface(CP, CP_SP)
  CI.CC.secoc_key = PLACEHOLDER_KEY
  packer = CI.CC.packer
  safety = libsafety_py.libsafety
  safety.set_current_safety_param_sp(CP_SP.safetyParam)
  cfg = CP.safetyConfigs[-1]
  assert safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam) == 0
  safety.init_tests()
  safety.set_controls_allowed(True)

  t, i, out = 0, 0, []
  CC_SP = structs.CarControlSP()
  for driver, rate in stretches:
    frames = []
    for _ in range(40):
      safety.set_timer(i * 10_000)
      msgs = _angle_msgs(packer, meas, driver=driver, rate=rate) + [packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": 18.
                                                                                                           for w in ("FL", "FR", "RL", "RR")})]
      for addr, dat, bus in msgs:
        assert safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat)), (i, hex(addr))
      CI.update([(t, msgs)])
      CI.CS.secoc_synchronization = dict(SYNC)
      CC = structs.CarControl(enabled=True, latActive=True)
      CC.actuators.steeringAngleDeg = 0.
      _, sends = CI.apply(CC.as_reader(), CC_SP, t)
      for a, d, b in sends:
        assert safety.safety_tx_hook(libsafety_py.make_CANPacket(a, b % 4, d)), (i, driver, rate, hex(a), d.hex())
        if a == 0x131:
          f = _decode_lta_2(d)
          frames.append((f["req"], f["angle"]))
      t += int(DT_CTRL * 1e9)
      i += 1
    out.append(frames)
  return out


def _wheel_counts(meas=10.):
  return round(meas / 0.0573)


def test_tundra_lta_hands_the_wheel_to_the_driver(monkeypatch):
  """Driver torque 0, 200, 0, 120, 0: the request stays on below 150 (LTA still blends there), drops on the first frame
  at 200 with the angle on the wheel, and comes back 10 LTA frames (0.2 s) after the driver lets go."""
  out = _lta_stretches(monkeypatch, [(0, 0.), (200, 0.), (0, 0.), (120, 0.), (0, 0.)])
  reqs = [[r for r, _ in s] for s in out]
  assert reqs[0] == [1] * 20 and reqs[3] == [1] * 20 and reqs[4] == [1] * 20, reqs
  assert reqs[1] == [0] * 20, reqs
  assert reqs[2] == [0] * 10 + [1] * 10, reqs
  assert all(abs(a - _wheel_counts()) <= 1 for r, a in out[1] + out[2][:10] if not r), out[1]


def test_tundra_lta_lets_go_while_the_wheel_spins(monkeypatch):
  """Wheel rate 0, 95, 120, 60, -95, 0 deg/s with no driver torque: no request at 90 deg/s or more either way, the angle
  on the wheel meanwhile, and the request back 10 LTA frames after the rate drops under 90."""
  out = _lta_stretches(monkeypatch, [(0, 0.), (0, 95.), (0, 120.), (0, 60.), (0, -95.), (0, 0.)])
  reqs = [[r for r, _ in s] for s in out]
  assert reqs[0] == [1] * 20, reqs
  assert reqs[1] == reqs[2] == reqs[4] == [0] * 20, reqs
  assert reqs[3] == reqs[5] == [0] * 10 + [1] * 10, reqs
  assert all(abs(a - _wheel_counts()) <= 1 for s in out for r, a in s if not r), out


def test_lta_hand_off_is_tundra_only(monkeypatch):
  CP, _ = _lta_params(monkeypatch)
  params = CarControllerParams(CP)
  assert params.LTA_HANDOFF and params.LTA_RESUME_FRAMES == 20 and params.LTA_MAX_STEER_RATE == 90.
  for car in OTHER_TORQUE_TOYOTAS:
    assert not CarControllerParams(CarInterface.get_non_essential_params(car)).LTA_HANDOFF, car


# The Tundra's wheel sticks, then jumps, under LTA (2026-12-25 log), so with the push on (/data/tundra_lta_push) the
# command aims past the desired angle by 0.5 times how far the wheel trails it, up to 2.5 deg, from 5 m/s with the
# driver off the wheel; the rate limits still apply.
def _lta_push_run(monkeypatch, desired, meas, push=True, kph=36., driver=0, rate=0., n=40):
  """Through the real carcontroller in LTA mode, openpilot engaged and asking for desired deg, the wheel held at meas deg
  (STEER_RATE rate deg/s), at kph: n frames (n / 2 LTA frames). desired, meas and driver may instead be functions of the
  100 Hz frame index. Every frame passes the panda safety. Returns the 0x131 frames as (request, counts)."""
  from opendbc.safety.tests.libsafety import libsafety_py

  def at(x, i):
    return x(i) if callable(x) else x

  monkeypatch.setattr(toyota_interface, "tundra_lta_push_requested", lambda: push)
  CP, CP_SP = _lta_params(monkeypatch)
  CI = CarInterface(CP, CP_SP)
  CI.CC.secoc_key = PLACEHOLDER_KEY
  packer = CI.CC.packer
  safety = libsafety_py.libsafety
  safety.set_current_safety_param_sp(CP_SP.safetyParam)
  cfg = CP.safetyConfigs[-1]
  assert safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam) == 0
  safety.init_tests()
  safety.set_controls_allowed(True)

  t, frames = 0, []
  CC_SP = structs.CarControlSP()
  for i in range(n):
    safety.set_timer(i * 10_000)
    msgs = _angle_msgs(packer, at(meas, i), driver=at(driver, i), rate=rate) + \
      [packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": kph for w in ("FL", "FR", "RL", "RR")})]
    for addr, dat, bus in msgs:
      assert safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat)), (i, hex(addr))
    CI.update([(t, msgs)])
    CI.CS.secoc_synchronization = dict(SYNC)
    CC = structs.CarControl(enabled=True, latActive=True)
    CC.actuators.steeringAngleDeg = at(desired, i)
    _, sends = CI.apply(CC.as_reader(), CC_SP, t)
    for a, d, b in sends:
      assert safety.safety_tx_hook(libsafety_py.make_CANPacket(a, b % 4, d)), (i, at(desired, i), at(meas, i), hex(a), d.hex())
      if a == 0x131:
        f = _decode_lta_2(d)
        frames.append((f["req"], f["angle"]))
    t += int(DT_CTRL * 1e9)
  return frames


def _settled(frames, deg):
  """The last 5 LTA frames request and sit within 2 counts (0.11 deg) of deg."""
  return all(r == 1 and abs(a - deg / 0.0573) <= 2 for r, a in frames[-5:])


def test_tundra_lta_push_aims_past_the_desired_angle(monkeypatch):
  """Desired 10 deg at 10 m/s: wheel at 6 -> 12 (pushed 0.5 x 4), at 14 -> 8; wheel at 0 -> 12.5 (capped at 2.5);
  desired -10 with the wheel at -30 -> -7.5."""
  for desired, meas, want in ((10., 6., 12.), (10., 14., 8.), (10., 0., 12.5), (-10., -30., -7.5)):
    out = _lta_push_run(monkeypatch, desired, meas)
    assert _settled(out, want), (desired, meas, want, out[-5:])


def test_tundra_lta_push_only_when_on_moving_and_hands_off(monkeypatch):
  """No push without the file, under 5 m/s (4 m/s), or with the driver pressing (120: still under the 150 hand-off,
  so LTA keeps requesting); with the driver at 200, or the wheel turning at 120 deg/s hands off, the request drops and
  the angle follows the wheel (from the second LTA frame: the first comes before carstate has read the sensors)."""
  assert _settled(_lta_push_run(monkeypatch, 10., 6., push=False), 10.)
  assert _settled(_lta_push_run(monkeypatch, 10., 6., kph=14.4), 10.)
  assert _settled(_lta_push_run(monkeypatch, 10., 6., driver=120), 10.)
  for kw in ({"driver": 200}, {"rate": 120.}):
    out = _lta_push_run(monkeypatch, 10., 6., **kw)
    assert all(r == 0 and abs(a - 6. / 0.0573) <= 1 for r, a in out[1:]), (kw, out)


def _p2p(frames):
  return max(a for _, a in frames) - min(a for _, a in frames)


def test_tundra_lta_push_passes_no_fast_wiggle(monkeypatch):
  """The push works on the desired-vs-wheel gap smoothed at 2 Hz, so a 10 Hz wiggle in the wheel or in openpilot's
  desired angle (2026-12-25 logs: the instant push lifted the command's above-4-Hz jitter to 1.49x the desired's)
  barely gets through. Wheel 7 +- 1 deg at 10 Hz under a steady 10: the instant push swings the command 0.95 deg
  (0.5 x the wheel's 1.9 peak to peak at 50 Hz); smoothed it stays within 0.4 deg, around 11.5. Desired 10 +- 0.5
  at 10 Hz with the wheel at 6: the command swings at most 1.2x the desired (instant push: 1.5x)."""
  wiggle = lambda i: math.sin(2 * math.pi * 10 * i * DT_CTRL)  # noqa: E731
  out = _lta_push_run(monkeypatch, 10., lambda i: 7. + wiggle(i), n=80)[-20:]
  assert all(r == 1 for r, _ in out)
  assert _p2p(out) <= 7, out
  assert abs(sum(a for _, a in out) / len(out) - 11.5 / 0.0573) <= 3, out

  desired = lambda i: 10. + 0.5 * wiggle(i)  # noqa: E731
  out = _lta_push_run(monkeypatch, desired, 6., n=80)[-20:]
  want = max(desired(i) for i in range(40, 80, 2)) - min(desired(i) for i in range(40, 80, 2))
  assert all(r == 1 for r, _ in out)
  assert _p2p(out) <= 1.2 * want / 0.0573, (_p2p(out) * 0.0573, want)


def test_tundra_lta_push_eases_in_after_the_driver_lets_go(monkeypatch):
  """Settled pushing (desired 10, wheel 6: command 12), then the driver presses at 120 (under the 150 hand-off, so LTA
  keeps requesting, no push: command back to 10) while the wheel moves to 14, then lets go: the push starts again from
  nothing, so the first LTA frame stays within 0.6 deg of 10 (instant push: 8.4 at the rate limit; a filter kept from
  before the press: 11.2), and it settles at 8."""
  out = _lta_push_run(monkeypatch, 10., lambda i: 6. if i < 40 else 14., driver=lambda i: 120 if 40 <= i < 60 else 0, n=100)
  assert _settled(out[:20], 12.) and _settled(out[:30], 10.), out
  assert out[30][0] == 1 and abs(out[30][1] - 10. / 0.0573) <= 0.6 / 0.0573, out[28:34]
  assert _settled(out, 8.), out[-5:]


def test_tundra_lta_push_flag_needs_file_tundra_and_lta(monkeypatch):
  from opendbc.sunnypilot.car.toyota.values import ToyotaFlagsSP
  monkeypatch.setattr(toyota_interface, "tundra_lta_push_requested", lambda: True)
  _, CP_SP = _lta_params(monkeypatch, on=True)
  assert CP_SP.flags & ToyotaFlagsSP.TUNDRA_LTA_PUSH
  _, CP_SP = _lta_params(monkeypatch, on=False)
  assert not CP_SP.flags & ToyotaFlagsSP.TUNDRA_LTA_PUSH
  for car in OTHER_TORQUE_TOYOTAS:
    CP = CarInterface.get_non_essential_params(car)
    assert not CarInterface.get_non_essential_params_sp(CP, car).flags & ToyotaFlagsSP.TUNDRA_LTA_PUSH, car
  monkeypatch.setattr(toyota_interface, "tundra_lta_push_requested", lambda: False)
  _, CP_SP = _lta_params(monkeypatch, on=True)
  assert not CP_SP.flags & ToyotaFlagsSP.TUNDRA_LTA_PUSH
