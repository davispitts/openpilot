"""2022+ Toyota Tundra (SecOC EPS running the r4p patch): platform rules, gear message, and the steering frames the stock
SecOC path sends with a placeholder key. r4p makes the EPS deliver these frames whatever their MAC is, so only the
freshness fields have to be right."""
from opendbc.car import DT_CTRL, structs
from opendbc.car.secoc import add_mac
from opendbc.car.toyota import interface as toyota_interface
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR, CarControllerParams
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
