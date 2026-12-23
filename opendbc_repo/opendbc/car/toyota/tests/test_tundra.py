"""2022+ Toyota Tundra (SecOC EPS running the r4p patch): platform rules, gear message, and the steering frames the stock
SecOC path sends with a placeholder key. r4p makes the EPS deliver these frames whatever their MAC is, so only the
freshness fields have to be right."""
from opendbc.car import DT_CTRL, structs
from opendbc.car.secoc import add_mac
from opendbc.car.toyota import interface as toyota_interface
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR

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
