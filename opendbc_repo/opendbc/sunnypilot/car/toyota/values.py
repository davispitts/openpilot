"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from enum import IntFlag


class ToyotaFlagsSP(IntFlag):
  SMART_DSU = 1
  RADAR_CAN_FILTER = 2
  ZSS = 4
  STOCK_LONGITUDINAL = 8
  STOP_AND_GO_HACK = 16
  TSS2_SMOOTH = 32
  ENHANCED_BSM = 64
  TUNDRA_LTA_PUSH = 128  # the Tundra's LTA command aims past the desired angle while the wheel trails it (carcontroller)


# kiBP, kiV for the PCM accel PID with TSS2_SMOOTH
TSS2_SMOOTH_KI = ([0., 3., 5., 10., 25., 36.], [0.46, 0.46, 0.31, 0.22, 0.20, 0.19])


class ToyotaSafetyFlagsSP:
  DEFAULT = 0
  UNSUPPORTED_DSU = 1
  GAS_INTERCEPTOR = 2
  ENHANCED_BSM = 4
  TUNDRA_STEER_RATE = 8  # 2022+ Tundra: LKA torque ramps 40 per frame both ways (its EPS takes up to 50)
  TUNDRA_LTA_TORQUE = 16  # 2022+ Tundra: LTA wind-down gate on the EPS torque reading at 3000 (stock 1500)
  TUNDRA_LTA_RATE = 32  # 2022+ Tundra: LTA angle rates up to 1.6 deg per frame (stock 0.3)
