"""sunnypilot (Tundra fork): one switch that keeps this device's data on it. While NO_UPLOADS_FILE exists, the uploader
and the sunnylink uploader don't run, athena refuses new file-upload requests and drops queued ones, and athena's log and
stats forwarding (comma's and sunnylink's) stays idle. Removing the file brings back normal uploading.
Athena itself stays connected, so SSH through ssh.comma.ai keeps working."""
import os

NO_UPLOADS_FILE = "/data/tundra_no_uploads"


def uploads_blocked() -> bool:
  return os.path.exists(NO_UPLOADS_FILE)
