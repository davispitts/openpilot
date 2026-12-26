"""sunnypilot (Tundra fork): while /data/tundra_no_uploads exists the device keeps its data. The uploader doesn't run,
athena refuses and drops file uploads, and athena's log and stats forwarding (comma's and sunnylink's) stays idle.
See openpilot/system/loggerd/uploads_gate.py."""
import threading
import time
import types
from dataclasses import replace

import pytest

import openpilot.system.athena.athenad as athenad
from openpilot.system.loggerd import uploads_gate
from openpilot.system.manager import process_config

ROUTE_FILE = "2026-12-25--00-00-00--0/qlog.zst"


@pytest.fixture
def flag(tmp_path, monkeypatch):
  path = tmp_path / "tundra_no_uploads"
  monkeypatch.setattr(uploads_gate, "NO_UPLOADS_FILE", str(path))
  return path


@pytest.fixture
def log_root(tmp_path, monkeypatch):
  root = tmp_path / "realdata"
  (root / ROUTE_FILE).parent.mkdir(parents=True)
  (root / ROUTE_FILE).write_bytes(b"qlog")
  monkeypatch.setattr(athenad.Paths, "log_root", lambda: str(root))
  monkeypatch.setattr(athenad.Paths, "log_root_external", lambda: str(root))
  return root


@pytest.fixture(autouse=True)
def empty_upload_queue():
  def drain():
    while not athenad.upload_queue.empty():
      athenad.upload_queue.get_nowait()
  drain()
  yield
  drain()


class _FakeSubMaster:
  def __init__(self, *args, **kwargs):
    self.recv_time = {"deviceState": time.monotonic()}

  def update(self, *args, **kwargs):
    pass

  def __getitem__(self, key):
    return types.SimpleNamespace(networkType=types.SimpleNamespace(raw=0), networkMetered=False)


class _Response:
  status_code = 200

  def __enter__(self):
    return self

  def __exit__(self, *exc):
    return False


def _run(target, *args, seconds=0.5):
  end = threading.Event()
  t = threading.Thread(target=target, args=(end, *args), daemon=True)
  t.start()
  time.sleep(seconds)
  end.set()
  t.join(5)
  assert not t.is_alive()


def test_gate_follows_the_file(flag):
  assert not uploads_gate.uploads_blocked()
  flag.touch()
  assert uploads_gate.uploads_blocked()


def test_upload_requests_refused_while_blocked(flag, log_root):
  req = [{"fn": ROUTE_FILE, "url": "http://localhost/qlog.zst", "headers": {}}]
  flag.touch()
  resp = athenad.uploadFilesToUrls(req)
  assert resp["enqueued"] == 0
  assert resp.get("failed") == [ROUTE_FILE]
  assert athenad.upload_queue.empty()

  flag.unlink()
  assert athenad.uploadFilesToUrls(req)["enqueued"] == 1


def test_queued_uploads_dropped_while_blocked(flag, log_root, monkeypatch):
  sent = []
  monkeypatch.setattr(athenad, "_do_upload", lambda item, callback=None: sent.append(item.path) or _Response())
  monkeypatch.setattr(athenad, "network_metered", lambda: False)
  monkeypatch.setattr(athenad.messaging, "SubMaster", _FakeSubMaster)
  item = athenad.UploadItem(path=str(log_root / ROUTE_FILE), url="http://localhost/qlog.zst", headers={},
                            created_at=int(time.time() * 1000), id="blocked", allow_cellular=True)  # noqa: TID251

  flag.touch()
  athenad.upload_queue.put_nowait(item)
  _run(athenad.upload_handler)
  assert sent == []
  assert athenad.upload_queue.empty()

  flag.unlink()
  athenad.upload_queue.put_nowait(replace(item, id="allowed"))
  _run(athenad.upload_handler)
  assert sent == [str(log_root / ROUTE_FILE)]


def test_log_forwarding_idle_while_blocked(flag, monkeypatch):
  queued = []
  monkeypatch.setattr(athenad, "PC", False)
  monkeypatch.setattr(athenad, "get_logs_to_send_sorted", lambda *args: ["swaglog.0000000001"])
  monkeypatch.setattr(athenad, "setxattr", lambda *args: None)
  monkeypatch.setattr(athenad, "add_log_to_queue", lambda path, entry, *args: queued.append(entry))

  flag.touch()
  _run(athenad.log_handler)
  assert queued == []

  flag.unlink()
  _run(athenad.log_handler)
  assert queued == ["swaglog.0000000001"]


def test_stats_forwarding_idle_while_blocked(flag, tmp_path, monkeypatch):
  stats = tmp_path / "stats"
  stats.mkdir()
  (stats / "stats_1").write_text("x")
  pushed = []
  monkeypatch.setattr(athenad, "send_queue_push", lambda data, priority: pushed.append(data))

  flag.touch()
  _run(athenad.stat_handler, str(stats))
  assert pushed == []
  assert (stats / "stats_1").exists()

  flag.unlink()
  _run(athenad.stat_handler, str(stats))
  assert len(pushed) == 1
  assert not (stats / "stats_1").exists()


def test_uploader_processes_off_while_blocked(flag, monkeypatch):
  class FakeParams:
    def get_bool(self, key):
      return True  # OnroadUploads on: the uploader would otherwise run onroad and offroad

  monkeypatch.setattr(process_config, "use_sunnylink_uploader", lambda params: True)
  flag.touch()
  for started in (True, False):
    assert not process_config.uploader_ready(started, FakeParams(), None)
    assert not process_config.use_sunnylink_uploader_shim(started, FakeParams(), None)

  flag.unlink()
  for started in (True, False):
    assert process_config.uploader_ready(started, FakeParams(), None)
    assert process_config.use_sunnylink_uploader_shim(started, FakeParams(), None)
