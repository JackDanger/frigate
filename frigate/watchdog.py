from __future__ import annotations

import datetime
import logging
import os
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from multiprocessing.synchronize import Event as MpEvent
from typing import TYPE_CHECKING, Callable

from frigate.object_detection.base import ObjectDetectProcess
from frigate.util.process import FrigateProcess
from frigate.util.services import restart_frigate

if TYPE_CHECKING:
    from frigate.camera import CameraMetrics
    from frigate.config import FrigateConfig

logger = logging.getLogger(__name__)

MAX_RESTARTS = 5
RESTART_WINDOW_S = 60

# Detector-wedge recovery. Separate from the "stuck mid-inference" check below:
# this catches the detector silently ceasing to consume frames while capture keeps
# running, so detection_fps falls to 0 across all cameras even though frames are
# still being read and queued. The Docker healthcheck stays "healthy" (the process
# is up) and recording/live view keep working, so it can go unnoticed for days.
#
# detection_fps == 0 is also the NORMAL idle state (detection only runs on motion),
# so the discriminator is skipped_fps: a frame is "skipped" only when it was offered
# to the detector and couldn't be taken. At idle nothing is offered (skipped_fps==0);
# in a wedge frames pile up unconsumed (skipped_fps>0). Requiring that clause is what
# keeps a genuinely quiet scene from tripping a needless restart.
WEDGE_SKIPPED_FPS = 1.0  # a camera offering >=1 skipped fps == frames are queued
WEDGE_SUSTAIN_S = 120  # must persist this long before restarting the detector
WEDGE_ESCALATE_S = 120  # if still wedged this long after that, restart Frigate

# Where to drop a diagnostic snapshot when a wedge is confirmed, taken BEFORE the
# detector restart wipes the evidence so the recurring wedge can be root-caused
# (detector blocked on ZMQ/queue comms vs. a CUDA stall under GPU contention).
# /config is the persistent mount, so captures survive the restart.
WEDGE_CAPTURE_DIR = "/config/wedge-captures"
WEDGE_CAPTURE_KEEP = 20


@dataclass
class MonitoredProcess:
    """A process monitored by the watchdog for automatic restart."""

    name: str
    process: FrigateProcess
    factory: Callable[[], FrigateProcess]
    on_restart: Callable[[FrigateProcess], None] | None = None
    restart_timestamps: deque[float] = field(
        default_factory=lambda: deque(maxlen=MAX_RESTARTS)
    )
    clean_exit_logged: bool = False

    def is_restarting_too_fast(self, now: float) -> bool:
        while (
            self.restart_timestamps
            and now - self.restart_timestamps[0] > RESTART_WINDOW_S
        ):
            self.restart_timestamps.popleft()
        return len(self.restart_timestamps) >= MAX_RESTARTS


class FrigateWatchdog(threading.Thread):
    def __init__(
        self,
        detectors: dict[str, ObjectDetectProcess],
        camera_metrics: dict[str, CameraMetrics],
        config: FrigateConfig,
        stop_event: MpEvent,
    ):
        super().__init__(name="frigate_watchdog")
        self.detectors = detectors
        self.camera_metrics = camera_metrics
        self.config = config
        self.stop_event = stop_event
        self._monitored: list[MonitoredProcess] = []
        # detector-wedge state machine
        self._wedge_since: float | None = None
        self._wedge_detector_restarted_at: float | None = None

    def register(
        self,
        name: str,
        process: FrigateProcess,
        factory: Callable[[], FrigateProcess],
        on_restart: Callable[[FrigateProcess], None] | None = None,
    ) -> None:
        """Register a FrigateProcess for monitoring and automatic restart."""
        self._monitored.append(
            MonitoredProcess(
                name=name,
                process=process,
                factory=factory,
                on_restart=on_restart,
            )
        )

    def _check_process(self, entry: MonitoredProcess) -> None:
        if entry.process.is_alive():
            return

        exitcode = entry.process.exitcode
        if exitcode == 0:
            if not entry.clean_exit_logged:
                logger.info("Process %s exited cleanly, not restarting", entry.name)
                entry.clean_exit_logged = True
            return

        logger.warning(
            "Process %s (PID %s) exited with code %s",
            entry.name,
            entry.process.pid,
            exitcode,
        )

        now = datetime.datetime.now().timestamp()

        if entry.is_restarting_too_fast(now):
            logger.error(
                "Process %s restarting too frequently (%d times in %ds), backing off",
                entry.name,
                MAX_RESTARTS,
                RESTART_WINDOW_S,
            )
            return

        try:
            entry.process.close()
            new_process = entry.factory()
            new_process.start()

            entry.process = new_process
            entry.restart_timestamps.append(now)

            if entry.on_restart:
                entry.on_restart(new_process)

            logger.info("Restarted %s (PID %s)", entry.name, new_process.pid)
        except Exception:
            logger.exception("Failed to restart %s", entry.name)

    def _is_detection_wedged(self, now: float) -> bool:
        """Detector alive but no longer consuming frames: detection_fps is 0 across
        all cameras while frames are still being offered to it (skipped_fps > 0).

        Excludes the "stuck mid-inference" case (a detector with detection_start > 0),
        which the per-detector check below already owns.
        """
        if any(d.detection_start.value > 0.0 for d in self.detectors.values()):
            return False

        total_detection_fps = 0.0
        frames_queued = False
        for name, metrics in self.camera_metrics.items():
            camera = self.config.cameras.get(name)
            if camera is None or not camera.enabled or not camera.detect.enabled:
                continue
            total_detection_fps += metrics.detection_fps.value
            if (
                metrics.camera_fps.value > 0
                and metrics.skipped_fps.value >= WEDGE_SKIPPED_FPS
            ):
                frames_queued = True

        return total_detection_fps < 0.1 and frames_queued

    def _capture_wedge_diagnostics(self) -> None:
        """Snapshot the wedged detector's state to /config/wedge-captures BEFORE
        the recovery restart wipes it. Entirely best-effort: every step is guarded
        and bounded, and nothing here may raise or block the recovery that follows.

        py-spy of the detector child process is the gold signal (it distinguishes a
        ZMQ/queue block from a CUDA stall); it is only useful if py-spy is installed
        in the image. We never install it at runtime. /proc state of the detector is
        always available as a cheap fallback.
        """
        try:
            os.makedirs(WEDGE_CAPTURE_DIR, exist_ok=True)
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            path = os.path.join(WEDGE_CAPTURE_DIR, f"wedge-{stamp}.txt")
            with open(path, "w") as out:
                out.write(f"# in-process watchdog wedge capture {stamp}\n")
                for name, det in self.detectors.items():
                    proc = getattr(det, "detect_process", None)
                    pid = getattr(proc, "pid", None)
                    out.write(f"\n===== detector {name} pid={pid} =====\n")
                    if not pid:
                        out.write("[no detector pid]\n")
                        continue
                    self._dump_proc_state(out, pid)
                    self._dump_pyspy(out, pid)
            self._prune_wedge_captures()
            logger.warning("Wedge diagnostics captured -> %s", path)
        except Exception:
            logger.exception("Wedge diagnostic capture failed (continuing to restart)")

    @staticmethod
    def _dump_proc_state(out, pid: int) -> None:
        for label, fname in (("status", "status"), ("wchan", "wchan"), ("stack", "stack")):
            out.write(f"--- /proc/{pid}/{label} ---\n")
            try:
                with open(f"/proc/{pid}/{fname}") as f:
                    out.write(f.read())
                out.write("\n")
            except OSError as e:
                out.write(f"[unreadable: {e}]\n")

    @staticmethod
    def _dump_pyspy(out, pid: int) -> None:
        out.write(f"--- py-spy dump --pid {pid} ---\n")
        try:
            p = subprocess.run(
                ["py-spy", "dump", "--pid", str(pid)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            out.write(p.stdout or "")
            if p.returncode != 0:
                out.write(f"\n[py-spy rc={p.returncode}: {(p.stderr or '').strip()}]\n")
        except FileNotFoundError:
            out.write(
                "[py-spy NOT installed in the image — richest stack signal MISSING. "
                "Add py-spy to the frigate image to improve future captures.]\n"
            )
        except subprocess.TimeoutExpired:
            out.write("[py-spy timed out]\n")
        except OSError as e:
            out.write(f"[py-spy failed: {e}]\n")

    @staticmethod
    def _prune_wedge_captures(keep: int = WEDGE_CAPTURE_KEEP) -> None:
        try:
            files = sorted(
                (
                    os.path.join(WEDGE_CAPTURE_DIR, f)
                    for f in os.listdir(WEDGE_CAPTURE_DIR)
                ),
                key=os.path.getmtime,
            )
            for old in files[:-keep] if keep > 0 else files:
                try:
                    os.remove(old)
                except OSError:
                    pass
        except OSError:
            pass

    def _check_detection_wedge(self, now: float) -> None:
        """Two-step recovery for a wedged detector: restart the detection process
        first; if it stays wedged, escalate to a full Frigate restart."""
        if not self._is_detection_wedged(now):
            if self._wedge_since is not None:
                logger.info("Detection resumed; clearing wedge state.")
            self._wedge_since = None
            self._wedge_detector_restarted_at = None
            return

        if self._wedge_since is None:
            self._wedge_since = now

        if self._wedge_detector_restarted_at is None:
            # Step 1: detector-level restart, once the wedge has persisted.
            if now - self._wedge_since >= WEDGE_SUSTAIN_S:
                logger.warning(
                    "Detection appears wedged: frames are being received but "
                    "detection_fps is 0 across all cameras. Restarting detection "
                    "process..."
                )
                # Snapshot detector state BEFORE the restart wipes the evidence.
                self._capture_wedge_diagnostics()
                for detector in self.detectors.values():
                    detector.start_or_restart()
                self._wedge_detector_restarted_at = now
        else:
            # Step 2: still wedged after the detector restart -> full restart.
            if now - self._wedge_detector_restarted_at >= WEDGE_ESCALATE_S:
                logger.error(
                    "Detection still wedged after restarting the detection process. "
                    "Restarting Frigate..."
                )
                restart_frigate()

    def run(self) -> None:
        time.sleep(10)
        while not self.stop_event.wait(10):
            now = datetime.datetime.now().timestamp()

            # check the detection processes
            for detector in self.detectors.values():
                detection_start = detector.detection_start.value  # type: ignore[attr-defined]
                # issue https://github.com/python/typeshed/issues/8799
                # from mypy 0.981 onwards
                if detection_start > 0.0 and now - detection_start > 10:
                    logger.info(
                        "Detection appears to be stuck. Restarting detection process..."
                    )
                    detector.start_or_restart()
                elif (
                    detector.detect_process is not None
                    and not detector.detect_process.is_alive()
                ):
                    logger.info("Detection appears to have stopped. Exiting Frigate...")
                    restart_frigate()

            # catch a detector that is alive but no longer consuming frames
            self._check_detection_wedge(now)

            for entry in self._monitored:
                self._check_process(entry)

        logger.info("Exiting watchdog...")
