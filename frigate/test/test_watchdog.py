import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from frigate.watchdog import (
    WEDGE_ESCALATE_S,
    WEDGE_SUSTAIN_S,
    FrigateWatchdog,
)


def val(v):
    """Stand in for a multiprocessing manager.Value proxy."""
    return SimpleNamespace(value=v)


def detector(detection_start=0.0):
    d = MagicMock()
    d.detection_start = val(detection_start)
    return d


def camera_metrics(camera_fps, detection_fps, skipped_fps):
    return SimpleNamespace(
        camera_fps=val(camera_fps),
        detection_fps=val(detection_fps),
        skipped_fps=val(skipped_fps),
    )


def camera_config(enabled=True, detect_enabled=True):
    return SimpleNamespace(
        enabled=enabled,
        detect=SimpleNamespace(enabled=detect_enabled),
    )


def make_watchdog(detectors, cams):
    config = SimpleNamespace(cameras={name: camera_config() for name in cams})
    return FrigateWatchdog(detectors, cams, config, stop_event=MagicMock())


class TestDetectionWedge(unittest.TestCase):
    def test_healthy_busy_not_wedged(self):
        # global detection_fps > 0 -> detector is alive
        wd = make_watchdog(
            {"onnx": detector(detection_start=123.0)},
            {
                "doorbell": camera_metrics(5.1, 6.2, 0.0),
                "deck": camera_metrics(5.1, 2.2, 0.0),
            },
        )
        self.assertFalse(wd._is_detection_wedged(now=1000.0))

    def test_quiet_night_not_wedged(self):
        # no motion -> detection_fps 0 AND skipped_fps 0; must NOT trip
        wd = make_watchdog(
            {"onnx": detector(detection_start=0.0)},
            {
                "doorbell": camera_metrics(5.1, 0.0, 0.0),
                "deck": camera_metrics(5.0, 0.0, 0.0),
            },
        )
        self.assertFalse(wd._is_detection_wedged(now=1000.0))

    def test_wedge_detected(self):
        # detector idle, zero detections, but frames piling up (skipped_fps high)
        wd = make_watchdog(
            {"onnx": detector(detection_start=0.0)},
            {
                "doorbell": camera_metrics(5.1, 0.0, 5.1),
                "deck": camera_metrics(106.0, 0.0, 106.0),
            },
        )
        self.assertTrue(wd._is_detection_wedged(now=1000.0))

    def test_mid_inference_not_wedged(self):
        # a detector mid-inference is the existing stuck-detection check's job
        wd = make_watchdog(
            {"onnx": detector(detection_start=999.0)},
            {"doorbell": camera_metrics(5.1, 0.0, 5.1)},
        )
        self.assertFalse(wd._is_detection_wedged(now=1000.0))

    def test_disabled_camera_ignored(self):
        # a camera with detection disabled must not be read as a wedge signal
        wd = make_watchdog(
            {"onnx": detector(detection_start=0.0)},
            {"back_yard": camera_metrics(5.0, 0.0, 5.0)},
        )
        wd.config.cameras["back_yard"] = camera_config(detect_enabled=False)
        self.assertFalse(wd._is_detection_wedged(now=1000.0))


class TestWedgeEscalation(unittest.TestCase):
    def _wedged_watchdog(self):
        det = detector(detection_start=0.0)
        wd = make_watchdog(
            {"onnx": det},
            {"doorbell": camera_metrics(5.1, 0.0, 5.1)},
        )
        return wd, det

    def test_escalates_detector_then_full_restart(self):
        wd, det = self._wedged_watchdog()

        with patch("frigate.watchdog.restart_frigate") as restart_frigate:
            # first observation: arm, but do not act yet
            wd._check_detection_wedge(now=0.0)
            det.start_or_restart.assert_not_called()

            # still wedged but before the sustain threshold: still no action
            wd._check_detection_wedge(now=WEDGE_SUSTAIN_S - 1)
            det.start_or_restart.assert_not_called()

            # sustained past the threshold: step 1 = restart the detector
            wd._check_detection_wedge(now=WEDGE_SUSTAIN_S)
            det.start_or_restart.assert_called_once()
            restart_frigate.assert_not_called()

            # still wedged, before escalate window: no full restart yet
            wd._check_detection_wedge(now=WEDGE_SUSTAIN_S + WEDGE_ESCALATE_S - 1)
            restart_frigate.assert_not_called()

            # still wedged past escalate window: step 2 = full restart
            wd._check_detection_wedge(now=WEDGE_SUSTAIN_S + WEDGE_ESCALATE_S)
            restart_frigate.assert_called_once()

    def test_captures_diagnostics_before_detector_restart(self):
        wd, det = self._wedged_watchdog()

        with patch("frigate.watchdog.restart_frigate"), patch.object(
            wd, "_capture_wedge_diagnostics"
        ) as cap:
            wd._check_detection_wedge(now=0.0)
            cap.assert_not_called()  # armed only; no action yet

            # sustained: step 1 fires -> capture must run, then the restart
            wd._check_detection_wedge(now=WEDGE_SUSTAIN_S)
            cap.assert_called_once()
            det.start_or_restart.assert_called_once()

    def test_capture_failure_does_not_block_restart(self):
        # An internal capture failure (e.g. /proc unreadable) is swallowed by the
        # method's own guard, so step-1 still restarts the detector.
        wd, det = self._wedged_watchdog()

        with patch("frigate.watchdog.restart_frigate"), patch(
            "frigate.watchdog.os.makedirs", side_effect=OSError("nope")
        ):
            wd._check_detection_wedge(now=0.0)
            wd._check_detection_wedge(now=WEDGE_SUSTAIN_S)  # must not raise
            det.start_or_restart.assert_called_once()

    def test_recovery_clears_state_no_restart(self):
        wd, det = self._wedged_watchdog()

        with patch("frigate.watchdog.restart_frigate") as restart_frigate:
            wd._check_detection_wedge(now=0.0)
            # detector recovers (now producing detections) before the threshold
            wd.camera_metrics["doorbell"].detection_fps.value = 6.0
            wd.camera_metrics["doorbell"].skipped_fps.value = 0.0
            wd._check_detection_wedge(now=WEDGE_SUSTAIN_S + 1)

            self.assertIsNone(wd._wedge_since)
            det.start_or_restart.assert_not_called()
            restart_frigate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
