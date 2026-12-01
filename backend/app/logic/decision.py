"""In-memory foundation for traffic decisions and recent live detections."""

from __future__ import annotations

from threading import RLock
from typing import Any, ContextManager


class DecisionModule:
    """Cache decision configuration and the latest tracked vehicle detections."""

    MAX_RECENT_DETECTIONS = 10
    UNAVAILABLE_MESSAGE = (
        "Decision configuration is unavailable. Restart the backend after "
        "database connectivity has been restored."
    )

    def __init__(
        self,
        vehicle_classes: list[dict[str, Any]],
        pairing_rules: list[dict[str, Any]],
        *,
        unavailable_error: str | None = None,
    ) -> None:
        self.vehicle_classes = {
            row["class_code"]: dict(row) for row in vehicle_classes
        }
        self.pairing_rules = {
            (row["class_a_id"], row["class_b_id"]): row["allowed"]
            for row in pairing_rules
        }
        self.unavailable_error = unavailable_error
        self._recent_detections: list[dict[str, Any]] = []
        self._active_tracks: dict[int, set[int]] = {}
        self._next_detection_id = 1
        self._lock = RLock()

    @classmethod
    def load(
        cls,
        connection: Any,
        cursor: Any,
        database_lock: ContextManager[Any],
    ) -> DecisionModule:
        """Read vehicle classes and pairing rules once from PostgreSQL."""
        if connection is None or cursor is None:
            raise RuntimeError("The database connection is unavailable.")

        try:
            with database_lock:
                cursor.execute(
                    "SELECT class_id, class_code, class_label, priority "
                    "FROM vehicle_classes ORDER BY class_id"
                )
                vehicle_classes = [dict(row) for row in cursor.fetchall()]
                cursor.execute(
                    "SELECT rule_id, class_a_id, class_b_id, allowed "
                    "FROM pairing_rules ORDER BY rule_id"
                )
                pairing_rules = [dict(row) for row in cursor.fetchall()]
                connection.commit()
        except Exception:
            connection.rollback()
            raise

        if not vehicle_classes:
            raise RuntimeError("The vehicle_classes table contains no classes.")

        return cls(vehicle_classes, pairing_rules)

    @classmethod
    def unavailable(cls) -> DecisionModule:
        """Create an explicitly unavailable module without retrying its load."""
        return cls([], [], unavailable_error=cls.UNAVAILABLE_MESSAGE)

    @property
    def is_available(self) -> bool:
        return self.unavailable_error is None

    def update_inference_status(
        self,
        inference_status: dict[str, Any],
    ) -> dict[str, Any]:
        """Collect newly observed tracks and return the frontend feed fields."""
        if not self.is_available:
            return {
                "live_detections": [],
                "decision_feed_available": False,
                "decision_feed_error": self.unavailable_error,
            }

        with self._lock:
            camera_results = inference_status.get("camera_results", {})
            for result in camera_results.values():
                camera_id = result["camera_id"]
                detections = result["detections"] if result["status"] == "ok" else []
                previous_tracks = self._active_tracks.get(camera_id, set())
                current_tracks: set[int] = set()
                timestamp = result["timestamp"]

                for detection in detections:
                    track_id = detection["track_id"]
                    is_new_track = (
                        track_id not in current_tracks
                        and track_id not in previous_tracks
                    )
                    current_tracks.add(track_id)
                    if not is_new_track or timestamp is None:
                        continue

                    self._recent_detections.append(
                        {
                            "detection_id": self._next_detection_id,
                            "camera_id": camera_id,
                            "timestamp": timestamp,
                            "class_code": detection["vehicle_class"],
                            "class_name": detection["class_name"],
                            "confidence": detection["confidence"],
                        }
                    )
                    self._next_detection_id += 1

                self._active_tracks[camera_id] = current_tracks

            self._recent_detections.sort(
                key=lambda detection: (
                    detection["timestamp"],
                    detection["detection_id"],
                ),
                reverse=True,
            )
            del self._recent_detections[self.MAX_RECENT_DETECTIONS:]

            return {
                "live_detections": [
                    dict(detection) for detection in self._recent_detections
                ],
                "decision_feed_available": True,
                "decision_feed_error": None,
            }
