from threading import RLock

from app.logic.decision import DecisionModule


class FakeConnection:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


class FakeCursor:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.queries = []

    def execute(self, query):
        self.queries.append(query)

    def fetchall(self):
        return next(self.rows)


def configured_module():
    return DecisionModule(
        [
            {
                "class_id": 1,
                "class_code": "2W",
                "class_label": "Two-wheeler",
                "priority": 1,
            },
            {
                "class_id": 2,
                "class_code": "4W",
                "class_label": "Four-wheeler",
                "priority": 2,
            },
        ],
        [
            {
                "rule_id": 1,
                "class_a_id": 1,
                "class_b_id": 1,
                "allowed": True,
            }
        ],
    )


def inference_status(detections, *, timestamp=100.0, status="ok"):
    return {
        "camera_results": {
            "7": {
                "camera_id": 7,
                "timestamp": timestamp,
                "status": status,
                "detections": detections,
            }
        }
    }


def detection(track_id, *, confidence=0.9):
    return {
        "track_id": track_id,
        "vehicle_class": "4W",
        "class_name": "car",
        "confidence": confidence,
    }


def test_load_fetches_vehicle_classes_and_pairing_rules_once():
    connection = FakeConnection()
    cursor = FakeCursor(
        [
            [
                {
                    "class_id": 1,
                    "class_code": "2W",
                    "class_label": "Two-wheeler",
                    "priority": 1,
                }
            ],
            [
                {
                    "rule_id": 1,
                    "class_a_id": 1,
                    "class_b_id": 1,
                    "allowed": True,
                }
            ],
        ]
    )

    module = DecisionModule.load(connection, cursor, RLock())

    assert len(cursor.queries) == 2
    assert "FROM vehicle_classes" in cursor.queries[0]
    assert "FROM pairing_rules" in cursor.queries[1]
    assert module.vehicle_classes["2W"]["priority"] == 1
    assert module.pairing_rules[(1, 1)] is True
    assert connection.commits == 1


def test_recent_detection_feed_deduplicates_tracks_and_keeps_ten():
    module = configured_module()
    snapshot = [detection(track_id) for track_id in range(12)]
    snapshot.append(detection(0))
    module.update_inference_status(
        inference_status(snapshot)
    )

    first_update = module.update_inference_status(
        inference_status(snapshot)
    )

    assert len(first_update["live_detections"]) == 10
    assert [row["detection_id"] for row in first_update["live_detections"]] == list(
        range(12, 2, -1)
    )
    assert first_update["decision_feed_available"] is True
    assert first_update["live_detections"][0]["class_code"] == "4W"
    assert first_update["live_detections"][0]["class_name"] == "car"
    assert first_update["live_detections"][0]["confidence"] == 0.9


def test_track_can_be_added_again_after_it_leaves_a_camera_snapshot():
    module = configured_module()
    module.update_inference_status(inference_status([detection(3)]))
    module.update_inference_status(inference_status([]))

    result = module.update_inference_status(inference_status([detection(3)]))

    assert [row["detection_id"] for row in result["live_detections"]] == [2, 1]


def test_unavailable_module_reports_feed_error_without_detections():
    module = DecisionModule.unavailable()

    result = module.update_inference_status(inference_status([detection(1)]))

    assert result["live_detections"] == []
    assert result["decision_feed_available"] is False
    assert result["decision_feed_error"] == DecisionModule.UNAVAILABLE_MESSAGE