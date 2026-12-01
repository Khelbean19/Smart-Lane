from datetime import datetime

import pytest

from app.services import report_service


def test_to_utc_converts_pht_to_utc():
    assert report_service.to_utc(datetime(2026, 12, 2, 8, 0)) == datetime(2026, 12, 2, 0, 0)


def test_today_range_uses_the_pht_day():
    # 17:00 UTC on 1 Dec is already 01:00 PHT on 2 Dec.
    start, end = report_service.today_range_pht(datetime(2026, 12, 1, 17, 0))
    assert start == datetime(2026, 12, 2, 0, 0)
    assert end == datetime(2026, 12, 3, 0, 0)


def test_csv_has_header_and_rows():
    body = report_service.to_csv(["Hour", "Total"], [["08:00", 3]]).decode("utf-8-sig")
    assert body.splitlines() == ["Hour,Total", "08:00,3"]


def test_pdf_is_a_pdf_even_without_rows():
    assert report_service.to_pdf("Traffic volume", "sub", ["Hour"], []).startswith(b"%PDF")


def test_unknown_report_type_is_rejected():
    with pytest.raises(ValueError):
        report_service.build_table("Nope", None, datetime.now(), datetime.now(), None)
