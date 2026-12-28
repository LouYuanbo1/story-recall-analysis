from __future__ import annotations


TIMEPOINT_ORDER = ("immediate", "40min", "4h", "48h")
TIMEPOINT_HOURS = {
    "immediate": 0.0,
    "40min": 40.0 / 60.0,
    "4h": 4.0,
    "48h": 48.0,
}
TIMEPOINT_LABELS_RU = {
    "immediate": "Сразу",
    "40min": "40 мин",
    "4h": "4 ч",
    "48h": "48 ч",
}
