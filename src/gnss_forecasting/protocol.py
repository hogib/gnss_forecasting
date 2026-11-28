"""The forecast question and the split, fixed in one place (decided by the user on 2026-11-28).

Question: for a 0.5-degree grid cell and an issue day d (the forecast uses data up to the end of day d, UTC),
does an earthquake of magnitude >= 5 (catalog/events_m5_usgs.csv) have its epicentre in the cell between
d+1 00:00 and d+15 00:00 (the next 14 days)? Two variants are scored: every such event, and mainshocks only
(no earlier M >= 5 of the list within 100 km in the previous 60 days). The mainshock variant is the headline.

Cells: those whose centre lies within 100 km of a GNSS station with at least a year of daily solutions in
the development years.

Split by issue day: train 2009-01-01 to 2013-12-31, validation 2014-01-01 to 2015-12-31, test 2016-01-01 on.
Issue days whose 14-day window crosses a boundary are purged (no label), so no window of one part reaches into
the next: the last train issue day is 2013-12-17, the last validation one 2015-12-17. Nothing is computed on the
test years until the user declares a freeze.
"""

import datetime as dt

BOX = (35.5, 42.5, 25.5, 45.0)            # lat0, lat1, lon0, lon1
CELL_DEG = 0.5
STATION_RADIUS_KM = 100.0
MIN_STATION_DAYS = 365                    # daily solutions in the development years

MIN_MAG = 5.0
HORIZON_DAYS = 14
MAINSHOCK_RADIUS_KM = 100.0
MAINSHOCK_DAYS = 60

DEV_START = dt.date(2009, 1, 1)
VAL_START = dt.date(2014, 1, 1)
TEST_START = dt.date(2016, 1, 1)

EARTH_RADIUS_KM = 6371.0


def split_of(day: dt.date) -> str:
    """train / val / purged / test for an issue day."""
    end = day + dt.timedelta(days=HORIZON_DAYS + 1)          # the window is [day+1, day+15)
    if day < DEV_START:
        return "before"
    if day >= TEST_START:
        return "test"
    if day < VAL_START:
        return "train" if end <= VAL_START else "purged"
    return "val" if end <= TEST_START else "purged"
