"""The forecast question and the split, fixed in one place (decided by the user on 2026-11-28).

Question: for a 0.5-degree grid cell and an issue day d (the forecast uses data up to the end of day d, UTC),
does an earthquake of magnitude >= 5 (catalog/events_m5_usgs.csv) have its epicentre in the cell between
d+1 00:00 and d+15 00:00 (the next 14 days)? Two variants are scored: every such event, and mainshocks only.
The mainshock variant is the headline.

Mainshock (changed by the user on 2026-11-28, before any validation score; it replaced "no earlier M >= 5
within 100 km in 60 days", which let long aftershock sequences such as Van 2011 through): an event is not a
mainshock when it falls inside the Gardner-Knopoff window of an earlier event of the list that is at least as
large: distance 10^(0.1238 M + 0.983) km, time 10^(0.5409 M - 0.547) days for M < 6.5 and
10^(0.032 M + 2.7389) days for M >= 6.5, M the earlier event's magnitude (the fit summarised by van Stiphout
et al., CORSSA; constants checked against the OpenQuake HMTK implementation on 2026-11-28).

Validation success rule (decided by the user on 2026-11-28, before any validation score). Validation is
scored once, with every model fixed beforehand. Primary comparison, on y_main: rivals + GNSS against rivals,
both fitted on the train issue days and scored on the validation issue days, by ROC AUC. Pass when the AUC gain
is positive and above the 95th percentile of NULL_RUNS time-slide nulls (each null shifts every cell's GNSS
features circularly in time over the development years by its own random offset of at least a year, refits on
train, scores validation). Reported, not judged: GNSS alone, y_all, event-level hits. Secondary comparisons
(broadband, broadband + GNSS) are judged the same way with Holm's correction over them. With about 9
validation mainshocks only a large gain can pass; a fail means not detected, not absent.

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
GK_SPLIT_MAG = 6.5
NULL_RUNS = 200


def gk_window(mag: float) -> tuple[float, float]:
    """Gardner-Knopoff window after an event of magnitude mag: (distance km, time days)."""
    km = 10 ** (0.1238 * mag + 0.983)
    days = 10 ** (0.032 * mag + 2.7389) if mag >= GK_SPLIT_MAG else 10 ** (0.5409 * mag - 0.547)
    return km, days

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
