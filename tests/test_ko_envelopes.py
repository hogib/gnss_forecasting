import datetime as dt
import io

import numpy as np
from obspy import Stream, Trace, UTCDateTime

from gnss_forecasting import ko_envelopes as ke


def _mseed(x, fs, start, cha="BHZ", loc=""):
    tr = Trace(data=x.astype(np.int32), header={"network": "KO", "station": "TEST", "location": loc,
                                                 "channel": cha, "sampling_rate": fs, "starttime": start})
    buf = io.BytesIO()
    Stream([tr]).write(buf, format="MSEED", encoding="STEIM2")
    return buf.getvalue()


def test_sine_lands_in_its_band_and_gap_is_nan():
    fs, amp, day = 50.0, 1000.0, dt.date(2012, 6, 15)
    start = UTCDateTime(2012, 6, 15) - ke.PAD
    n = int((ke.DAY + 2 * ke.PAD) * fs)
    t = np.arange(n) / fs
    x = amp * np.sin(2 * np.pi * 1.0 * t)
    raw_a = _mseed(x[: n // 2], fs, start)
    gap = int(300 * fs)                                    # a 5-minute hole in the middle of the day
    raw_b = _mseed(x[n // 2 + gap:], fs, start + (n // 2 + gap) / fs)
    env, got_fs, cov, gaps = ke.day_envelope(raw_a + raw_b, "BHZ", "", day)
    assert env.shape == (len(ke.BANDS), ke.DAY) and env.dtype == np.float16 and got_fs == fs
    assert gaps == 1 and 0.99 < cov < 1.0
    rms = 10 ** env.astype(np.float64)
    quiet = slice(3600, 7200)
    assert abs(np.nanmedian(rms[1, quiet]) / (amp / np.sqrt(2)) - 1) < 0.01      # 0.5-2 Hz holds the sine
    assert np.nanmedian(rms[0, quiet]) < 0.01 * amp and np.nanmedian(rms[2, quiet]) < 0.01 * amp
    mid = ke.DAY // 2 + 60                                 # inside the hole
    assert np.isnan(env[:, mid]).all()


def test_candidates_prefer_bhz_and_respect_epochs():
    e = [("HHZ", "", dt.datetime(2010, 1, 1), dt.datetime(2020, 1, 1)),
         ("BHZ", "", dt.datetime(2008, 1, 1), dt.datetime(2012, 1, 1))]
    assert ke.candidates(e, dt.date(2011, 5, 1)) == [("BHZ", ""), ("HHZ", "")]
    assert ke.candidates(e, dt.date(2013, 5, 1)) == [("HHZ", "")]
    assert ke.candidates(e, dt.date(2009, 5, 1)) == [("BHZ", "")]


def test_shards_split_the_stations_without_overlap():
    st = ["D", "A", "C", "B", "E"]
    a, b = ke.shard_stations(st, "0/2"), ke.shard_stations(st, "1/2")
    assert a == ["A", "C", "E"] and b == ["B", "D"]
    assert ke.shard_stations(st, "0/1") == sorted(st)


def test_held_out_list_is_read():
    held = set(ke.HELD_OUT.read_text().split())
    assert {"SLVT", "MRMT", "MARM"} <= held


def test_test_era_is_refused(tmp_path):
    assert ke.main(["--out", str(tmp_path), "--end", "2016-02-01", "--log", str(tmp_path / "x.log")]) == 2
