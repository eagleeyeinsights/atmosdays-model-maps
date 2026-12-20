"""Exercise published bytes, receipt integrity, observation matching and report denominators."""
import datetime as dt
import io
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import render_models as rm
from ml import issued, mix_grid, verify
from ml.issued import HOUR, start

RUN = "2026121500"
T = start(RUN)


def sample():
    grid = dict(mix_grid.GRID, nx=1, ny=1, hours=[6, 12, 18], west=-97, south=33)
    conf = {"cuts": {"t": [3, 5]}, "b3": {"cuts": {"t": [4, 6]}}}
    values = dict(t=75., td=80., ws=0., gust=13., tlo=3.4, thi=4.2, wlo=1., whi=5., glo=6., ghi=8., mix3b=5)
    fields = {k: np.array([[v]]) for k, v in values.items()}
    hours = {6: fields, 12: dict(fields, thi=np.array([[np.nan]]))}
    with patch.object(mix_grid, 'GRID', grid), patch('ml.conf_grid.manifest', return_value=conf), \
            patch("ml.mix3b_grid.manifest", return_value={"fields": ["t","ws"], "buildId":"xyz"}):
        data = mix_grid.points_bytes(hours, grid["hours"])
    return grid, data, hours


def test_snapshot_matches_map_and_spot_bytes():
    p, data, hours = sample()
    rows = issued.decode(p, data, 0, RUN, "unfamiliar", {})
    r = rows[0]
    assert r["tRange"] == [72, 79] and r["wsRange"] == [0, 5]
    assert r["mask"] == 5 and r["tTier"] == "high" and r["td"] == 75
    assert mix_grid.temperature_width(hours[6])[0, 0] == 7
    assert np.isnan(mix_grid.temperature_width(hours[12])[0, 0])
    assert "tRange" not in rows[1] and rows[2]["t"] is None
    with pytest.raises(ValueError):
        issued.decode(p, data[:-1], 0, RUN, "training", {})


def test_width_layer_present_only_on_supported_leads():
    spec = rm.MODELS["atmosai"]
    assert "trange" in spec["maps"] and rm.FIELD_GROUPS["trange"] == "Chances"
    assert spec["plan"] == "weatherplus" and "trange" not in rm.MODELS["gefs"]["maps"]
    ar = rm.area("conus")
    w = np.full((290, 600), 7.)
    w[:, :300] = np.nan
    px = mix_grid.range_pixels(w, ar)
    assert np.nanmin(px) == 7
    with patch.object(mix_grid, "shown_maps", return_value=["trange"]), \
            patch.object(mix_grid, "temperature_width", return_value=w):
        assert not mix_grid.draw({}, 1)
        pic = mix_grid.draw({}, 6)["trange"]
        rgba = np.array(Image.open(io.BytesIO(pic)).convert("RGBA"))
        assert (rgba[..., 3] == 0).any() and (rgba[..., 3] > 0).any()
        assert np.all(rgba[np.isnan(px), 3] == 0)


def test_capture_and_reporting_without_network(tmp_path, monkeypatch):
    p, data, hours = sample()
    db = {}
    def api(key, body=None, method=None):
        if body is None:
            return db.get(key, {"missing": True})
        db[key] = body
        return {"created": True}
    from ml import delivery
    monkeypatch.setattr(delivery, "archive_receipt", lambda *args: {})
    monkeypatch.setattr(issued, "api", api)
    monkeypatch.setattr(verify, "api", api)
    monkeypatch.setattr(mix_grid, "MODEL_DIR", str(tmp_path))
    (tmp_path / "stations.json").write_text('[{"lat":33,"lon":-97}]')
    monkeypatch.setattr(issued, "SITES", {"KABC":dict(lat=33,lon=-97,group="training",card=False)})
    issued.capture({"run":RUN,"points":p}, data, hours, T + 7*HOUR)
    receipt = db["grid/"+RUN]
    assert receipt["build"] == "xyz" and receipt["sites"]["KABC"]["group"] == "training"
    monkeypatch.setattr(verify, "airports", lambda *a: {("KABC", T+12*HOUR): {"t": 75.5}})
    monkeypatch.setattr(verify, "add_gusts", lambda *a: None)
    result = verify.verify(T, T+16*verify.DAY, True)
    assert result["availability"]["missingReceipts"] == 13
    assert db["report/"+RUN] == result
    s = next(r for r in result["scores"] if r["field"] == "t" and r["by"] == "total")
    assert s["alreadyValid"] == 1 and s["missingPoint"] == 1 and s["missingRange"] == 1
    assert s["paired"] == 1 and s["mae"] == .5 and s["coverage"] is None
    assert 'KABC' not in verify.summary(result)
    with pytest.raises(ValueError):
        verify.verify(T, T+verify.DAY)


def test_airport_retry_discards_truncated_body(monkeypatch):
    from http.client import IncompleteRead

    class Truncated(io.BytesIO):
        def read(self):
            raise IncompleteRead(b"station,valid,tmpf,dwpf,sknt\nDAL,2026-12-15 00:00,99,65,5\n", 718)

    good = io.BytesIO(b"station,valid,tmpf,dwpf,sknt\nDAL,2026-12-15 00:00,50,28,4\n")
    monkeypatch.setattr(verify.time, "sleep", lambda _: None)
    with patch.object(verify.urllib.request, "urlopen", side_effect=[Truncated(), good]) as fetch:
        obs = verify.airports(["KDAL"], T, T + verify.DAY)
        assert fetch.call_count == 2 and fetch.call_args_list[0] == fetch.call_args_list[1]
        assert list(obs) == [("KDAL", T)] and obs["KDAL", T]["t"] == 50
    with patch.object(verify.urllib.request, "urlopen", side_effect=[Truncated() for _ in range(3)]) as fetch:
        assert verify.airports(["KDAL"], T, T + verify.DAY) == {}
        assert fetch.call_count == 3


def test_airport_matching_interval_and_missing():
    text = ("station,valid,tmpf,dwpf,sknt\nDFW,2026-12-14 23:40,63,M,12\n"
            "DFW,2026-12-14 23:53,65,62,10\nDAL,2026-12-15 00:05,M,M,0\n")
    obs = verify.readings(text)
    assert obs["KDFW", T] == dict(t=65,td=62,ws=pytest.approx(11.50779448))
    assert obs["KDAL", T] == {"ws":0}
    assert verify.interval([72, 79], 79) == (1, 7, 7)
    assert verify.interval([72, 79], 81) == (0, 7, 27)
    with pytest.raises(ValueError):
        verify.interval([79,72], 73)


def test_card_uses_local_periods_excludes_incomplete_observations():
    hs = [dict(time=(T+i*HOUR).isoformat(), isDaytime=13 <= i < 24 or i >= 37, anchor=i%6 == 0,
               tempF=68, tempRangeF=[64,70], windMph=5, dewF=35) for i in range(12,39)]
    days = [dict(hours=hs[:1],isDaytime=False),
            dict(hours=hs[1:-2],isDaytime=True, hiF=68,loF=50,hiRangeF=[66,70],loRangeF=[47,53],
                 confidence="high", gustMph=17, gustRangeMph=[10,28]),
            dict(hours=hs[-2:],isDaytime=True,hiF=70)]
    card = dict(timeZone="America/Chicago", days=days, rows=[])
    snap = dict(card=card, run=RUN, issued=T.isoformat(), id="KDFW")
    obs = {("KDFW",T+i*HOUR):dict(t=69 if i<24 else 51, gust=15) for i in range(12,44) if i != 30}
    report = verify.Report(obs)
    report.card(snap, {"group":"unfamiliar"})
    assert report.stats["daily","high","total","all"]["inside"] == 1
    assert report.stats["daily","low","total","all"]["missingTruth"] == 1
    assert report.stats["daily","gustMax6h","total","all"]["missingTruth"] == 1
    assert report.availability["partial/high"] == 1
    assert report.stats["interpolated","t","total","all"]["paired"] == 22


def test_site_bias_is_past_only_and_each_day_counts_once():
    report = verify.Report({})
    report.bias["KDFW",T] = [1,3]
    report.bias["KDFW",T+HOUR] = [4]
    report.bias["KDFW",T+verify.DAY] = [-1]
    report.bias["KDFW",T+3*verify.DAY] = [500]
    assert report.tuning({},T+2*verify.DAY)["sites"]["KDFW"] == {"days":2,"biasF":1.0}


def test_compare_keeps_whole_events_and_rejects_point_changes():
    from ml.compare_issued import compare
    def entry(run, edges, t=70):
        return dict(run=run, issued=T.isoformat(), sites={"KDFW": dict(cell=25, group="unfamiliar",
                    rows=[dict(valid=(start(run)+6*HOUR).isoformat(), lead=6, t=t, tRange=edges)])})
    def pair(event, run, t=70):
        truth = {"sites":{"KDFW":{(start(run)+6*HOUR).isoformat():{"t":71}}}}
        return (event, entry(run,[64,76]), entry(run,[67,73],t), truth)
    a, b, c = pair("front",RUN), pair("front","2026121512"), pair("quiet","2026121600")
    result = compare([a,b,c],"t",True)
    assert result["event90Pct"] == [50,50]
    assert result["events"] == 2 and result["pairs"] == 3
    assert compare([pair("front",RUN,71)],"t",False)["gainPct"] == 100
    with pytest.raises(ValueError):
        compare([pair("front",RUN,71)],"t",True)
    with pytest.raises(ValueError):
        compare([a,a],"t",False)
