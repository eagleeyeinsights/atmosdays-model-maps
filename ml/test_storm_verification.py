import datetime as dt
import gzip
import json
from unittest.mock import patch

import numpy as np
import render_models as rm
from ml import issued, rainlive, storm_grid as sg, storm_score as ss, storm_verification as sv, verify


def test_fallback_cannot_vote_twice_and_missing_pixels_do_not_vote_dry():
    rate = np.ones((3, 3))
    run = "2026030112"
    got = []
    def earlier(r, h, ar, rain_only):
        got.append((r, h))
        return {"rate": rate}
    with patch.object(sg, "hour", return_value={"from": "2026030106", "rate": rate}), \
         patch.object(sg, "_hrrr_hour", earlier):
        assert sg.nearby(run, 36, {}, None, None) is None
        assert got == [("2026030100", 48)]
        assert sg.nearby(run, 30, {}, None, None).min() > 60
    missing = np.full_like(rate, np.nan)
    assert np.isnan(sg.near_chance([rate, rate, missing])).all()
    np.testing.assert_allclose(sg.near_chance([rate]*3+[missing]), sg.near_chance([rate]*3))


def test_total_after_detail_cannot_fill_a_missing_interval():
    with patch.object(sg, "six", return_value=np.ones((1, 2))):
        rain = {48: dict(scale=1., total=np.ones((1, 2))), 54: dict(total=np.array([[2., np.nan]]))}
        v = sg.total("testTotal", 54, rain, None, lambda x, ar: x)
        np.testing.assert_allclose(v, [[9., np.nan]])


def test_compare_tracks_partial_events_without_bridging_gaps():
    o = np.zeros((48, 5))
    p = np.zeros_like(o)
    o[3:6, :3] = .1
    p[4:7, 1:4] = .1
    p[4, 2] = np.nan
    r = sv.compare({"ai": p, "hrrr": o}, o, [.01, .1])
    t = r["ai"]["timing"]
    assert (t["pairs"], t["hits"], t["misses"], t["falseAlarms"]) == (4, 1, 1, 1)
    assert all(t[k]["biasHours"] == 1 for k in ("first", "peak", "last"))
    assert r["ai"]["changes"]["develop"]["pairs"] == 47*5 - 2
    assert r["hrrr"]["1-6"]["0.1"]["pairs"] == 29
    assert r["ai"]["37-48"]["0.1"]["csi"] is None
    assert sv.reliability(np.array([0., 100., np.nan]), np.array([0., 1., 1.]))["brier"] == 0
    json.dumps(r, allow_nan=False)


def test_score_all_hours_on_same_pixels_and_separate_legacy(monkeypatch):
    from ml import rain_grid
    ar = rm.Area((-100, 30, -90, 40), 20)
    q = np.full((ar.height, ar.width), .1)
    q[0,0] = np.nan
    monkeypatch.setattr(rm, "area", lambda k: ar)
    monkeypatch.setattr(rain_grid, "whole_run", lambda *a, **kw: {})
    monkeypatch.setattr(sg, "_hrrr_hour", lambda *a, **kw: {"rate":q})
    monkeypatch.setattr(ss, "observed", lambda *a: np.full_like(q, .1))
    r = ss.update(None, ["2026010112"], log=lambda *a: None)
    assert r["complete48"]["maps"] == 48 and r["runs"][0]["hours"] == list(range(1, 49))
    assert r["runs"][0]["observed"]["px"] == 48*(q.size-1)
    del r["runs"][0]["hours"]
    assert ss.update(r, [])["complete48"] == {}


def test_scan_nearest_across_midnight_and_no_coverage(monkeypatch):
    t = issued.start("2026010100")
    def scans(day):
        return [(t+dt.timedelta(seconds=-30 if day=="20251231" else 55), day)]
    monkeypatch.setattr(sv, "scans", scans)
    grid = rm.Grid(np.array([[-999., -99., 40.]]), 0, 1, 0, 1)
    ar = rm.PointArea(dict(ny=1, nx=3, step=1, south=0, west=0))
    with patch.object(rm, "get", return_value=gzip.compress(b"z")), patch.object(rm, "decode", return_value=grid):
        values, offset = sv.radar_truth("2026010100", ar, (np.array([0]*3),np.arange(3)))
        assert offset == -30
        np.testing.assert_allclose(values,[np.nan,np.nan,40.])


def test_first_publication_excludes_elapsed_hours_and_protects_missing_data(monkeypatch):
    run = "2026022812"
    t = issued.start(run)
    monkeypatch.setattr(issued, "SITES", {"KABC": dict(lat=33., lon=-97.)})
    ar = rm.Area((-100., 30., -94., 36.), 30)
    monkeypatch.setattr(rm, "area", lambda k: ar)
    q = np.full((ar.height, ar.width), .2)
    g = {"rate":q, "from":run, "rawRain":[0.]}
    fields = dict(storm=g, refc=q*210, rawRadar=[38.], near_px=q*100)
    assert "radar" not in sv.frame(fields, {"rain1"}, ar)
    row = sv.frame(fields, {"rain1","radar","stormnear"}, ar)
    frames = {str(h): row for h in (1, 2, 3, 4, 5, 6, 7, 48)}
    frames["5"] = dict(row, source="2026022806")
    frames["48"] = sv.frame(fields, {"rain1","radar"}, ar)
    site = dict(lat=33.,lon=-97.,rows=[dict(lead=h, pop=80, rain=.2) for h in (6,12)])
    receipt = dict(run=run, issued=(t+1.5*issued.HOUR).isoformat(), sites={"KABC":site},
                   storms=dict(version=1,sites=["KABC"],frames=frames))
    def obs(valid, ar):
        if valid=="2026022816":
            raise OSError()
        return q
    monkeypatch.setattr(ss,"observed",obs)
    monkeypatch.setattr(sv,"radar_truth",lambda *args:(np.array([42.]), 10))
    monkeypatch.setattr(rainlive,"truth_at",lambda times,*args:{h:np.array([5.08]) for h in times})
    r = sv.verify(receipt)
    assert r["standIn"] == [5] and r["missingQpe"] == [4] and r["firstFullHour"] == 3
    assert r["rain"]["ai"]["1-6"]["0.1"]["hits"] == 2
    assert r["rain"]["hrrr"]["37-48"]["0.1"]["misses"] == 1
    assert r["radar"]["ai"]["1-6"]["40"]["hits"] == 4
    assert r["nearby"]["1-6"]["brier"] == .64 and r["spot"]["1-24"]["nAmount"] == 1
    assert r["rain"]["ai"]["timing"]["pairs"] == 0
    assert "37-48" in verify.summary(dict(storms=r, scores=[], availability={}))
    json.dumps(r,allow_nan=False)
