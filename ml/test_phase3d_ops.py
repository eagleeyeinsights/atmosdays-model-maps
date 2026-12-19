import datetime as dt
from types import SimpleNamespace

import numpy as np
import pytest

from ml import delivery as d, issued, phase3d_grid as grid
from ml.phase3d import Frozen
from ml.phase3d_issue import verify
from ml.station_identity import eligible, usable_rows

RUN = "2026121800"
T = d.start(RUN)


def test_old_observations_never_shift_neighbors():
    inventory = [{"icao":"KAAA"},{"icao":"KGVW"},{"icao":"KBBB"}]
    rows = np.array([[0,1,50],[1,1,80],[2,1,45]],float)
    assert usable_rows(rows,inventory).tolist() == [[0,1,50],[2,1,45]]
    assert not eligible({"id":"72446603929"})
    assert "KGVW" not in issued.SITES
    with pytest.raises(ValueError):
        usable_rows(rows,inventory[:2])


def test_time_remaining_is_contiguous_and_not_rounded_up():
    times = list(range(6,241,6))
    issued_at = T + dt.timedelta(hours=8,minutes=15)
    a = d.timing(RUN,issued_at,times,6,240)
    assert a["first"] == 12 and a["remainingHours"] == 231.75 and not a["complete"]
    assert d.timing(RUN,issued_at,times+[246,252],6,240)["complete"]
    assert not d.timing(RUN,issued_at,times+[252],6,240)["complete"]
    assert d.timing(RUN,issued_at,range(1,49),1,48)["remainingHours"] == 39.75
    assert d.timing(RUN,issued_at,[],1,48)["last"] is None
    with pytest.raises(ValueError):
        d.timing(RUN,T-d.HOUR,times,6,240)


def test_late_uploads_other_cycles_and_operational_cannot_replace_eagle():
    def asset(f, run=RUN, hour=7):
        return dict(name=f+"-"+run+".npz",updated_at=(T+hour*d.HOUR).isoformat(),size=8192,state="uploaded")
    assets = [asset("aigefs_op"),asset("gefs"),asset("aifs"),asset("aigefs",hour=9)]
    assets += [asset(f,"2026121712") for f in d.RANGES]
    r = d.inventory(RUN,T+8*d.HOUR,assets)
    assert r["missingRanges"] == ["EAGLE"] and r["latestCommon"] == "2026121712"
    assert d.inventory(RUN,T+9*d.HOUR,assets)["missingDaily"] == ["IFS"]


def test_ensemble_gaps_fail_before_upload():
    from ml import ensarchive as a
    z = dict(leads=a.LEADS_AIGEFS, members=np.full(64,31),
             P=np.ones((64,2,len(a.AI_COLS))),cols=a.AI_COLS)
    d.require_complete("aigefs",z,2)
    z["members"][30] = 30
    with pytest.raises(ValueError):
        d.require_complete("aigefs",z,2)
    z["members"][30] = 31
    z["P"][36,1,1] = np.nan
    with pytest.raises(ValueError):
        d.require_complete("aigefs",z,2)


def test_unavailable_or_deferred_keeps_existing_fields(tmp_path,monkeypatch):
    monkeypatch.setenv("AI_3D_GRID",str(tmp_path))
    pa = SimpleNamespace(lats=[31.], lons=[-102.])
    assert grid.prepared(RUN,pa,print) is None
    assert grid.prepared("2026121812",pa,print) is None
    original = np.array([32.,np.nan])
    for h in (6,48,126,168):
        assert grid.rain(object(),h,None,original,print) is original
    assert grid.ranges(object(),6,None,"td",2,4,print)==(2,4)
    with pytest.raises(ValueError):
        Frozen(tmp_path,tmp_path,"2026121812")


def test_verification_waits_for_observations_and_pairs_at_exact_time():
    valid = T + 174*d.HOUR
    r = dict(version=1,mode="verification-only",run=RUN,issued=(T+10*d.HOUR).isoformat(),
             sites={"KAAA":[dict(lead=174,valid=valid.isoformat(),t=[60,56,64],ws=[3,1,5])]},
             operational={"sites":{"KAAA":[dict(valid=valid.isoformat(),t=57,ws=4)]}})
    assert verify(r,valid,None)["due"]==0
    check = verify(r,valid+d.HOUR,lambda *args:{("KAAA",valid):{"t":61}})
    assert check["due"]==1 and len(check["scores"])==1
    s = check["scores"][0]
    assert s["fullHoursFromIssue"]==164 and s["mae"]==1 and s["operationalMae"]==4
    assert s["paired"]==1 and s["coverage"]==1


def test_published_rain_is_scored_after_day_two(monkeypatch):
    from ml import rainlive, storm_verification as sv
    spec = dict(nx=1,ny=1,hours=[54,60,66,102,120,126],fields=["pop"],offsets={},scales={},missing=255)
    rows = issued.decode(spec, bytes([78,80,255,40,60,66]), 0, RUN, "unfamiliar", {},
                         {60:np.array([35]),120:np.array([50])})
    assert rows[0]["pop"] == 78 and rows[1]["priorPop"] == 35 and "pop" not in rows[2]
    record = dict(issued=(T+49*d.HOUR).isoformat(),run=RUN,sites={"KABC":dict(lat=30,lon=-95,rows=rows)})
    def mocked(hours,lat,lon):
        assert len(hours)==3
        return {hours[0]:np.array([1.]),hours[1]:np.array([np.nan])}
    monkeypatch.setattr(rainlive,"truth_at",mocked)
    report = sv.issued_rain([record],T+130*d.HOUR)
    assert report["3"]["paired"]["n"] == 1
    assert report["3"]["published"]["brier"] == .04
    assert report["3"]["prior"]["brier"] == .4225
    assert report["5"]["published"]["n"] == 0


def test_grid_is_only_enabled_after_same_cycle_success(monkeypatch):
    import os
    import subprocess
    calls = []
    monkeypatch.setenv("AI_3D_PACKAGE","preview")
    monkeypatch.delenv("AI_3D_GRID",raising=False)
    def missing(cmd,**kwargs):
        calls.append(cmd[-1])
        raise subprocess.TimeoutExpired(cmd,1)
    monkeypatch.setattr(subprocess,"run",missing)
    grid.prepare_run("2026121812")
    assert not calls
    grid.prepare_run(RUN)
    assert calls == [RUN] and "AI_3D_GRID" not in os.environ
    monkeypatch.setattr(subprocess,"run",lambda cmd,**kwargs: calls.append(cmd[-1]))
    grid.prepare_run(RUN)
    assert calls == [RUN,RUN] and os.environ["AI_3D_GRID"]=="preview"
    os.environ.pop("AI_3D_GRID")


def test_approved_grid_fields_do_not_change_the_baseline():
    from ml import rain, confidence
    values = np.ones(2)
    class Feeds:
        lon = np.array([-101.,-99.])
        def at(self,h):
            return dict(gefs=dict(t_mean=values,u_mean=values,v_mean=values),
                        aigefs=dict(t_mean=values,ws_mean=values),aifs={})
    class Candidate:
        shift = .02
        def band(self,h,v,x):
            return values,values*2,values*3
        def rain(self,h,x,p):
            return p+.01
    pair = Candidate(),Feeds()
    x = np.ones((2,len(confidence.FEATURES)))
    a,b = grid.ranges(pair,24,x,"ws",values,values,print)
    assert a.tolist()==[2.,2.] and b.tolist()==[3.,3.]
    p = grid.rain(pair,54,np.ones((2,len(rain.FEATURES))),values,print)
    assert np.allclose(p,2.) and np.all(values==1)
    for h in (48,126):
        assert grid.rain(pair,h,x,values,print) is values


def test_extended_grid_is_a_separate_temperature_and_wind_file(monkeypatch):
    from ml import mix_grid, verify as v
    coords = dict(mix_grid.GRID,nx=2,ny=1,west=-100.,south=40.)
    values = np.ones(2)
    class Feeds:
        lon = np.array([-100.,-99.9])
        def at(self,h):
            return dict(gefs=dict(t_mean=values,u_mean=values,v_mean=values),
                        aigefs=dict(t_mean=values,ws_mean=values),aifs={})
    class Candidate:
        def band(self,h,v,x):
            return (values * (23 if v=="t" else 2),
                    values * (6.2 if v=="t" else 4), values * (2.8 if v=="t" else 1.2))
    pair = Candidate(),Feeds()
    p,data,frames = grid.long_points(pair,coords)
    rows=issued.decode(p,data,1,RUN,"unfamiliar",{})
    assert len(data)==144 and list(frames)==list(range(174,241,6))
    assert rows[0]["tRange"]==[17,26] and rows[-1]["wsRange"]==[0,3]
    assert rows[-1]["valid"]==(T+240*d.HOUR).isoformat()
    site=dict(lat=40.,lon=-99.9,card=False)
    monkeypatch.setattr(issued,"SITES",{"KAAA":site})
    monkeypatch.setattr(d,"archive_receipt",lambda *args:{})
    seen=[]
    monkeypatch.setattr(issued,"api",lambda key,body:seen.append(body) or {"created":True})
    base=dict(p,hours=[6,12])
    issued.capture({"run":RUN,"points":base},bytes(24),{},T+d.HOUR,extension=(p,data))
    r=seen[0]
    assert len(r["sites"]["KAAA"]["rows"])==14
    assert not r["spotCoverage"]["complete"]
    report=v.Report({("KAAA",T+240*d.HOUR):{"t":22,"ws":2}})
    report.grid(r)
    assert report.stats["extended","t","day","10"]["inside"]==1
    assert report.stats["grid","t","day","7"]["scheduled"]==0
    monkeypatch.setattr(Candidate,"band",lambda *args:(values*np.nan,values,values))
    with pytest.raises(ValueError):
        grid.long_points(pair,coords)
