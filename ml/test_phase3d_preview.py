"""Offline checks of the private publication boundary and observation pairing."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from ml import delivery as d, ensarchive as ea, issued, phase3d_preview as pv, verify

RUN = "2026121800"
INIT = d.start(RUN)
HASH = "a"*64


def samples():
    rows = [dict(lead=h, valid=(INIT+h*d.HOUR).isoformat(), t=60, ws=8, td=45, gust=15,
                 tRange=[55, 65], wsRange=[5, 11], pop=20) for h in range(6,169,6)]
    original = dict(version=1, status="issued", run=RUN, issued=(INIT+8*d.HOUR).isoformat(),
                    layout={"hours": list(range(6,169,6))}, sha256="b"*64, mapCoverage={},
                    sites={"KAAA": dict(cell=5, lat=40, lon=-95, rows=rows, group="training", card=False)})
    new = copy.deepcopy(original)
    new.update(issued=(INIT+10*d.HOUR).isoformat(), sha256="c"*64, extendedSha256="d"*64,
               extendedHours=list(range(174,241,6)))
    staged = new["sites"]["KAAA"]["rows"]
    for row in staged:
        if 48 < row["lead"] <= 120:
            row.update(priorPop=20, pop=30)
    staged.extend(dict(lead=h,valid=(INIT+h*d.HOUR).isoformat(),t=61,ws=9,tRange=[56,66],
                       wsRange=[6,12],product="extended") for h in new["extendedHours"])
    return original, new


def test_preview_requires_matching_issuance_and_every_rain_window():
    original, new = samples()
    assert pv.pair(new,original,HASH)["matchedRain"] == {i:1 for i in range(54,121,6)}
    assert new["changedBaselineRows"] == 0 and new["baselineSha256"] == original["sha256"]
    for mutate in [lambda r:r.update(run="2026121812"), lambda r:r.update(issued=INIT.isoformat()),
                   lambda r:r["sites"]["KAAA"].update(cell=8),
                   lambda r:r["sites"]["KAAA"]["rows"].pop(),
                   lambda r:r["sites"]["KAAA"]["rows"][8].update(priorPop=70),
                   lambda r:r["sites"]["KAAA"]["rows"][12].update(valid=INIT.isoformat())]:
        other = copy.deepcopy(new)
        mutate(other)
        with pytest.raises(ValueError):
            pv.pair(other,original,HASH)


def test_shadow_is_local_until_checked_and_receipt_is_write_once(monkeypatch):
    original, new = samples()
    saved = {"grid/"+RUN:original}
    def api(key,body=None):
        if body is None:
            return saved.get(key,{})
        assert key == "shadow/"+RUN and body["mode"] == "verification-only"
        assert key not in saved
        saved[key] = body
        return dict(created=True)
    steps = []
    def execute(cmd,env,**kw):
        assert not any(k in env for k in ("MODELS_UPLOAD_KEY","AI_3D_PACKAGE","AI_3D_RELEASE","GH_TOKEN"))
        assert "--upload" not in cmd and kw["check"]
        if "--out" in cmd:
            assert env["AI_3D_GRID"]
            folder = Path(cmd[cmd.index("--out")+1])
            folder.mkdir()
            (folder/"private-issue.json").write_text(json.dumps(new))
        steps.append(cmd[1])
    monkeypatch.setattr(issued, "api", api)
    monkeypatch.setattr(pv.subprocess,"run", execute)
    monkeypatch.setenv("MODELS_UPLOAD_KEY","fixture")
    monkeypatch.setenv("AI_3D_PACKAGE","must-not-be-inherited")
    monkeypatch.setenv("AI_3D_RELEASE","on")
    monkeypatch.setattr(pv,"package",lambda *a: steps.append("package"))
    monkeypatch.setattr(ea,"noaa_get",lambda *a: b"")
    now = INIT + 10*d.HOUR
    assert "window" in pv.preview(INIT,HASH)
    assert "waiting for EAGLE" in pv.preview(now,HASH)
    assert not steps
    assert "package verified" in pv.preview(now,HASH,True)
    assert steps == ["package"] and len(saved) == 1
    monkeypatch.setattr(ea,"noaa_get",lambda *a: b"idx")
    assert "issue saved" in pv.preview(now,HASH)
    assert "already stored" in pv.preview(now,HASH)
    assert steps == ["package","package","-m","render_models.py"]
    assert saved["grid/"+RUN] == samples()[0]


def test_package_uses_the_publisher_identity_and_never_follows_redirects(monkeypatch, tmp_path):
    import io
    from email.message import Message
    from render_models import UA

    class LocalOrigin:
        def open(self, request, timeout):
            assert request.full_url == ("https://atmosdays.eagleeyeinsightsllc.com" +
                                        issued.ROOT + "phase3d/" + HASH + ".zip")
            assert request.get_header("User-agent") == UA
            assert request.get_header("Authorization") == "Bearer test-only"
            assert request.get_header("Accept") == "application/zip"
            response = io.BytesIO(b"archive")
            response.headers = Message()
            response.headers["Content-Type"] = "application/zip"
            return response

    def offline(handler):
        assert handler.redirect_request(None, None, 302, "", {}, "https://other.invalid") is None
        return LocalOrigin()

    checked = []
    monkeypatch.setenv("MODELS_UPLOAD_KEY", "test-only")
    monkeypatch.setattr(pv.urllib.request, "build_opener", offline)
    monkeypatch.setattr(pv, "unpack", lambda path, digest, root: checked.append((path.read_bytes(), digest, root)))
    pv.package(tmp_path, HASH)
    assert checked == [(b"archive", HASH, tmp_path)]


def test_delayed_eagle_absence_is_one_probe(monkeypatch):
    requests = []
    def missing(url):
        requests.append(url)
        raise ea.Missing("not ready")
    monkeypatch.setattr(ea,"noaa_get", missing)
    with pytest.raises(ea.Missing):
        ea.aigefs_run("2026121200",np.array([40]),np.array([-95]))
    assert len(requests)==1 and "EAGLE_ensemble" in requests[0] and requests[0].endswith("f384.grib2.idx")


def test_preview_scores_do_not_enter_published_or_tuning_reports(monkeypatch):
    from ml import rainlive
    original, new = samples()
    preview = pv.pair(new, original, HASH)
    db = {"grid/"+RUN: original, "shadow/"+RUN: preview}
    monkeypatch.setattr(verify, "api", lambda key,*a: db.get(key,{"missing":True}))
    monkeypatch.setattr(verify,"airports",lambda *a: {
        ("KAAA", INIT+h*d.HOUR): {"t":61, "ws":8} for h in (12,30,174,240)})
    monkeypatch.setattr(verify,"add_gusts",lambda *a: None)
    monkeypatch.setattr(rainlive,"truth_at",lambda times,lat,lon:{h:np.ones(len(lat)) for h in times})
    report = verify.verify(INIT,INIT+18*verify.DAY)
    assert report["availability"]["published"] == 1
    assert all(row["product"]!="extended" for row in report["scores"])
    assert report["issuedRain"]["3"]["paired"]["n"] == 0
    private = report["privatePreview"]
    assert private["rain"]["3"]["paired"]["n"] == 4
    assert private["rain"]["3"]["prior"]["brier"] == .64
    assert private["rain"]["3"]["paired"]["brier"] == .49
    assert any(r["by"]=="dayFromIssue" and r["group"]=="1" and r["field"]=="t" and r["paired"]==2
               for r in private["scores"])
    assert any(r["product"]=="extended" and r["field"]=="t" and r["paired"]==2
               for r in private["scores"])
    assert "KAAA" not in verify.summary(report)


def test_ecmwf_restarts_on_matching_product_when_first_mirror_is_unavailable():
    run = pv.dt.datetime.now(d.UTC).strftime("%Y%m%d00")
    for product in ("ifs","aifs-ens"):
        path = ea.ec_files(run,product)[0]
        urls = []
        def read(source):
            urls.append(source)
            if len(urls) == 1:
                raise OSError("unavailable")
            return ["complete"]
        assert ea.read_ec_file(run, path, read) == ["complete"]
        assert len(urls) == 2 and urls[-1] == path
        assert urls[0] == ea.ECMWF_MIRRORS[0] + path.removeprefix(ea.ECMWF_AWS)
