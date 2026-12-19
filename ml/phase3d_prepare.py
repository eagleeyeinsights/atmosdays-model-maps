"""Package only the accepted grid fits. Do not publish model weights or private receipts."""
import argparse
import datetime as dt
import hashlib
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from ml import ensarchive as ea, mix_grid
from ml.delivery import start, UTC, HOUR

MODEL_FILES = ["wet_week.json", "wet_week_trial.txt"] + [
    "week_"+v+"_trial"+suffix for v in ("t","ws") for suffix in (".json","10.txt","90.txt")]
MODEL_FILES += ["long_"+v+"_trial"+suffix for v in ("t","ws")
                for suffix in (".json","10.txt","50.txt","90.txt")]
TABLES = ["updates.csv","season_factors.csv","probability_updates.csv"]


def pack(folder, tables, target):
    with ZipFile(target,"x",compression=ZIP_DEFLATED) as out:
        for name in MODEL_FILES:
            out.write(folder/name,"models/"+name)
        for name in TABLES:
            out.write(tables/name,"tables/"+name)
    print("Phase 3D package SHA256", hashlib.sha256(target.read_bytes()).hexdigest())


def unpack(path, expected, root):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("unrecognized Phase 3D package")
    with ZipFile(path) as z:
        for name in ["models/"+n for n in MODEL_FILES]+["tables/"+n for n in TABLES]:
            p = root/name
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src, p.open("xb") as dst:
                shutil.copyfileobj(src,dst)


def eagle_grid(run,lat,lon):
    """Read one lead at a time, bounding peak memory for 174,000 points."""
    import concurrent.futures as cf
    leads = list(range(6,241,6))
    p = np.empty((len(leads),len(lat),len(ea.AI_COLS)),dtype="f4")
    chances = np.empty((len(leads),len(lat),3),dtype="uint8")
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for j,h in enumerate(leads):
            cube = np.empty((31,len(ea.AI_VARS),len(lat)),dtype="f4")
            jobs = [pool.submit(ea.aigefs_member,run,m,h,lat,lon) for m in range(31)]
            for m,f in enumerate(jobs):
                member,lead,row = f.result()
                if (member,lead)!=(m,h) or row is None or not np.isfinite(row).all():
                    raise ValueError("incomplete EAGLE data")
                cube[m]=row
            for i in range(0,len(lat),4096):
                sl = slice(i,i+4096)
                stats = ea.member_stats(cube[:,:,sl])
                p[j,sl] = stats.transpose(1,0,2).reshape(stats.shape[1],-1)
            for i,(_,threshold) in enumerate(ea.AI_CHANCES[:3]):
                chances[j,:,i] = np.rint(ea.member_chances(cube[:,ea.AI_VARS.index("p6")],threshold))
    return dict(P=np.round(p,2),cols=ea.AI_COLS,leads=leads,chances=chances,
                chance_cols=ea.AI_CHANCE_COLS[:3],members=np.full(len(leads),31))


def capture(root,run):
    from ml.phase3d import Frozen, Inputs
    if not run.endswith("00") or not 0 <= (dt.datetime.now(UTC)-start(run))/HOUR < 24:
        raise ValueError("not a fresh eligible initialization")
    model = Frozen(root/"models",root/"tables",run)
    if model.shift is None or any((tag,g) not in model.adj for tag in ("week_t","week_ws")
                                 for g in ("1","2","3","4-5","6-7")):
        raise ValueError("no recent calibration state")
    if any((tag,g) not in model.adj for tag in ("long_t","long_ws") for g in ("8","9","10")):
        raise ValueError("no recent extended calibration state")
    pa = mix_grid.grid_area()
    lat,lon = (a.ravel() for a in np.meshgrid(pa.lats,pa.lons,indexing="ij"))
    folder = root/"inputs"
    folder.mkdir(parents=True,exist_ok=True)
    # Stop immediately if the latest EAGLE data is missing. Never hold the normal renderer.
    _,_,sample = ea.aigefs_member(run,30,240,lat[:1],lon[:1])
    if sample is None:
        raise ValueError("EAGLE not ready")
    for feed, collect in (("aigefs",eagle_grid),("gefs",ea.gefs_run),("aifs",ea.aifs_run)):
        data = collect(run,lat,lon)
        ea.save_run(folder/ea.asset_of(feed,run),feed,run,data,lat,lon)
        del data
    Inputs(folder,run,lat,lon,dt.datetime.now(UTC),grid=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action",required=True)
    build = cmd.add_parser("pack")
    for arg in ("models","tables","target"):
        build.add_argument(arg,type=Path)
    build_inputs = cmd.add_parser("capture")
    build_inputs.add_argument("root",type=Path)
    build_inputs.add_argument("run")
    load = cmd.add_parser("unpack")
    load.add_argument("package",type=Path)
    load.add_argument("sha256")
    load.add_argument("root",type=Path)
    a = parser.parse_args()
    if a.action == "pack":
        pack(a.models,a.tables,a.target)
    elif a.action == "unpack":
        unpack(a.package,a.sha256,a.root)
    else:
        capture(a.root,a.run)
