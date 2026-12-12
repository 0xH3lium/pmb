from pathlib import Path
import arviz as az, numpy as np
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/"outputs"/"cache"; CACHE.mkdir(parents=True,exist_ok=True)
OUT=ROOT/"outputs"
def get_idata(name, builder):
    f=CACHE/f"{name}.nc"
    if f.exists():
        print(f"[cache] {name}"); return az.from_netcdf(f)
    print(f"[run] {name}"); idata,runtime=builder(); idata.to_netcdf(f)
    (CACHE/f"{name}_runtime.txt").write_text(str(runtime))
    return idata
def runtime_of(name):
    f=CACHE/f"{name}_runtime.txt"; return float(f.read_text()) if f.exists() else None
