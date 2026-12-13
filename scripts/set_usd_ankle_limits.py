"""Set shin_foot (ankle) joint limits on a Mark humanoid USD (shared across v1/v2/v3)."""

# ruff: noqa: I001
import os
import shutil
from pathlib import Path

from cli import simulation_app

from pxr import Usd, UsdPhysics

JOINTS = ("Lshin_foot", "Rshin_foot")


def main() -> None:
    path = Path(os.environ["USD"]).resolve()
    lower = float(os.environ.get("LOWER", "-25"))
    upper = float(os.environ.get("UPPER", "70"))
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"open failed: {path}")
    n = 0
    for prim in stage.Traverse():
        if prim.GetName() in JOINTS and prim.IsA(UsdPhysics.RevoluteJoint):
            j = UsdPhysics.RevoluteJoint(prim)
            print(
                f"[ANKLE] {prim.GetPath()}: "
                f"{j.GetLowerLimitAttr().Get()}..{j.GetUpperLimitAttr().Get()} -> {lower}..{upper}",
                flush=True,
            )
            j.CreateLowerLimitAttr().Set(lower)
            j.CreateUpperLimitAttr().Set(upper)
            n += 1
    print(f"[ANKLE] joints updated: {n}/{len(JOINTS)}", flush=True)
    if n and not os.environ.get("DRY_RUN"):
        bak = path.with_name(path.name + ".bak-pre-ankle")
        if not bak.exists():
            shutil.copy2(path, bak)
        stage.GetRootLayer().Save()
        print(f"[ANKLE] saved {path} (backup {bak.name})", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
