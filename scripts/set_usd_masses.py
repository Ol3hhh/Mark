"""Author UsdPhysics.MassAPI masses on a Mark humanoid USD (shared skeleton bodies).

Why: ``mark_v1.usd`` has no authored masses, so PhysX derives them from collider
volume * default density -> 301.8 kg for a ~1.9 m robot (torso capsule alone is
194.6 kg). Authoring ``mass`` per body gives a human-scale robot while PhysX keeps
the collider-derived inertia shape (scaled to the authored mass).

Bootstraps Kit through ``scripts/cli.py`` (the only pattern that reliably keeps
``pxr`` usable here), so options are passed via environment variables:

    fish: env USD=assets/mark_v1.usd DRY_RUN=1 PYTHONPATH=scripts \\
          python scripts/set_usd_masses.py --headless
    (drop DRY_RUN to write in place; a ``.bak-pre-mass`` copy is made first)
"""

# ruff: noqa: I001
import os
import shutil
from pathlib import Path

from cli import simulation_app

from pxr import Usd, UsdPhysics

# Shared humanoid skeleton (identical bodies in mark_v1/v2/v3), kg.
# Head/arms (v2, v3) are additional and keep their existing authored masses.
SHARED_BODY_MASSES_KG: dict[str, float] = {
    "Body_lower": 26.0,
    "Body_upper": 18.0,
    "Left_hip": 8.0,
    "Right_hip": 8.0,
    "Left_shin": 5.0,
    "Right_shin": 5.0,
    "Left_foot": 1.2,
    "Right_foot": 1.2,
}


def main() -> None:
    usd_path = Path(os.environ["USD"]).resolve()
    dry_run = bool(os.environ.get("DRY_RUN"))
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open {usd_path}")

    changed = 0
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        target = SHARED_BODY_MASSES_KG.get(prim.GetName())
        if target is None:
            continue
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        old = mass_api.GetMassAttr().Get() if mass_api.GetMassAttr() else None
        mass_api.CreateMassAttr().Set(float(target))
        print(f"[MASS] {prim.GetPath()}: {old} -> {target} kg", flush=True)
        changed += 1

    print(f"[MASS] bodies updated: {changed}/{len(SHARED_BODY_MASSES_KG)}", flush=True)
    if not dry_run and changed:
        backup = usd_path.with_name(usd_path.name + ".bak-pre-mass")
        if not backup.exists():
            shutil.copy2(usd_path, backup)
            print(f"[MASS] backup: {backup}", flush=True)
        stage.GetRootLayer().Save()
        print(f"[MASS] saved: {usd_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
