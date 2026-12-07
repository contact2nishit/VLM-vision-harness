"""
Make oopsieverse importable and register this harness's extra tasks with it.

Import this module before anything from oopsieverse (envs, damagesim, robosuite controllers configured by it).
oopsieverse is found at $OOPSIEVERSE_ROOT, or by default next to this repository (../oopsieverse).
Nothing inside oopsieverse is modified: the place_between task and its damage settings are added at runtime.
"""

import os
import sys

HARNESS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OOPSIEVERSE_ROOT = os.path.abspath(
    os.environ.get("OOPSIEVERSE_ROOT", os.path.join(HARNESS_ROOT, "..", "oopsieverse")))

if not os.path.isdir(os.path.join(OOPSIEVERSE_ROOT, "oopsiebench")):
    raise ImportError(f"oopsieverse not found at {OOPSIEVERSE_ROOT}; set OOPSIEVERSE_ROOT to its checkout")

# Same order oopsieverse's own scripts use (repo root, then oopsiebench), after this script's directory.
for i, path in enumerate([OOPSIEVERSE_ROOT, os.path.join(OOPSIEVERSE_ROOT, "oopsiebench"), HARNESS_ROOT], start=1):
    if path not in sys.path:
        sys.path.insert(i, path)
# oopsieverse/scripts last, for helpers such as teleop_robocasa.DamageColorManager.
if os.path.join(OOPSIEVERSE_ROOT, "scripts") not in sys.path:
    sys.path.append(os.path.join(OOPSIEVERSE_ROOT, "scripts"))

from damagesim.robosuite.params.damage_params import DAMAGEABLE_OBJECTS  # noqa: E402
from envs.registry import EnvConfig, EnvironmentRegistry  # noqa: E402

# Objects DamageSim tracks in place_between (the dict is shared with DamageSim, so adding to it is enough).
DAMAGEABLE_OBJECTS.setdefault("place_between", {
    "categories": ["agent"],
    "names": ["can", "wine_glass_1", "wine_glass_2"],
})

from harness_envs.place_between import DamageablePlaceBetween, PlaceBetween  # noqa: E402

if "place_between" not in EnvironmentRegistry.list_envs():
    EnvironmentRegistry.register("place_between", EnvConfig(env_class=PlaceBetween,
                                                            damageable_class=DamageablePlaceBetween))
