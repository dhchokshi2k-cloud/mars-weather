"""Change the dust treatment in an already prepared run_local.

Run from AM4/exec after mkrun.py:  python3 setup.py control|my34|free

control  background dust, as in the main run
my34     dust steered by the observed Mars Year 34 scenario, which includes the global storm
free     the model lifts dust itself from wind stress and dust devils; no storm is supplied
"""
import re
import sys

mode = sys.argv[1]
s = open("run_local").read()


def swap(old, new):
    global s
    assert s.count(old) >= 1, f"not found: {old!r}"
    s = s.replace(old, new)


# daily dust opacity, so storms can be seen
anchor = '"mars_surface", "ts",           "ts",           "atmos_daily",   "all", .false.,     "none", 2,'
swap(anchor, anchor + '\n"radiation",    "taudust_VIS",  "taudust_VIS",  "atmos_daily",   "all", .false.,     "none", 2,')
if mode == "my34":
    # the first assignment is the setting; a later one is only the fallback
    s, n = re.subn(r"^set dust_scenarios = .*$", "set dust_scenarios = ( DustScenario_MY34.nc )", s, count=1, flags=re.M)
    assert n == 1
elif mode == "free":
    swap("Background = T,", "Background = F,")
    swap("interact = F,", "interact = T,")
else:
    assert mode == "control", f"unknown mode {mode}"
open("run_local", "w").write(s)
