"""Turn NASA's cluster run script into one that runs on a single small machine.

Run from AM4/exec:  python3 mkrun.py NCX SOLS WORKDIR [RESTART_TAR]
"""
import os, re, sys

ncx, sols, work = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
restart = os.path.abspath(sys.argv[4]) if len(sys.argv) > 4 else None
s = open("fms_mars_default_v3.2").read()


def setvar(name, value):
    global s
    s, n = re.subn(rf"^set {name} = .*$", lambda _: f"set {name} = {value}", s, count=1, flags=re.M)
    assert n == 1, f"could not set {name}"


setvar("workdir", work)
setvar("platform", "gnu")
setvar("TILE_LAYOUT", "1,1")
setvar("NCX", ncx)
setvar("dayslist", f"( {sols} )")
if restart:  # continue from a saved state instead of a cold, still atmosphere
    setvar("RUNTYPE", "2")
    setvar("restartfile", restart)
s = s.replace("source $cwd/../bin/loadmods.csh", "setenv OMP_NUM_THREADS 1")
s = s.replace("$expandVariables $envFile < input.nml.unexpanded > input.nml || exit 1",
              "env TILE_LAYOUT=$TILE_LAYOUT PREF=$PREF NPX=$NPX NPZ=$NPZ NPZ_RST=$NPZ_RST NKS=$NKS "
              "NNS=$NNS NORD=$NORD days=$days DTA=$DTA NCX=$NCX envsubst < input.nml.unexpanded > input.nml || exit 1")
s = s.replace("mpiexec -np $npes", "mpiexec --allow-run-as-root --oversubscribe -np $npes")
s = s[:s.index("pbs_release_nodes")] + "exit 0\n"
drop = r"\s*(set \| sort|set -r|sleep \$envFileDelay|env --unset|rm -f \$envFile|set FRE_JOBID|set envFileDelay)"
open("run_local", "w").write("\n".join(l for l in s.split("\n") if not re.match(drop, l)))
os.chmod("run_local", 0o755)
