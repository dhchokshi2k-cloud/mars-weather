#!/usr/bin/env bash
# Build the NASA Ames Mars GCM (V3.2) with free GNU tools on Ubuntu 24.04.
# Usage: model/build.sh <empty build directory>
set -euo pipefail
B=$(mkdir -p "$1" && cd "$1" && pwd)

git clone -q https://github.com/nasa/amesgcm.git "$B/amesgcm"
git -C "$B/amesgcm" checkout -q addf47bc9adbb93f1db99c357666060fa6be0d01
git clone -q --branch 2021.03 https://github.com/NOAA-GFDL/AM4.git "$B/AM4"
cd "$B/AM4"
git checkout -q 8827abb825707c89f728b7b503161d5d68d08229
git submodule update -q --init src/FMS src/GFDL_atmos_cubed_sphere src/atmos_drivers src/atmos_phys
git clone -q https://github.com/NOAA-GFDL/mkmf.git src/mkmf
git -C src/mkmf checkout -q 08442343491728a7b5172103b66f2b6a936a9885
cp -r "$B/amesgcm" src/AmesGCM

P="$B/AM4/src/AmesGCM/patches"
while read -r dir commit patch; do
  git -C "src/$dir" reset -q --hard "$commit"
  git -C "src/$dir" apply --whitespace=fix "$P/$patch"
done <<'LIST'
FMS 71957e9d srcFMS.patch
GFDL_atmos_cubed_sphere 29654ea srcGFDL_acs.patch
atmos_drivers 03d6c84 srcatmos_drivers.patch
atmos_phys 46817a1 srcatmos_phys.patch
LIST

cp -r src/AmesGCM/build_run/bin .
cp src/AmesGCM/build_run/{compile.osx,diag_*,fms_*} exec/

# NASA ships macOS and Intel settings only. These edits point them at Ubuntu's GNU tools.
sed -e 's|^set platform  = osx|set platform  = gnu|' \
    -e 's|/opt/local/include/openmpi-gcc11|/usr/lib/x86_64-linux-gnu/openmpi/include|' \
    -e 's|/opt/local/lib/openmpi-gcc11|/usr/lib/x86_64-linux-gnu/openmpi/lib|' \
    -e 's|/opt/local/bin|/usr/bin|' -e 's|"/opt/local"|"/usr"|' \
    exec/compile.osx > exec/compile.gnu
sed -i -e 's|^CPPFLAGS = -I$(NETCDF)/include |CPPFLAGS = -I$(NETCDF)/include -I/usr/include |' \
    -e 's|^CC = gcc|CC = mpicc|' -e 's|^FC = gfortran|FC = mpif90|' -e 's|^LD = gfortran|LD = mpif90|' \
    -e 's|^CFLAGS = .*|CFLAGS = -D__GFORTRAN -D_GNU_SOURCE -DHAVE_GETTID $(CPPFLAGS) $(MARS_CPP) -O2 -c -fopenmp -std=gnu11 -Wno-implicit-function-declaration -Wno-implicit-int -Wno-incompatible-pointer-types|' \
    bin/mkmf.template.gnu
chmod +x exec/compile.gnu
(cd exec && ./compile.gnu > build.log 2>&1) || { tail -50 exec/build.log; exit 1; }
test -x exec/exec.gnu.mars3.2/FMS_MARS.x
echo "built $B/AM4/exec/exec.gnu.mars3.2/FMS_MARS.x"
