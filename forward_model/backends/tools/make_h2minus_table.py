#!/usr/bin/env python
"""Regenerate data/h2minus_ff_pp.npz from the Fortran H2- free-free table.

The Fortran routine ``opa_tab_h2mff`` (tristan.f) interpolates Bell's (1980)
H2- free-free table with a bicubic spline that ``pp2s`` converts into
piecewise polynomials on first use. This script compiles a copy of that set-up
code, dumps the polynomial coefficients and knots, and saves them, so the JAX
backend evaluates exactly the same polynomials without needing Fortran.

Run from the repository root (needs gfortran):

    python forward_model/backends/tools/make_h2minus_table.py

It also checks the result against 4000 direct ``opa_tab_h2mff`` evaluations.
"""

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FM = HERE.parents[1]                      # forward_model/
OUT = HERE.parent / "data" / "h2minus_ff_pp.npz"
F77 = "-O2 -fbounds-check -frecord-marker=4 -fdefault-real-8 -fdefault-double-8 -std=legacy".split()

MAIN = """
program m
  implicit none
  integer :: nx,ny,nrx,nry,i
  double precision :: x(18),y(9),xr(18),yr(9),s(2592),t,sig,v
  call dump_h2m(nx,ny,nrx,nry,x,y,xr,yr,s)
  open(10,file='pp.txt'); write(10,*) nx,ny,nrx,nry
  write(10,'(es26.17)') x(1:nx); write(10,'(es26.17)') y(1:ny)
  write(10,'(es26.17)') xr(1:nrx); write(10,'(es26.17)') yr(1:nry)
  write(10,'(es26.17)') s; close(10)
  open(11,file='ref.txt')
  do i = 1, 4000
     t = 600d0 + 3400d0*mod(i*0.6180339887d0,1d0)
     sig = 300d0 + 29700d0*mod(i*0.7548776662d0,1d0)
     call opa_tab_h2mff(t,sig,v)
     write(11,'(3es26.17)') t, sig, v
  end do
  close(11)
end program
"""

DUMP_TAIL = """      endif
      nxo=nx
      nyo=ny
      nrxo=nxr
      nryo=nyr
      do i=1,nx
        xo(i)=x(i)
      enddo
      do i=1,ny
        yo(i)=y(i)
      enddo
      do i=1,nxr
        xro(i)=xr(i)
      enddo
      do i=1,nyr
        yro(i)=yr(i)
      enddo
      do i=1,dims
        so(i)=s(i)
      enddo
      end
"""


def main():
    src = (FM / "tristan.f").read_text()
    start = src.index("      subroutine opa_tab_h2mff(t,sigma,sff_h2m)")
    call = src.index("call pp2s", start)
    end = src.index("      endif", call)
    body = src[start:end]
    body = body.replace("      subroutine opa_tab_h2mff(t,sigma,sff_h2m)",
                        "      subroutine dump_h2m(nxo,nyo,nrxo,nryo,xo,yo,xro,yro,so)")
    body = body.replace("      double precision t,sigma,sff_h2m",
                        "      integer nxo,nyo,nrxo,nryo\n"
                        "      double precision xo(18),yo(9),xro(18),yro(9),so(2592)")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "dump.f").write_text(body + DUMP_TAIL)
        (d / "main.f90").write_text(MAIN)
        subprocess.run(["gfortran", *F77, "-c", "dump.f", str(FM / "tristan.f"),
                        str(FM / "locate.f")], cwd=d, check=True)
        subprocess.run(["gfortran", "-O2", "main.f90", "dump.o", "tristan.o",
                        "locate.o", "-o", "m"], cwd=d, check=True)
        subprocess.run(["./m"], cwd=d, check=True, stdout=subprocess.DEVNULL)
        v = (d / "pp.txt").read_text().split()
        ref = np.loadtxt(d / "ref.txt")
    nx, ny, nrx, nry = map(int, v[:4])
    a = np.array(v[4:], dtype=float)
    x, a = a[:nx], a[nx:]
    y, a = a[:ny], a[ny:]
    xr, a = a[:nrx], a[nrx:]
    yr, a = a[:nry], a[nry:]
    s = a[:16 * (nrx - 1) * (nry - 1)]
    np.savez(OUT, x=x, y=y, xr=xr, yr=yr, s=s,
             note=np.array("Bell (1980) H2- free-free table as piecewise bicubic "
                           "polynomials, extracted from tristan.f (pp2s) by "
                           "tools/make_h2minus_table.py"))
    import sys
    sys.path.insert(0, str(FM.parent))
    from forward_model.backends import h2minus
    h2minus.table.cache_clear()
    got = h2minus.h2minus_ff_numpy(ref[:, 0], ref[:, 1])
    err = np.max(np.abs(got / ref[:, 2] - 1))
    print(f"wrote {OUT}; max rel. difference vs opa_tab_h2mff: {err:.2e}")


if __name__ == "__main__":
    main()
