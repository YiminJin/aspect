# Source from the isolated checkout with t set to an absolute disk-backed directory.
: "${t:?Set t to a fresh disk directory}"
test "${t#/}" != "$t" || return 1
test -e refactoring/phase-field-fault/results/aspect-curved-hold/hold.patch || return 1
export t d=refactoring/phase-field-fault
export r=$d/results
export b=$r/aspect-curved-entry w=$r/aspect-curved-replay s=$r/aspect-curved-spread v=$r/aspect-curved-hold
export z=$t old=$t prior=$t prev=$t TMPDIR=$t/tmp MPLCONFIGDIR=$t/mpl
export UMFPACK=/opt/dealii/9.6-local/lib/libdeal_II.so
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export LC_ALL=C.UTF-8 OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1 ASPECT_SOURCE_DIR=$PWD
unset PYTHONOPTIMIZE
mkdir -p "$t"/{logs,tmp,mpl,seed}
