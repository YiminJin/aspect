# Bottom-contact fresh-start deployment

The following build uses the specific base in CORE_REVISION **plus the shipped CORE.patch**. Set BP3_ZIP to this archive, use fresh directories for the patched source, SDK, build and run, and export the same compiler and MPI environment for both builds. The historical instructions below also describe the launcher and physical model.

```bash
export BP3_DEPLOY="$SCRATCH/bp3-deep-creep-bottom-patch"
mkdir "$BP3_DEPLOY" && unzip "$BP3_ZIP" -d "$BP3_DEPLOY"
cd "$BP3_DEPLOY/bp3"
git -C "$ASPECT_REPO" worktree add --detach "$ASPECT_SOURCE" "$(cat CORE_REVISION)"
git -C "$ASPECT_SOURCE" apply --check "$PWD/CORE.patch" && git -C "$ASPECT_SOURCE" apply "$PWD/CORE.patch"
cmake -S "$ASPECT_SOURCE" -B "$CORE_BUILD" -DCMAKE_BUILD_TYPE=Release -DUSE_MPI=ON \
  -DCMAKE_CXX_COMPILER=icpx -DDEAL_II_DIR="$DEAL_II_DIR" \
  -DASPECT_ADDITIONAL_CXX_FLAGS="-fno-finite-math-only -fp-model=precise" \
  -DCMAKE_INSTALL_PREFIX="$ASPECT_PREFIX"
cmake --build "$CORE_BUILD" -j4 && cmake --install "$CORE_BUILD"
cmake -S plugins -B plugins -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_CXX_FLAGS="-fno-finite-math-only -fp-model=precise" -DAspect_DIR="$ASPECT_PREFIX/lib/cmake/Aspect"
cmake --build plugins -j4
test "$(realpath plugins/aspect-release)" = "$(realpath "$ASPECT_PREFIX/bin/aspect-release")"
plugins/aspect-release --validate production.prm && plugins/aspect-release --validate crop.prm
sbatch -A "$TACC_ALLOCATION" submit.sh start
```

Use this fresh deployment's own checkpoint for subsequent allocations:

```bash
cd "$BP3_DEPLOY/bp3"
sbatch -A "$TACC_ALLOCATION" submit.sh resume
```

The local control is crop.prm, with its separate crop-vertices.txt and crop-output directory. It prescribes all 16 speeds, takes 1,600 s steps to 51,200 s, and can be run with two ranks. Production retains the 40 km cutoff, 5,776 vertices and event criterion. The basal rectangle reaches 46.875 m above the wall and contains 72 × 24 fine squares. Outside, the historical band, upper contact and wall loading use their original resolution and equations. The additional startup pass supplies the fine level and splits exterior ray quadrature on its dyadic lattice.

Finite signed raw compression may enter the 20 m filter only inside the rectangle on fully prescribed segments. Search the job logs for `Fault contact closure`. Lines tagged `trial` describe provisional samples, `rejected-raw` and `rejected-filtered` identify an inadmissible evaluation, and `accepted` records the endpoint. Positive compression is in Pa. Check both sides of the patch edge on the server. At the original failure window near 86.53 years, compare the free-side rate, mechanical shear and raw/filtered normal traction above the 40 km cutoff at matched accepted times, as well as the inside/outside counts and worst-point coordinates. A changed mesh needs a fresh start. The crop has no free stations and does not establish full-grid event timing.
