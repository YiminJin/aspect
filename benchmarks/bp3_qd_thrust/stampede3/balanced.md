# Balanced 60° BP3 on Stampede3

Start with a new directory and a fresh simulation. Two ICX nodes run 80 ranks each with one thread per rank. Load the matching Intel, MPI and deal.II modules. Set BP3_ZIP, ASPECT_REPO, DEAL_II_DIR and TACC_ALLOCATION, then run:

```sh
export BP3_DEPLOY="$SCRATCH/bp3-balanced-60"
mkdir "$BP3_DEPLOY" && unzip "$BP3_ZIP" -d "$BP3_DEPLOY"
cd "$BP3_DEPLOY/bp3"
git -C "$ASPECT_REPO" worktree add --detach "$BP3_DEPLOY/source" "$(cat CORE_REVISION)"
git -C "$BP3_DEPLOY/source" apply --check "$PWD/CORE.patch" && git -C "$BP3_DEPLOY/source" apply "$PWD/CORE.patch"
cmake -S "$BP3_DEPLOY/source" -B "$BP3_DEPLOY/build" -DCMAKE_BUILD_TYPE=Release -DUSE_MPI=ON -DCMAKE_CXX_COMPILER=icpx -DDEAL_II_DIR="$DEAL_II_DIR" -DASPECT_ADDITIONAL_CXX_FLAGS="-fno-finite-math-only -fp-model=precise" -DCMAKE_INSTALL_PREFIX="$BP3_DEPLOY/sdk"
cmake --build "$BP3_DEPLOY/build" -j4 && cmake --install "$BP3_DEPLOY/build"
cmake -S plugins -B plugins -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_FLAGS="-fno-finite-math-only -fp-model=precise" -DAspect_DIR="$BP3_DEPLOY/sdk/lib/cmake/Aspect"
cmake --build plugins -j4
test "$(realpath plugins/aspect-release)" = "$(realpath "$BP3_DEPLOY/sdk/bin/aspect-release")"
plugins/aspect-release --validate production.prm
sbatch -A "$TACC_ALLOCATION" submit.sh start
```

To continue a checkpoint from this deployment in a later authorized allocation:

```sh
cd "$BP3_DEPLOY/bp3"
sbatch -A "$TACC_ALLOCATION" submit.sh resume
```

The single allocation runs step 1, validates its checkpoint, resumes through step 3 and validates the mesh, station histories, native output and horizontal cuts before continuation. The launcher uses the Slurm allocation deadline across all stages and reserves 30 minutes for checkpointing. To request a stop, create historical-output/terminate-aspect. Move this request aside before resuming. No automatic resubmission.

The Stokes velocity coefficients in the checkpoint store the correction to the integrated plate lift. The exported velocity includes both. Slip and aging use the entire material speed. In fault-profile files, raw_compression_Pa is the station projection of raw compression. friction_compression_Pa includes the 20 m filter. bp3-compression.txt gives the local raw terms on the same iterate, including the signed contribution minus_tau_nn_Pa. The open top has natural traction. The 40 km shared station starts the deep prescription. The finite raw exception applies only in the basal patch on fully prescribed segments. The first-event observer and the once-per-run bp3-95-years.txt status are reporting milestones. The scientific run has no finite end-time override.
