#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=90G
#SBATCH --time=08:00:00
set -euo pipefail

# Submit from the repository root. W is a dedicated scratch directory.
: "${W:?set W to an absolute scratch directory}"
export C="${C:-$W/agents/remeasure/comparisons}"
export NEXUS="${NEXUS:-$W/nexus}"
export A="$C/A"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-10}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export XDG_CACHE_HOME="$C/cache" CUPY_CACHE_DIR="$C/cache/cupy" MPLCONFIGDIR="$C/cache/mpl"
root="${SLURM_SUBMIT_DIR:-$PWD}"
workers="$root/benchmarks/comparisons"
py="${TOMOJAX_PYTHON:-python}"
invoke() {
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}
if [[ ${DRY_RUN:-0} != 1 ]]; then
    mkdir -p "$C"/{cache,data,runs,results} "$A/runs"
fi
case "${1:?pass k11, pose, heldout or a plan name}" in
    k11)
        shift
        invoke "$py" "$root/benchmarks/k11/run.py" "$@"
        ;;
    pose)
        for rep in 1 2 3; do
            for kind in parallel lamino cone sphere; do
                case "$kind" in
                    parallel) args=(twin-parallel translations rotations) ;;
                    lamino) args=(twin-lamino tilt translations --dims 1441 540 640) ;;
                    cone) args=(twin-cone translations rotations --dims 3201 2028 2028) ;;
                    sphere) args=("$NEXUS/k11-54013.nxs" center tilt) ;;
                esac
                invoke "$py" "$workers/measure.py" "${args[0]}" "$C/runs/align-$kind-r$rep" --fit "${args[@]:1}"
            done
        done
        ;;
    heldout)
        export HELDOUT_RESULTS="$C/results/heldout-paired"
        shard="${SLURM_ARRAY_TASK_ID:?submit with --array=0-7}/8"
        invoke "$py" "$workers/heldout_run.py" tomojax "$shard"
        invoke "$py" "$workers/heldout_run.py" algotom "$shard"
        invoke "${TOMOPY_PYTHON:-python}" "$workers/heldout_run.py" tomopy "$shard"
        ;;
    *)
        plan="$root/results/rc20/comparisons/scripts/plan-$1.txt"
        while read -r lib rest || [[ -n "$lib" ]]; do
            [[ -z "$lib" || "$lib" == \#* ]] && continue
            read -ra args <<< "$rest"
            for i in "${!args[@]}"; do
                args[i]="${args[i]/#\$W\//$W/}"
            done
            case "$lib" in
                py) invoke "$py" -u "$workers/${args[0]}" "${args[@]:1}" ;;
                pytorch) invoke "${TORCH_PYTHON:-$py}" -u "$workers/${args[0]}" "${args[@]:1}" ;;
                tomopy) invoke "${TOMOPY_PYTHON:-python}" -u "$workers/${args[0]}" "${args[@]:1}" ;;
                *)
                    var="${lib^^}_PYTHON"
                    invoke "${!var:-$py}" -u "$workers/worker.py" "$lib" "${args[@]}"
                    ;;
            esac
        done < "$plan"
        ;;
esac
