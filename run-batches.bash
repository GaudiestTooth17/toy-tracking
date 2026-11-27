#!/bin/bash
# strict mode
set -euo pipefail
IFS=$'\n\t'

if [[ -z "${LOG:-}" ]]; then
	echo "Provide a value for LOG"
	exit 1
fi
if [[ -z "${SEED:-}" ]]; then
	echo "Provide a value for SEED"
	exit 1
fi

CMD="python batch.py --stale-time 1000 --fov 30 --view-distance 30 --sensor-malf-prob .1 --moving-walls .05 --wall-speed .1 --random-goal --goal-speed .05 --slip-prob .05 --localization-failure-prob .05 --map maps/colossal-cave-adventure.bmp --seed $SEED"

source venv/bin/activate
for map in big.bmp colossal-cave-adventure.bmp labyrinth.bmp warren.bmp; do
	eval "$CMD --map maps/$map --runs 512 --out per_run_${map}_${LOG} --ticks-out per_tick_${map}_${LOG}"
done
