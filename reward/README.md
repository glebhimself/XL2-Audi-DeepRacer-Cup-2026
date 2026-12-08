# Mark14: our virtual-qualifying reward

Mark14 drove **5 laps in 1:00.637** on Forever Raceway (counterclockwise) and took **2nd place** in the virtual
qualifying in October 2026. This folder holds its reward, action list and training settings.

| File | What it is |
|---|---|
| [`reward_mark14.py`](reward_mark14.py) | The readable reward, with a short description of each part at the top |
| [`reward_mark14_console.py`](reward_mark14_console.py) | The compact twin (6.4 KB) that went into the AWS console |
| [`model_metadata.json`](model_metadata.json) | 16 discrete actions, 1.2–2.8 m/s, camera only, shallow CNN, PPO |
| [`hyperparameters.json`](hyperparameters.json) | Batch 64, learning rate 0.0001, entropy 0.016, 5 epochs, 20 episodes per update |

## Why there are two versions

The console sent the reward, the action list and all settings in one request capped at 8,192 bytes. The readable
reward did not fit, so we wrote a compact twin: it rebuilds the geometry from the track's waypoints at run time and
uses one-letter names. Before using it we replayed 9,669 recorded steps through both versions and checked that
every score matched.

## How it works, in short

1. **Reference line.** At the start it builds a line from the waypoints that eases towards the inside of each
   corner, and a target speed from the curvature, with braking before corners.
2. **Every step** pays for new forward metres, scaled by how well the car's heading, lane, edge clearance and speed
   match the line, minus costs for cutting corners and for steering back and forth.
3. **Track sections** pay out when completed, and a clean finished lap earns a completion and a pace bonus.
4. **Guards** reject impossible jumps, resets and off-road positions.

It was written for the AWS console's timing in October 2026, when decisions came at uneven intervals, so it does not
use step counts as a clock.

## What came after

The reward we raced with in the finale is not published. It was a different design: a general reward that works
from any track's waypoints, tuned offline on saved driving logs and trained as a curriculum over several tracks.
The main story's [Part 2](../README.md#part-2-preparing-for-a-real-car) describes its ideas.
