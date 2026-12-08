# Training logs

Logs exported from the AWS DeepRacer console. Account, bucket and job identifiers are replaced with placeholders
such as `<event-bucket>` and `<job>`. The logs contain no reward code.

## [`virtual-qualifying/`](virtual-qualifying/): Mark14, October 2026

| File | Contents |
|---|---|
| `metrics.json` | One row per episode: phase (training or periodic evaluation), progress, status, reward and time. 5,914 rows. |
| `training.log` | The console's training log, with the action list and PPO updates |
| `sim-trace.zip` | 236 CSV files, one per training iteration, with every step: position, heading, steering, speed, chosen action, reward, progress and status |

This is the model that took 2nd place in the virtual qualifying with 5 laps in 1:00.637. Its reward is in
[`../reward/`](../reward/).

## [`finale/`](finale/): the race model, November 2026

| File | Contents |
|---|---|
| `metrics.json` | One row per episode of the console training job behind our race model. 475 rows. |

Only the metrics are published for the finale. The job's other files include the reward code and account details.

## Reading `metrics.json`

```python
import json

rows = json.load(open("virtual-qualifying/metrics.json"))["metrics"]
laps = [r for r in rows if r["phase"] == "evaluation" and r["episode_status"] == "Lap complete"]
print(len(laps), "complete evaluation laps, fastest",
      min(r["elapsed_time_in_milliseconds"] for r in laps) / 1000, "s")
```

The episode times are simulator times from training, not race times.
