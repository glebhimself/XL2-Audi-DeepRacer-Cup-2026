# PRUA: our journey through the XL2 × Audi DeepRacer Cup 2026

<p align="center">
  <img src="https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/-AWS%20DeepRacer-232F3E?logo=amazon-aws&logoColor=white"/>
  <img src="https://img.shields.io/badge/-Reinforcement%20Learning-6E40C9"/>
  <img src="https://img.shields.io/badge/-Docker-2496ED?logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/-NumPy-013243?logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/-Matplotlib-11557C"/>
</p>

<p align="center">
  <a href="https://www.youtube.com/shorts/iLUKmdF8WmI">
    <img src="https://img.youtube.com/vi/iLUKmdF8WmI/maxresdefault.jpg" width="720"
         alt="Video: race day in Heilbronn, the speed slider on a tablet and the car on the track">
  </a>
  <br>
  <em>▶ Watch on YouTube: race day in Heilbronn, changing the car's speed on a tablet while it drives.</em>
</p>

This is the story of how our two-person team, **PRUA**, prepared for the **XL2 × Audi DeepRacer Cup 2026**.
It started with a virtual qualifying round in the AWS simulator. It ended on a physical race track in Heilbronn,
with a model trained only in simulation and a car we had never touched before.

## Results

| Round | Where | Result | Our time |
|---|---|---|---|
| Virtual qualifying, Oct 2026 | AWS simulator, Forever Raceway counterclockwise | **2nd place** | **1:00.637** for 5 laps |
| Finale, 5 Dec 2026 | Physical track, Böllinger Höfe, Heilbronn | **2nd place** | **9.826 s**, best lap |

**Our way through the finale:**

| Round | Our best lap | Outcome |
|---|---:|---|
| Opening time trial | 11.505 s | 5th, into the knockout |
| Quarter-final | 9.826 s | Won (our fastest lap of the day) |
| Semi-final | 10.252 s | Won |
| Final of three | 11.583 s | **2nd** (winner 9.463 s) |

<p align="center">
  <img src="img/knockout.jpg" width="440" alt="The bracket screen at the finale, with PRUA already in the three-team final">
  <br>
  <em>The bracket screen at the finale: PRUA already in the three-team final.</em>
</p>

**In numbers:**
- about three months of work, from September to December 2026;
- more than 800 jobs in our own simulator: about 180 training runs and over 650 evaluations;
- 14 versions of the qualifying model ("Marks") and more than 20 reward versions;
- our fastest simulator lap while preparing for the finale: **7.9 s**;
- our own analysis tools, which in the end turned simulator data into a speed plan for the race.

## Contents

- [What is AWS DeepRacer?](#what-is-aws-deepracer)
- [The competition](#the-competition)
- [What follows](#what-follows)
- [Part 1: the virtual qualifying](#part-1-the-virtual-qualifying)
- [Part 2: preparing for a real car](#part-2-preparing-for-a-real-car)
- [Part 3: race day](#part-3-race-day)
- [How we worked](#how-we-worked)
- [Files in this repository](#files-in-this-repository)
- [References](#references)

## What is AWS DeepRacer?

[AWS DeepRacer](https://aws.amazon.com/deepracer/) is a 1/18-scale autonomous race car. Its only sensor for
driving is a front camera.

**How it drives:**
- A small convolutional neural network looks at each camera frame.
- It picks one action from a fixed list, such as "steer 5° left at 2.4 m/s".
- It does this about 15 times a second.

**How you train it:**
- The network is trained with reinforcement learning (PPO) in a 3D simulator of the track.
- The car tries things, and a **reward function** that you write in Python scores every step.
- Over many hours of driving, the network learns to collect more reward.

**What you control:** the reward function, the list of actions, the training settings and the tracks the car
trains on. **What you can't control:** what the network actually learns. You only see that through its driving.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/learning-loop-dark.png">
    <img src="img/learning-loop-light.png" width="640" alt="Training loop: simulator, camera frame, neural network, action; the reward function scores each step and PPO updates the network">
  </picture>
</p>

The hard part is that the reward describes what you *want*. The car learns whatever earns reward. And at the end,
a network that has only seen simulator images has to drive a real car.

## The competition

Both rounds used the same track: **Forever Raceway**, counterclockwise. This is the 2024 re:Invent championship
track: a 25.1 m centre line with nine corners and a 147° hairpin.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/track-map-dark.png">
    <img src="img/track-map-light.png" alt="Map of Forever Raceway, counterclockwise, with corners T1 to T9 and the T8 hairpin">
  </picture>
</p>

1. **Virtual qualifying:** models were trained and raced in the event's AWS console. The result was the time for
   5 laps.
2. **Physical finale:**
   - each run lasted 3 minutes, and the fastest valid lap counted;
   - marshals put the car back after an off-track, but that lap did not count;
   - a team member could change the car's speed with a slider on a tablet;
   - the 8 fastest teams of the opening time trial went into a double knockout, and the best 3 raced the final.

**The constraints shaped everything:**
- for the qualifying, 10 hours of AWS training per person, with no way to continue a finished training job;
- only models trained in the event's console could race;
- no access to the real car or track before race day.

## What follows

The story has three parts:
- **Part 1, the virtual qualifying:** how we got around the training limit, taught the car a racing line, and
  found out why our models drove worse on AWS than at home.
- **Part 2, preparing for a real car:** the simulator and the rules changed. We had to build a model that would
  survive a car we had never seen, and work out what a speed slider really does.
- **Part 3, race day.**

Each section is built around a problem we hit and how we solved it. All lap times are for a single lap.

---

## Part 1: the virtual qualifying

### Problem: ten hours of training per person

One training run takes hours, and we expected to need dozens. The console also could not continue a finished
training job.

**So we ran the simulator ourselves.** We set up the community's
[DeepRacer-for-Cloud](https://github.com/aws-deepracer-community/deepracer-for-cloud) stack on a MacBook: the
simulator in Docker on ARM64, with MinIO standing in for Amazon S3. From then on, training cost only time, and we
could continue any saved checkpoint, which no AWS job allowed.

### Starting from published winners

Our first models showed how far there was to go. AWS's centre-line example left the track about ten times per lap.
The reward of the University of Sydney's 2020 winners ([Suntup et al.](https://github.com/MatthewSuntup/DeepRacer))
did much better, and our adaptation of their finals reward got down to about **14 s** per lap.

But the cars still mostly followed the centre line, and every extra hour of training helped less than the one
before. We needed a better idea of where the car should drive.

### Idea: teach the car a racing line

A fast lap does not follow the centre line. It uses the full width of the track to make the corners less sharp.

We computed a racing line with a target speed for every point. On paper it was an **8.0 s lap**, so tight that it
left about **2 mm** of spare room at its tightest point.

The reward places the car on that line and pays for staying close to it, pointing along it and matching its target
speed, which brakes before every corner. We also matched the action list to the line: fast actions that only steer
a little, and wide steering only at low speed.

It worked. Our average lap dropped from 14 s to **10.5 s**, with all 30 test laps clean and a best lap of
9.57 s. On the way we found that one exploration setting (PPO's entropy coefficient) alone was worth 0.3 s a lap.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/racing-line-dark.png">
    <img src="img/racing-line-light.png" alt="The racing line on Forever Raceway, coloured by target speed from 2 to 4 m/s">
  </picture>
</p>

### A robot driver as a yardstick

Was the network the limit, or the line? We wrote a controller that drives the same line with the same actions, but
reads the exact simulator position instead of looking through the camera. It lapped in **9.0 s**, a full 1.5 s
faster than our network, and on the first straight it asked for much more speed.

The step logs showed why. In almost half of the network's slow steps, the action list had *no faster action at the
steering angle the car needed*. The list of actions, not only the reward, was limiting the speed. This idea came
back in Part 2.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/straight-speed-dark.png">
    <img src="img/straight-speed-light.png" alt="Commanded speed along the first straight: the robot driver near 3.5 to 4 m/s, the network near 3 m/s">
  </picture>
</p>

### Twenty more rewards

Over the next two weeks we tried more than 20 reward versions that built the line from the track itself. One used a
minimum-curvature line from
[TUM's race trajectory optimisation](https://github.com/TUMFTM/global_racetrajectory_optimization), about a metre
shorter than the centre line. To compare the versions, we built tools that measured corner entry, apex and exit
speeds and timed the straights. The best version averaged **10.1 s** a lap, with a best lap of 9.42 s.

### Problem: models that were fast at home were bad on AWS

On 17 October we compared the step logs of a model trained at home with its twin trained on AWS. The difference was
not in the reward. It was in the clock. Our simulator made a driving decision every 0.066 s, like clockwork. AWS
took about twice as long on average, and one gap in ten lasted more than a quarter of a second.

At 3.5 m/s that means the car could drive **92 cm** without a new decision: more than the width of the track. A
policy trained at a steady 15 Hz had never learned to steer that far ahead.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/decision-distance-dark.png">
    <img src="img/decision-distance-light.png" alt="Distance driven before the next decision at 1.5 to 3.5 m/s: our simulator 23 cm, AWS 47 cm on average and 92 cm on one decision in ten at 3.5 m/s">
  </picture>
</p>

**First we ruled out the reward:** replayed on almost 28,000 states rebuilt from the AWS logs, our code reproduced
every AWS reward exactly. **Then we found a second victim:** rewards that used `steps / 15` as a stopwatch. At AWS
timing, a 10 s lap looked like a 4.9 s lap.

**Our solutions:**
- **Copy the AWS clock.** We built a simulator image that delivers camera frames with the same uneven gaps: the
  physics keeps running, and the policy only sees the last image.
- **Stop counting steps as time** in the reward.
- **Slow the actions down** by 20 %, so the car could survive the long gaps.

### Problem: models trained at home could not be uploaded

The console's model import answered every upload with *"The specified key does not exist."* We tracked it down by
removing files one at a time from a genuine AWS export. The importer needs two signed provenance files that only
AWS creates.

From then on, the qualifying model had to be trained in the console. Our own simulator became the place to test
recipes, not to produce the racer.

### Problem: the reward had to fit into 8 KB

The console sent the reward, the action list and all settings in one web request, capped at **8,192 bytes**. Our
reward built its own racing line, corners and target speeds from the track's waypoints when it started, instead of
storing them, and even so it did not fit. So we compacted it: the same code, with every name shortened to one or
two letters. Unreadable, but it fit. Both versions are in [`reward/`](reward/).

### Trust the trajectory, not the flag

Two traps taught us to look at whole laps instead of summary numbers:

1. **A lap that was too good.** A training "lap" of 8.4 s turned out to be the car cutting across the infield. The
   simulator called it complete. Our reward, correctly, paid nothing for it.
2. **A reward that looked healthy but wasn't.** It rose almost perfectly with how far the car got. But among
   finished laps, it did not care at all how fast they were. It paid for finishing, not for finishing fast.

So every candidate was judged the same way: a fixed checkpoint, 30 laps, every off-track counted.

### Fourteen Marks

Under the copied AWS clock we trained a series of fresh models, "Mark1" to "Mark14", mostly 9 hours each. With the
slower clock and slower actions, laps took about 13 s instead of 10.5 s, but these were the conditions that would
count.

**The biggest lessons came from the action list:**
- **A fast action is only useful if the car can use it.** Mark8's fastest actions were barely used.
- **Slow recovery actions matter.** A slow, sharp turn still took 11 % of Mark9's driving time.
- **Mark14 changed only one thing:** it added a single slow recovery turn to Mark13's list.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/marks-laps-dark.png">
    <img src="img/marks-laps-light.png" alt="Every evaluation lap of Mark9, Mark13 and Mark14: Mark14 has the fastest laps and the most off-tracks">
  </picture>
</p>

Mark9 was the safest and Mark14 the fastest. With 5 laps to drive, we chose speed.

### Mark14 qualifies

Mark14's recipe went into the AWS console for about 9.5 hours of training. On the qualifying track it drove
**5 laps in 1:00.637**, about 12.1 s a lap, **which was 2nd place.**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/mark14-actions-dark.png">
    <img src="img/mark14-actions-light.png" alt="Mark14's 16 actions as speed against steering angle, with the added slow recovery turn highlighted">
  </picture>
</p>

<!-- Optional: a screenshot of the qualifying leaderboard.
<p align="center"><img src="img/quali-leaderboard.png" width="720" alt="Virtual qualifying leaderboard"></p>
-->

---

## Part 2: preparing for a real car

### Problem: the simulator changed under us

For the finale, the event moved to a new AWS environment. A test run on 12 November showed a steady 15 Hz, just
like our original simulator. That undid the timing work from Part 1. We switched our simulator back to the stock
image and checked that local twins of console models drive the same way.

### Idea: one reward for every track

A racing-line reward is tied to one track and to the exact view of it. A real camera in a real hall would not
reproduce that view. We wanted a driver, not a memorised lap.

So we wrote a general reward that works from any track's waypoints. It sets a target speed from the curvature
ahead, adds a safety margin from the distance to the edge, and pays a bonus for finishing a lap quickly.

**The test:** we moved a model to a track it had never seen. Its very **first** attempt was a complete lap, at the
same average speed it drove on Forever Raceway.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/unseen-track-dark.png">
    <img src="img/unseen-track-light.png" width="620" alt="The very first lap of a Forever-trained model on the re:Invent 2018 track, complete in 8.0 s">
  </picture>
</p>

### Finding: speed lives in the action list

For three runs we raised the reward for going fast, and the car did not get any faster. The step logs explained
why: the car's real speed follows the average of its last few speed commands, about half a second of them, and
more reward pressure did not change which actions the network picked.

Changing the actions themselves did work, as the robot driver had hinted in September. A faster action list saved
**more than a second per lap**.

### Tuning the reward without the simulator

Trying reward weights by training costs hours each. Instead we replayed saved driving logs through every candidate
reward, offline, and kept the weights that ranked fast, clean laps above slow or risky ones. Only then did a reward
get simulator time.

### Generalist first, specialist last

Training became a curriculum: several tracks for general driving, then Forever Raceway, then a short last stage with
more reward for speed. Every candidate was also tested on tracks it had never seen, and on Forever Raceway with a
blurred camera image, standing in for a real, imperfect camera.

### Problem: the rules changed twice

1. **The race format.** We had expected a single timed lap, where one off-track would lose everything. The final
   rules made it the best lap in 3 minutes. So we built a **Monte Carlo race simulator** that replays thousands of
   3-minute runs from each model's measured lap times and off-track rates. Its answer: **bank one safe lap, then
   push.** With about 19 laps in 3 minutes, a faster setting wins even if it goes off much more often.
2. **The models.** Only models trained in the event's console could race. We moved the final training to the
   console, as chains of short jobs across both team accounts, then downloaded every checkpoint and tested it
   locally. That is how we found a **"checkpoint lottery":** neighbouring checkpoints of the same run differed by
   almost half a second a lap. So we tested every checkpoint, not just the one the console called best.

### Problem: what does "80 %" mean on a real car?

In the finale, a team member sets the speed in percent. But our simulator laps at full speed were already close to
the real-car record on this track: about 8.5 s, and **7.9 s** at our fastest, against a record of 8.14 s. We had
to know what the slider really does.

It turned out the car does not scale speed linearly. It maps the model's fastest action to full throttle, sends
slower ones through a quadratic curve, and only then applies the slider. So we copied that curve into the simulator
and ran the race model at every level from 60 % to 100 %. It stayed clean up to about **80 %**. At **82 %** the
off-tracks jumped, almost all of them in the hairpin and in T2.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/throttle-dark.png">
    <img src="img/throttle-light.png" alt="Left: the car's throttle curve against a linear one. Right: the race model's lap time and clean laps by slider level, with a step at 82 %">
  </picture>
</p>

We fed these laps into the Monte Carlo race simulator, and it gave us the race plan: **bank one lap at 77.5 %,
then push to 90 %.** Pushing harder gained almost nothing at first and then lost more than it gave.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/push-level-dark.png">
    <img src="img/push-level-light.png" alt="Median best lap in 3 minutes by push level: 8.62 s at 80 %, 8.03 s at 90 %, 7.96 s at 93 % and 8.82 s at 96 %">
  </picture>
</p>

### Tools for race day

We turned all of this into pages we could use at the track:
1. **Race card:** one page with the model, the spare, the slider plan, what to watch at each corner and a run log.
2. **Slider Finder:** a page for logging each real lap with its slider level and result. It compares the laps with
   three models of how the car might turn percent into speed, and suggests the next level to try.

Both assumed one slider level per lap, because **we didn't know that we could change the speed during a lap.**
When we found out on race day, we built a third tool the same day:

3. **Slow-down Map:** where the simulated off-tracks happen at each slider level, and so where to drop the speed
   before the hairpin and where to raise it again, timed for the slider's delay.

<table>
  <tr>
    <td width="50%" valign="top"><img src="img/tool-slider-finder.png" alt="Slider Finder: the suggested bank and push levels, a lap log by slider level and the time to bank one valid lap"></td>
    <td width="50%" valign="top"><img src="img/tool-slowdown-map.png" alt="Slow-down Map: where the race model leaves the track at each slider level and where to move the slider"></td>
  </tr>
  <tr>
    <td align="center"><em>Slider Finder</em></td>
    <td align="center"><em>Slow-down Map</em></td>
  </tr>
</table>

---

## Part 3: race day

On 5 December we met the real car for the first time, at Böllinger Höfe in Heilbronn. During every run, one of us
stood at the track with a tablet and changed the speed corner by corner.

<p align="center">
  <img src="img/team.jpg" width="420" alt="Team PRUA at the finale in Heilbronn">
  <br>
  <em>Team PRUA at the finale.</em>
</p>

**How the day went:**
1. **Opening time trial:** 11.505 s put us 5th, and into the knockout.
2. **Quarter-final:** won, with our fastest lap of the day, **9.826 s**.
3. **Semi-final:** won, with 10.252 s.
4. **Final:** three teams raced together. We finished **2nd**.

▶ [Watch one of our runs on YouTube](https://www.youtube.com/shorts/iLUKmdF8WmI).

Race day showed us a lot that no simulator could. We found out many interesting things, and we're already
looking forward to trying them next year.

## How we worked

Every training run had a written plan before it started: a parent checkpoint, one change, a reason and a time
limit. Every result was evaluated the same way and logged. The analysis was done in Python with NumPy and
Matplotlib, and the simulator ran in Docker. The charts in this README are drawn from our own logs. We used ChatGPT
(Codex) and Claude Code as coding assistants to build much of this tooling.

## Files in this repository

| Folder | Contents |
|---|---|
| [`reward/`](reward/) | The virtual-qualifying reward (Mark14), readable and compact, with its action list and training settings |
| [`logs/virtual-qualifying/`](logs/virtual-qualifying/) | Training metrics and step traces of the qualifying model from AWS |
| [`logs/finale/`](logs/finale/) | Training metrics of the race model (no code) |
| [`img/`](img/) | Figures and photos used in this README |

The reward we raced with in the finale is not published. Part 2 describes its ideas.

## References

- AWS DeepRacer: [developer guide](https://docs.aws.amazon.com/deepracer/).
- [DeepRacer-for-Cloud](https://github.com/aws-deepracer-community/deepracer-for-cloud): the community stack we
  trained on locally.
- M. Suntup et al., [AWS DeepRacer, USYD 2020](https://github.com/MatthewSuntup/DeepRacer): the qualifier reward
  we started from.
- A. Heilmeier et al., "Minimum curvature trajectory planning and control for an autonomous race car", *Vehicle
  System Dynamics*, 2020. Code:
  [TUMFTM/global_racetrajectory_optimization](https://github.com/TUMFTM/global_racetrajectory_optimization).
- AWS DeepRacer community blog,
  ["AWS DeepRacer League Championships 2024 – the last race"](https://blog.awsaicommunity.org/): real lap times on
  Forever Raceway.
