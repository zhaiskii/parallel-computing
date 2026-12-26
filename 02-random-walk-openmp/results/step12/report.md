# Step 12: schedule comparison

L=128, K=64, base seed=12345, and m=16 actual OpenMP threads.
N=448960 for x0=64 and N=14479872 for x0=1. The second N makes the two cases have nearly equal expected total steps.
One warm-up was discarded and the minimum of three measured runs is reported.

| x0 | N | Schedule | Minimum (s) | Maximum (s) |
|---:|---:|:---|---:|---:|
| 64 | 448960 | static | 0.543557 | 0.551692 |
| 64 | 448960 | static,1 | 0.539102 | 0.619605 |
| 64 | 448960 | dynamic,1 | 0.518722 | 0.522268 |
| 64 | 448960 | dynamic,8 | 0.557543 | 0.577618 |
| 64 | 448960 | guided,1 | 0.546220 | 0.670021 |
| 1 | 14479872 | static | 0.714612 | 0.801642 |
| 1 | 14479872 | static,1 | 0.734400 | 0.761843 |
| 1 | 14479872 | dynamic,1 | 0.697985 | 0.715259 |
| 1 | 14479872 | dynamic,8 | 0.704895 | 0.722448 |
| 1 | 14479872 | guided,1 | 0.707909 | 0.718573 |

For x0=64, dynamic,1 is the fastest observed schedule (0.518722 s); dynamic,8 is the slowest (0.557543 s), a measured ratio of 1.075.
For x0=1, dynamic,1 is the fastest observed schedule (0.697985 s); static,1 is the slowest (0.734400 s), a measured ratio of 1.052.
Its measured range overlaps with static, dynamic,8, guided,1, so three repetitions do not establish a reliable advantage over those schedules.

These timings are observed evidence for this computer and workload. Possible explanations are evaluated with the per-thread work measurements in step 13. Small chunks can improve work distribution but require more runtime scheduling operations; static scheduling has less assignment overhead but cannot react to blocks whose walks happen to take longer. A schedule with better measured work balance need not be faster if its scheduling overhead is larger.

Every run reproduced the same integer hit and total-step counts for its starting position, so changing the schedule did not change the experiment.
