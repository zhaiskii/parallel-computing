# Step 13: per-thread work and imbalance

L=128, K=64, base seed=12345; diagnostics use the same N values and schedules as step 12. W_j is the total number of simulated steps completed by thread j.

| x0 | Schedule | Walk range per thread | Step range per thread | I |
|---:|:---|:---|:---|---:|
| 64 | static | 28032–28096 | 114369058–115951838 | 1.00919 |
| 64 | static,1 | 28032–28096 | 113866408–115776704 | 1.00766 |
| 64 | dynamic,1 | 23808–28992 | 97404850–117679382 | 1.02422 |
| 64 | dynamic,8 | 25088–30144 | 102896368–123419714 | 1.07418 |
| 64 | guided,1 | 23488–29504 | 95653448–120766894 | 1.05109 |
| 1 | static | 904960–905024 | 113731260–117226406 | 1.01641 |
| 1 | static,1 | 904960–905024 | 114150700–116771998 | 1.01247 |
| 1 | dynamic,1 | 805504–956288 | 102896010–120074864 | 1.04110 |
| 1 | dynamic,8 | 815104–931328 | 103561030–119137086 | 1.03297 |
| 1 | guided,1 | 810560–949568 | 101823756–122641160 | 1.06336 |

For x0=64, static,1 has the smallest observed work imbalance (I=1.00766), while dynamic,8 has the largest (I=1.07418).
The fastest step 12 schedule was dynamic,1 at 0.518722 s, with I=1.02422; the smallest-I schedule was static,1, which took 0.539102 s.
For x0=1, static,1 has the smallest observed work imbalance (I=1.01247), while guided,1 has the largest (I=1.06336).
The fastest step 12 schedule was dynamic,1 at 0.697985 s, with I=1.04110; the smallest-I schedule was static,1, which took 0.734400 s.

I=1 would mean that no thread performed more steps than the per-thread average; larger values show that the most heavily loaded thread did more work than average. Static schedules can give nearly equal walk counts while still producing unequal W_j because random walks have different durations. Dynamic and guided schedules can redistribute blocks as threads finish, but small chunks require more scheduling operations.

The diagnostic executable was run separately from the step 12 timing executable. Consequently, these counters do not alter the principal timings. Compare I with the step 12 runtimes: lower I alone does not guarantee a shorter runtime, because scheduling overhead and execution effects also contribute.
