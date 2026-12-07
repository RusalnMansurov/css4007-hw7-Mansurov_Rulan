# HW7 submission — Blackjack

## AI-use declaration

I ran every command myself on my own machine, and all numbers, tables and plots in this file come from the outputs of my runs (they are in `outputs/`). The learners are implemented from scratch with the standard library only (no RL library); Gymnasium is used only for the Blackjack environment.

## Setup and reproduction

**Environment (from `outputs/versions.txt`):** Python 3.13.1 (Windows 11), gymnasium 1.4.0, numpy 2.3.4, matplotlib 3.11.2.
Environment: `gym.make("Blackjack-v1", natural=False, sab=False)`. Observation = (player sum, dealer showing card with ace = 1, usable ace 0/1). Actions: 0 = stick, 1 = hit. Learners only use observation, action, reward and the terminal flag; the hidden dealer card is never read. On a terminal step the next state is replaced by `END` (continuation value 0).

**Installation and commands** (run from the repository root; roughly half a minute to a minute in total):

```
py -m pip install -r requirements.txt      # gymnasium, matplotlib
py src\replay.py                           # Part C: fixed-history paper replay
py src\experiments.py fixed                # Part D: fixed-policy evaluation
py src\experiments.py qlearning            # Part D: Q-learning training + frozen evaluation
py src\experiments.py all                  # both parts of D (also writes outputs/versions.txt)
```

**Seeds and settings.** gamma = 1, alpha = 0.1. Fixed policy: 10,000 games for each of the seeds 11, 22, 33; checkpoints after 100, 1,000 and 10,000 games; model-based evaluation stops at tolerance 1e-6 (maximum 10,000 sweeps). Q-learning: 50,000 training games per seed (11, 22, 33), epsilon 0.2 and 0 (exploration picks uniformly between the two actions; greedy ties are broken with a seeded `random.Random`). Evaluation: 10,000 new games per policy, evaluation seeds 1011, 1022, 1033 paired with training seeds 11, 22, 33; the environment is restarted with the same seed for every evaluated policy, the Q-table is frozen (greedy actions, no exploration, no updates). Every environment is seeded only at its first reset. Safety limit: 100 player actions per game; cut-off games are recorded separately and are not counted as a win, loss, draw or complete return (there were 0 cut-offs in all runs).

**Repository layout:** `src/learners.py` (the four algorithms), `src/replay.py` (Part C), `src/experiments.py` (Part D), `data/` (given inputs), `outputs/paper-replay/`, `outputs/fixed-policy/`, `outputs/q-learning/`.

## Part A — Count states and actions

Paper answers (formulas, assumptions, example legal actions and hidden information): **[paper/HW7 CSS-4007.pdf](paper/HW7%20CSS-4007.pdf)**. Summary of the comparison table:

| Game | Representation | Formula | Kind of count | Action labels | Legal actions in my example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (sum 12–21, dealer 1–10, usable ace) | 10·10·2 = 200 (Q-table 200·2 = 400) | exact for this restricted representation | stick / hit (2) | 2 | dealer's face-down card |
| Durak, my hand | 6 cards out of 36 | C(36,6) = 1,947,792 | only a component of the state | play a card / pick up / end attack (36 + 2 = 38) | 6 opening cards; 4 when defending 10♣ with trump ♥ (A♣, 7♥, Q♥, pick up) | opponent's hand, order of the stock |
| Durak, opponent hand | 6 cards out of the 29 unknown | C(29,6) = 475,020 | only a component (stock order is extra) | same | — | same |
| Tic-tac-toe | each of 9 cells empty / X / O | 3^9 = 19,683 | upper bound (5,478 reachable) | 9 cells | 5 in X O X / . O . / . . . with X to move | none |
| Nim (2,3,4) | pile sizes and player to move | 3·4·5 = 60, times 2 players = 120 | encodings, upper bound (start position with the second player to move is unreachable) | (pile, number of stones): 2+3+4 = 9 | 9 at (2,3,4); 3 at (0,1,2) | none |

Main points: Durak by far needs the largest Q-table (huge hands/table/stock space, hidden information, 38 action labels); the number of action labels is fixed, while the number of legal actions depends on the position (Nim: 9 labels but 3 legal moves at (0,1,2)).

## Part B — Paper calculations

Scans of my paper work for all four methods (model-based, direct evaluation, TD(0), Q-learning): **[paper/HW7 CSS-4007.pdf](paper/HW7%20CSS-4007.pdf)**. It was committed in `dc80d84` ("Add handwritten paper calculations (Part A and Part B) before implementation") before any learner code. No corrections were needed, because the program reproduces every paper entry (see Part C), so there are no separate correction files.

## Part C — Reproduce the calculations

Fixed-history replay (reads `data/paper-games.csv` and `data/states.csv`, no random dealing): full log in [outputs/paper-replay/replay_log.txt](outputs/paper-replay/replay_log.txt); all 87 paper-vs-program comparisons (every sweep, pass and update) in [outputs/paper-replay/comparison.md](outputs/paper-replay/comparison.md) and `comparison.csv`; further tables in the same folder (`model_counts.csv`, `model_sweeps.csv`, `mc_returns.csv`, `td_updates.csv`, `q_updates.csv`, `final_tables.csv`).

Result: **87 of 87 entries match** (model-based 22/22, Monte Carlo 18/18, TD(0) 21/21, Q-learning 26/26). The condensed table below shows the final values; the largest difference anywhere is 2.8e-17.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | V(A) | sweep 2 | -0.333333 | -0.333333 | 0.0e+00 | exact match |
| Model-based | V(B) | sweep 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(C) | sweep 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(D) | sweep 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Model-based | V(E) | sweep 2 | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(A) | average | -0.333333 | -0.333333 | 0.0e+00 | exact match |
| Monte Carlo | V(B) | average | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(C) | average | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(D) | average | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Monte Carlo | V(E) | average | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(A) | final | -0.140030 | -0.140030 | -2.8e-17 | match (floating-point rounding only) |
| TD(0) | V(B) | final | -0.018100 | -0.018100 | -3.5e-18 | match (floating-point rounding only) |
| TD(0) | V(C) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(D) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| TD(0) | V(E) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(A,stick) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(A,hit) | final | -0.139220 | -0.139220 | 0.0e+00 | exact match |
| Q-learning | Q(B,stick) | final | -0.018100 | -0.018100 | -3.5e-18 | match (floating-point rounding only) |
| Q-learning | Q(B,hit) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(C,stick) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(C,hit) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(D,stick) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(D,hit) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(E,stick) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |
| Q-learning | Q(E,hit) | final | 0.000000 | 0.000000 | 0.0e+00 | exact match |

Why the differences are not exactly 0: my paper calculations use exact decimals (for example -0.073 + 0.1·(-1 + 0.073) = -0.1657), while the program uses binary floating point, where 0.1 cannot be represented exactly; the differences of order 1e-17 are rounding only. Model-based and Monte Carlo give the same A and B values on these histories (-1/3 and 0), while TD(0) and Q-learning with alpha = 0.1 and only two passes are still close to their zero initialisation. The Q-table also shows that a never-tried action has the initial value 0 (for example Q(B, hit) = 0, so the greedy action at B is "hit"); that zero is not evidence about the action.

## Part D — Simulated games

### Fixed-policy value estimates

Baseline policy: hit below 20, stick at 20–21. Same saved games, in the same order, were fed to the model-based learner, to every-visit Monte Carlo and to TD(0).

- Shared logs (every step: seed, game, step, observation, action, reward, next observation, terminal flag): [seed 11](outputs/fixed-policy/games_seed11.csv), [seed 22](outputs/fixed-policy/games_seed22.csv), [seed 33](outputs/fixed-policy/games_seed33.csv).
- Checkpoint value tables with visit counts, split into usable ace / no usable ace: [seed 11](outputs/fixed-policy/tables_seed11.md), [seed 22](outputs/fixed-policy/tables_seed22.md), [seed 33](outputs/fixed-policy/tables_seed33.md); the same numbers as CSV: `outputs/fixed-policy/estimates_seed<seed>_games<100|1000|10000>.csv`.
- Frequently and rarely visited states: [comparison_states.csv](outputs/fixed-policy/comparison_states.csv); method gaps: [method_gaps.csv](outputs/fixed-policy/method_gaps.csv); convergence notes: [notes.txt](outputs/fixed-policy/notes.txt).

Outcomes of the 10,000 baseline games (no cut-offs): seed 11: 2,991 wins / 6,415 losses / 594 draws, mean reward -0.3424; seed 22: 2,940 / 6,447 / 613, -0.3507; seed 33: 2,904 / 6,489 / 607, -0.3585.

**Missing states.** The table has 280 states (18 hard sums 4–21 and 10 soft sums 12–21, times 10 dealer cards). After 100 games only 96, 116 and 118 of them were visited (seeds 11, 22, 33), after 1,000 games 243, 245 and 247, and after 10,000 games all 280 in every seed. A state that was never visited has no estimate and is shown as "." in the tables, not as 0. The model-based evaluation converged at every checkpoint (5–12 sweeps, tolerance 1e-6), and it reported 0 states with an unobserved policy action and 0 values affected by missing successor information: every visited state was visited under the policy action, and since games are complete, every successor of a visited state was visited as well. The other action is unobserved in every visited state; policy evaluation does not need it. A caveat remains: a state visited once or twice has a model built from one or two observed transitions, so unseen transitions implicitly get probability 0.

**Differences among the three methods.** Mean absolute difference over all visited states:

| Seed | Games | States visited (of 280) | Mean abs. diff. model vs MC | TD vs MC | TD vs model |
| --- | --- | --- | --- | --- | --- |
| 11 | 100 | 96 | 0.180 | 0.712 | 0.622 |
| 11 | 1000 | 243 | 0.267 | 0.420 | 0.327 |
| 11 | 10000 | 280 | 0.103 | 0.165 | 0.126 |
| 22 | 100 | 116 | 0.051 | 0.780 | 0.747 |
| 22 | 1000 | 245 | 0.247 | 0.489 | 0.407 |
| 22 | 10000 | 280 | 0.111 | 0.177 | 0.128 |
| 33 | 100 | 118 | 0.103 | 0.828 | 0.774 |
| 33 | 1000 | 247 | 0.255 | 0.473 | 0.404 |
| 33 | 10000 | 280 | 0.110 | 0.160 | 0.119 |

At frequently visited states the model-based and Monte Carlo values are very close, and identical at states where the policy sticks (the model's value is then the mean reward, which equals the Monte Carlo average); for example seed 11 after 10,000 games, dealer 10 and no usable ace: sum 20 (606 visits) model +0.416, MC +0.416, TD +0.439; sum 19 (447 visits) -0.729 / -0.736 / -0.723; sum 18 (415 visits) -0.759 / -0.737 / -0.943. TD(0) with a constant alpha = 0.1 weights roughly the last ten visits, so it keeps fluctuating around the average (here -0.943 against -0.737). At rarely visited states the methods disagree strongly, because they use scarce data differently: for hard 4 against dealer 9 (one visit, seed 11, 10,000 games) Monte Carlo gives +1.000 (it copies the single return), the model gives -0.488 (it combines the one observed transition with the better-estimated successor states), and TD(0) gives 0.000 (one update with step 0.1 from the initial 0 moves the value only a tenth of the way towards its target). The gap between methods is mostly driven by such rare states. TD vs Monte Carlo shrinks steadily with more games, while model vs Monte Carlo is largest after 1,000 games, when many states have just been reached for the first time with one or two visits, and is smaller after 10,000 games (see the table).

### Q-learning and baseline evaluation

Evaluation of the frozen greedy tables and of the fixed baseline on 10,000 new games each (evaluation seeds 1011, 1022, 1033). Full results: [evaluation_results.csv](outputs/q-learning/evaluation_results.csv).

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | fixed baseline (hit below 20) | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | Q-learning, epsilon=0.2 | 1011 | 4121 | 4995 | 884 | 0 | -0.0874 |
| 11 | Q-learning, epsilon=0 | 1011 | 4222 | 4811 | 967 | 0 | -0.0589 |
| 22 | fixed baseline (hit below 20) | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | Q-learning, epsilon=0.2 | 1022 | 4220 | 4919 | 861 | 0 | -0.0699 |
| 22 | Q-learning, epsilon=0 | 1022 | 4137 | 4934 | 929 | 0 | -0.0797 |
| 33 | fixed baseline (hit below 20) | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | Q-learning, epsilon=0.2 | 1033 | 4201 | 4912 | 887 | 0 | -0.0711 |
| 33 | Q-learning, epsilon=0 | 1033 | 4119 | 4923 | 958 | 0 | -0.0804 |

### Plots and learned policies

![Training curves (solid) and evaluation means (dotted / dashed)](outputs/q-learning/training_curves.png)

The solid lines are training performance (mean reward in blocks of 1,000 training games, including exploration); the dotted and dashed horizontal lines are evaluation results of the frozen policies on new games. Evaluation bars: [evaluation_means.png](outputs/q-learning/evaluation_means.png). Training block means: [training_curve.csv](outputs/q-learning/training_curve.csv).

Learned policies and state-action counts (usable ace and no usable ace are separate tables in each file; H = hit, S = stick, = tie, . = never visited; counts are hit/stick):

| Training seed | epsilon = 0.2 | epsilon = 0 |
| --- | --- | --- |
| 11 | [policy](outputs/q-learning/policy_eps0p2_seed11.md), [Q-table](outputs/q-learning/q_table_eps0p2_seed11.csv) | [policy](outputs/q-learning/policy_eps0_seed11.md), [Q-table](outputs/q-learning/q_table_eps0_seed11.csv) |
| 22 | [policy](outputs/q-learning/policy_eps0p2_seed22.md), [Q-table](outputs/q-learning/q_table_eps0p2_seed22.csv) | [policy](outputs/q-learning/policy_eps0_seed22.md), [Q-table](outputs/q-learning/q_table_eps0_seed22.csv) |
| 33 | [policy](outputs/q-learning/policy_eps0p2_seed33.md), [Q-table](outputs/q-learning/q_table_eps0p2_seed33.csv) | [policy](outputs/q-learning/policy_eps0_seed33.md), [Q-table](outputs/q-learning/q_table_eps0_seed33.csv) |

### Explain your results

**Did the learned policy improve?** Yes, in all six training runs. The baseline's mean reward is -0.350, -0.355 and -0.355 (seeds 11, 22, 33). The frozen Q-learning policies reach between -0.059 and -0.087, which is an improvement of 0.26–0.29 per game; the win rate rises from about 29.5% to 41–42% and the loss rate falls from about 65% to 48–50%. With 10,000 games the standard error of a mean reward is about 0.01, so this improvement is far outside the noise. The learned policies still lose money on average (every mean is negative), so they are better, not good, and I did not compute an optimal reference.

**Prediction versus control.** In the fixed-policy experiment the model-based learner, Monte Carlo and TD(0) only predict: they estimate the state values of one given behaviour (hit below 20). They say how good that policy is (about -0.35 per game) but nothing about whether another action would be better. Q-learning solves control: it learns values of state-action pairs, so it can compare hit and stick in each state and change the policy, and the evaluation shows the result. The three prediction methods also differ in how they use the data (see above), whereas Q-learning is the one that changes behaviour.

**Terminal updates.** At the end of a game the continuation value is 0, so the target is just the reward. Gymnasium still returns an observation on a terminal step (for example a busted sum such as 25); the code replaces it with `END`, so the learners never bootstrap from a meaningless busted state and no value is ever stored for it. This matters because almost every game's reward arrives only on the last transition.

**Usable aces.** The usable-ace flag is part of the state, and the learned tables are different for the two cases. A soft hand cannot bust on the next card (the ace drops from 11 to 1), so hitting is cheap: in the seed 11, epsilon 0.2 table, soft 12–16 hits against almost every dealer card, and soft 20–21 sticks against every card, while the middle (soft 17–19) is mixed. Hard hands from 17 up almost always stick: in each of the six runs, among the 50 hard states with sum 17–21 the greedy action is hit in only 1–4 of them. The baseline ignores the flag and hits every sum below 20, including soft 19 and hard 17–19, which is a likely cause of much of its loss. Soft states are 100 of the 280 table states. In total, 55–69 of the 280 greedy actions differ from the baseline's action, depending on the run.

**Exploration.** With epsilon 0.2, 20% of training actions are random, so the training curve measures the exploring behaviour and not the greedy policy: mean training reward over all 50,000 games was -0.148, -0.143 and -0.143, while the frozen greedy policies score -0.087, -0.070 and -0.071 in evaluation. With epsilon 0 the training reward (-0.081, -0.083, -0.072) is close to the evaluation reward, because there is no random cost. In evaluation there is no consistent winner: epsilon 0 is better by 0.029 on seed 11 but worse by 0.010 and 0.009 on seeds 22 and 33, all within a few standard errors. Epsilon 0 still explored enough here, probably because most true action values in Blackjack are negative, so the initial value 0 looks optimistic and pushes the agent to try both actions, plus random tie-breaking and the randomness of the cards. That is my interpretation, not something I tested, and it would not hold in every environment.

**Coverage.** All 280 states were visited in every run, but coverage is very uneven: in each run between 112 and 118 states were visited fewer than 100 times, and in the seed 11, epsilon 0.2 run the least visited state had 17 visits. In the fixed-policy experiment some states had 1–2 visits in 10,000 games. Decisions in rarely visited states are based on few samples and should not be trusted; the state-action count tables in the policy files show which cells these are.

**Variation across seeds.** Evaluation rewards differ by seed (for epsilon 0.2: -0.087, -0.070, -0.071; for epsilon 0: -0.059, -0.080, -0.080), and the greedy tables differ more than the rewards do: among states with at least 200 visits in all three seeds, the greedy action is identical in all three seeds for only 86 of 120 states (epsilon 0.2) and 91 of 121 states (epsilon 0). The same seed with epsilon 0.2 and epsilon 0 agrees in 97–106 of 122–125 well-visited states. An example of noise: for hard 17 against a dealer 10 the seed 11, epsilon 0.2 table chooses hit (Q(hit) = -0.420 against Q(stick) = -0.850 after about 885 visits of each action), while the other five runs choose stick; with a constant step size alpha = 0.1 the Q-values keep fluctuating, so the final table is a snapshot and decisions close to a tie can flip. Because of this I consider the reward comparison (and the clear improvement over the baseline) reliable, and single entries of the learned policy table, especially for rarely visited states, unreliable.