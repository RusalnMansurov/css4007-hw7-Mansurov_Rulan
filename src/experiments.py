"""Part D: learn Blackjack from simulated games (Gymnasium Blackjack-v1).

Run from the repository root:

    python src/experiments.py fixed      # evaluate the hit-below-20 policy
    python src/experiments.py qlearning  # train, freeze, evaluate Q-learning
    python src/experiments.py all        # both (default)

Learners only see (observation, action, reward, next observation, terminal).
The hidden dealer card and the environment's internals are never read.
"""
import argparse
import csv
import platform
import random
import sys
from pathlib import Path

import gymnasium as gym

from learners import (ACTION_NAMES, ACTIONS, END, HIT, STICK, ModelBased,
                      MonteCarlo, QLearning, TD0, fixed_policy_action)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIXED_DIR = OUT_DIR / "fixed-policy"
Q_DIR = OUT_DIR / "q-learning"

# --- settings from the assignment -------------------------------------------
GAMMA = 1.0
ALPHA = 0.1
FIXED_SEEDS = (11, 22, 33)
FIXED_GAMES = 10_000
CHECKPOINTS = (100, 1_000, 10_000)
MODEL_TOL = 0.000001
MODEL_MAX_SWEEPS = 10_000
Q_GAMES = 50_000
EPSILONS = (0.2, 0.0)
EVAL_SEEDS = {11: 1011, 22: 1022, 33: 1033}
EVAL_GAMES = 10_000
BLOCK = 1_000
MAX_ACTIONS = 100            # safety limit on player actions per game

NOACE_SUMS = range(4, 22)    # hard hands: 4..21
ACE_SUMS = range(12, 22)     # soft hands: 12..21
DEALER_CARDS = range(1, 11)  # 1 = ace


# =============================================================================
# Environment helpers
# =============================================================================
class Table:
    """One Blackjack-v1 environment. Seeded only at its first reset; later
    resets continue the same random sequence."""

    def __init__(self, seed):
        self.env = gym.make("Blackjack-v1", natural=False, sab=False)
        self.seed = seed
        self.started = False

    def reset(self):
        if not self.started:
            obs, _ = self.env.reset(seed=self.seed)
            self.started = True
        else:
            obs, _ = self.env.reset()
        return to_state(obs)


def to_state(obs):
    """(player sum, dealer showing card, usable ace as 0/1)."""
    return (int(obs[0]), int(obs[1]), int(bool(obs[2])))


def play_game(table, choose, update=None):
    """Play one game. Returns (transitions, cut_off).

    choose(state) -> action;  update(s, a, r, s2) is called after every step,
    with s2 = END for terminal transitions even though Gymnasium returns an
    observation there. Each transition keeps the raw next observation for
    logging. A game longer than MAX_ACTIONS player actions is cut off.
    """
    state = table.reset()
    transitions = []
    while True:
        if len(transitions) >= MAX_ACTIONS:
            return transitions, True
        action = choose(state)
        obs, reward, terminated, truncated, _info = table.env.step(action)
        if truncated:
            return transitions, True
        reward = float(reward)
        next_obs = to_state(obs)
        transitions.append({"state": state, "action": action, "reward": reward,
                            "next_obs": next_obs, "terminal": bool(terminated)})
        if update is not None:
            update(state, action, reward, END if terminated else next_obs)
        if terminated:
            return transitions, False
        state = next_obs


def baseline_policy(state):
    return fixed_policy_action(state[0])


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_versions():
    lines = [f"python {sys.version.split()[0]} ({platform.platform()})",
             f"gymnasium {gym.__version__}"]
    for name in ("numpy", "matplotlib"):
        try:
            module = __import__(name)
            lines.append(f"{name} {module.__version__}")
        except ImportError:
            lines.append(f"{name} not installed")
    write_text(OUT_DIR / "versions.txt", "\n".join(lines) + "\n")
    print("\n".join(lines))


def grid_text(cell, ace):
    """Fixed-width table: rows = player sum, columns = dealer showing card."""
    sums = ACE_SUMS if ace else NOACE_SUMS
    lines = ["sum\\dlr" + "".join(f"{d:>9}" for d in DEALER_CARDS)]
    for ps in sums:
        lines.append(f"{ps:>7}" + "".join(f"{cell((ps, d, int(ace))):>9}" for d in DEALER_CARDS))
    return "\n".join(lines)


def state_sort_key(s):
    return (s[2], s[0], s[1])


# =============================================================================
# Fixed-policy evaluation
# =============================================================================
def collect_fixed_games(seed):
    table = Table(seed)
    games, log_rows, cutoffs = [], [], 0
    for game_number in range(1, FIXED_GAMES + 1):
        transitions, cut = play_game(table, baseline_policy)
        for step, t in enumerate(transitions, start=1):
            log_rows.append({"seed": seed, "game": game_number, "step": step,
                             "player_sum": t["state"][0], "dealer_showing": t["state"][1],
                             "usable_ace": t["state"][2], "action": t["action"],
                             "reward": t["reward"], "next_player_sum": t["next_obs"][0],
                             "next_dealer_showing": t["next_obs"][1],
                             "next_usable_ace": t["next_obs"][2],
                             "terminal": t["terminal"], "cut_off_game": cut})
        if cut:
            cutoffs += 1          # excluded from every learner
        else:
            games.append(transitions)
    return games, log_rows, cutoffs


def learner_view(game):
    """(s, a, r, s2) with END for terminal transitions."""
    return [(t["state"], t["action"], t["reward"], END if t["terminal"] else t["next_obs"])
            for t in game]


def snapshot(n_games, model, mc, td):
    visited = sorted(mc.count, key=state_sort_key)
    for key in model.n_sas:                      # successors, for completeness
        if key[2] != END and key[2] not in mc.count:
            visited.append(key[2])
    policy = {s: fixed_policy_action(s[0]) for s in visited}
    result = model.evaluate(policy, sweeps=None, tol=MODEL_TOL, max_sweeps=MODEL_MAX_SWEEPS)
    return {"games": n_games, "visited": visited, "visits": dict(mc.count),
            "model": result["values"], "mc": {s: mc.value(s) for s in visited},
            "td": {s: (td.V[s] if s in td.V else None) for s in visited},
            "missing": result["missing"], "affected": result["affected"],
            "converged": result["converged"], "sweeps": result["sweeps"]}


def fmt_value(values, s):
    v = values.get(s)
    return "." if v is None else f"{v:+.3f}"


def run_fixed():
    FIXED_DIR.mkdir(parents=True, exist_ok=True)
    notes = ["Fixed-policy evaluation (hit below 20, stick at 20-21)", ""]
    gaps_rows, compare_rows = [], []

    for seed in FIXED_SEEDS:
        print(f"[fixed] seed {seed}: collecting {FIXED_GAMES} games ...")
        games, log_rows, cutoffs = collect_fixed_games(seed)
        write_csv(FIXED_DIR / f"games_seed{seed}.csv", log_rows,
                  ["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace",
                   "action", "reward", "next_player_sum", "next_dealer_showing",
                   "next_usable_ace", "terminal", "cut_off_game"])
        results = [g[-1]["reward"] for g in games]
        wins = sum(r > 0 for r in results)
        losses = sum(r < 0 for r in results)
        draws = sum(r == 0 for r in results)
        notes.append(f"seed {seed}: {len(games)} complete games, cut-offs excluded: {cutoffs}; "
                     f"wins {wins}, losses {losses}, draws {draws}, "
                     f"mean reward {sum(results) / len(results):+.4f}")

        model, mc, td = ModelBased(GAMMA), MonteCarlo(GAMMA), TD0(ALPHA, GAMMA)
        snaps = {}
        for n, game in enumerate(games, start=1):
            view = learner_view(game)
            for s, a, r, s2 in view:
                model.observe(s, a, r, s2)
                td.update(s, r, s2)
            mc.process_episode(view)
            if n in CHECKPOINTS:
                snaps[n] = snapshot(n, model, mc, td)

        md = [f"# Fixed policy, seed {seed}", "",
              "Cells show the estimate; '.' = no estimate (state never visited). "
              "Rows: player sum, columns: dealer showing card (1 = ace).", ""]
        for n in CHECKPOINTS:
            sn = snaps[n]
            notes.append(f"  seed {seed}, after {n} games: {len(sn['visited'])} states visited; "
                         f"model-based converged = {sn['converged']} in {sn['sweeps']} sweeps "
                         f"(tolerance {MODEL_TOL}, max {MODEL_MAX_SWEEPS}); states with unobserved "
                         f"policy action = {len(sn['missing'])}; values affected by missing "
                         f"successors = {len(sn['affected'])}")
            est_rows = []
            for s in sn["visited"]:
                status = "missing" if s in sn["missing"] else (
                    "affected" if s in sn["affected"] else "observed")
                est_rows.append({"usable_ace": s[2], "player_sum": s[0], "dealer_showing": s[1],
                                 "visits": sn["visits"].get(s, 0),
                                 "model_value": sn["model"].get(s), "mc_value": sn["mc"].get(s),
                                 "td_value": sn["td"].get(s), "model_status": status})
            write_csv(FIXED_DIR / f"estimates_seed{seed}_games{n}.csv", est_rows,
                      ["usable_ace", "player_sum", "dealer_showing", "visits", "model_value",
                       "mc_value", "td_value", "model_status"])

            md += [f"## After {n} games", "",
                   f"Model-based evaluation: converged = {sn['converged']}, sweeps = {sn['sweeps']}; "
                   f"missing = {len(sn['missing'])}, affected = {len(sn['affected'])}.", ""]
            for ace in (False, True):
                title = "usable ace" if ace else "no usable ace"
                tables = [("visit counts", lambda s: str(sn["visits"].get(s, 0)) if sn["visits"].get(s) else "."),
                          ("model-based V", lambda s: fmt_value(sn["model"], s)),
                          ("Monte Carlo V", lambda s: fmt_value(sn["mc"], s)),
                          ("TD(0) V", lambda s: fmt_value(sn["td"], s))]
                for name, cell in tables:
                    md += [f"### {title} - {name}", "", "```", grid_text(cell, ace), "```", ""]

            common = [s for s in sn["visited"] if sn["model"].get(s) is not None]
            def mad(x, y):
                return sum(abs(sn[x][s] - sn[y][s]) for s in common) / len(common)
            gaps_rows.append({"seed": seed, "games": n, "states_visited": len(sn["visited"]),
                              "mean_abs_diff_model_vs_mc": mad("model", "mc"),
                              "mean_abs_diff_td_vs_mc": mad("td", "mc"),
                              "mean_abs_diff_td_vs_model": mad("td", "model")})
        write_text(FIXED_DIR / f"tables_seed{seed}.md", "\n".join(md) + "\n")

        # frequently and rarely visited states (ranked by the final visit counts)
        final = snaps[CHECKPOINTS[-1]]
        ranked = sorted(final["visited"], key=lambda s: (-final["visits"][s], state_sort_key(s)))
        chosen = [("frequent", s) for s in ranked[:5]] + [("rare", s) for s in ranked[-5:]]
        for group, s in chosen:
            for n in CHECKPOINTS:
                sn = snaps[n]
                compare_rows.append({"seed": seed, "group": group, "usable_ace": s[2],
                                     "player_sum": s[0], "dealer_showing": s[1], "games": n,
                                     "visits": sn["visits"].get(s, 0),
                                     "model_value": sn["model"].get(s), "mc_value": sn["mc"].get(s),
                                     "td_value": sn["td"].get(s)})

    write_csv(FIXED_DIR / "method_gaps.csv", gaps_rows,
              ["seed", "games", "states_visited", "mean_abs_diff_model_vs_mc",
               "mean_abs_diff_td_vs_mc", "mean_abs_diff_td_vs_model"])
    write_csv(FIXED_DIR / "comparison_states.csv", compare_rows,
              ["seed", "group", "usable_ace", "player_sum", "dealer_showing", "games", "visits",
               "model_value", "mc_value", "td_value"])
    notes += ["", "Only the policy action is ever observed in a visited state, so the other action is "
              "unobserved there; policy evaluation does not need it. Unvisited states have no estimate "
              "and are shown as '.' (they are not filled with zeros or with rules of the game)."]
    write_text(FIXED_DIR / "notes.txt", "\n".join(notes) + "\n")
    print("\n".join(notes))


# =============================================================================
# Q-learning
# =============================================================================
def train_q(seed, epsilon):
    table = Table(seed)
    ql = QLearning(ALPHA, GAMMA)
    rng = random.Random(seed)            # seeded action generator

    def choose(state):
        if epsilon > 0 and rng.random() < epsilon:
            return rng.choice(ACTIONS)   # exploration: uniform over both actions
        best = ql.greedy_actions(state)
        return best[0] if len(best) == 1 else rng.choice(best)

    game_rewards, cutoffs = [], 0
    for _ in range(Q_GAMES):
        transitions, cut = play_game(table, choose, update=ql.update)
        if cut:
            cutoffs += 1
            game_rewards.append(None)
        else:
            game_rewards.append(transitions[-1]["reward"])
    return ql, game_rewards, cutoffs


def evaluate_policy(choose, eval_seed):
    table = Table(eval_seed)            # same seed restarted for every policy
    wins = losses = draws = cutoffs = 0
    total = 0.0
    for _ in range(EVAL_GAMES):
        transitions, cut = play_game(table, choose)
        if cut:
            cutoffs += 1
            continue
        r = transitions[-1]["reward"]
        total += r
        wins += r > 0
        losses += r < 0
        draws += r == 0
    done = wins + losses + draws
    return {"wins": wins, "losses": losses, "draws": draws, "cutoffs": cutoffs,
            "games": EVAL_GAMES, "mean_reward": total / done if done else float("nan")}


def eps_tag(epsilon):
    return f"eps{epsilon:g}".replace(".", "p")


def save_q_outputs(ql, seed, epsilon):
    tag = eps_tag(epsilon)
    states = sorted({s for (s, _a) in ql.Q} | {s for (s, _a) in ql.visits}, key=state_sort_key)
    rows = []
    for s in states:
        best = ql.greedy_actions(s)
        greedy = "tie" if len(best) == 2 else ACTION_NAMES[best[0]]
        rows.append({"usable_ace": s[2], "player_sum": s[0], "dealer_showing": s[1],
                     "Q_stick": ql.q(s, STICK), "Q_hit": ql.q(s, HIT),
                     "visits_stick": ql.visits.get((s, STICK), 0),
                     "visits_hit": ql.visits.get((s, HIT), 0), "greedy": greedy})
    write_csv(Q_DIR / f"q_table_{tag}_seed{seed}.csv", rows,
              ["usable_ace", "player_sum", "dealer_showing", "Q_stick", "Q_hit",
               "visits_stick", "visits_hit", "greedy"])

    def policy_cell(s):
        v = ql.visits.get((s, STICK), 0) + ql.visits.get((s, HIT), 0)
        if v == 0:
            return "."
        best = ql.greedy_actions(s)
        return "=" if len(best) == 2 else ("H" if best[0] == HIT else "S")

    def count_cell(s):
        h, st = ql.visits.get((s, HIT), 0), ql.visits.get((s, STICK), 0)
        return "." if h + st == 0 else f"{h}/{st}"

    md = [f"# Q-learning, epsilon = {epsilon:g}, training seed {seed}", "",
          "Greedy action: H = hit, S = stick, = tie (Q-values equal), . = state never visited. "
          "Rows: player sum, columns: dealer showing card (1 = ace). "
          "Visit counts are hit/stick.", ""]
    for ace in (False, True):
        title = "usable ace" if ace else "no usable ace"
        md += [f"## {title} - greedy action", "", "```", grid_text(policy_cell, ace), "```", "",
               f"## {title} - state-action visits (hit/stick)", "", "```",
               grid_text(count_cell, ace), "```", ""]
    write_text(Q_DIR / f"policy_{tag}_seed{seed}.md", "\n".join(md) + "\n")


def block_means(game_rewards):
    rows = []
    for b in range(len(game_rewards) // BLOCK):
        chunk = [r for r in game_rewards[b * BLOCK:(b + 1) * BLOCK] if r is not None]
        rows.append({"block": b + 1, "games_trained": (b + 1) * BLOCK,
                     "completed_games": len(chunk), "cutoffs": BLOCK - len(chunk),
                     "mean_reward": sum(chunk) / len(chunk) if chunk else float("nan")})
    return rows


def plot_results(curves, evals):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: plots skipped (pip install matplotlib)")
        return
    seeds = sorted({k[0] for k in curves})
    fig, axes = plt.subplots(1, len(seeds), figsize=(5.2 * len(seeds), 4.2), sharey=True)
    axes = [axes] if len(seeds) == 1 else list(axes)
    colors = {0.2: "tab:blue", 0.0: "tab:orange"}
    for ax, seed in zip(axes, seeds):
        for eps in EPSILONS:
            rows = curves[(seed, eps)]
            ax.plot([r["games_trained"] for r in rows], [r["mean_reward"] for r in rows],
                    color=colors[eps], label=f"training, epsilon={eps:g} (1000-game blocks)")
            ax.axhline(evals[(seed, f"Q-learning, epsilon={eps:g}")]["mean_reward"], color=colors[eps],
                       linestyle=":", label=f"evaluation, frozen greedy, epsilon={eps:g} trained")
        ax.axhline(evals[(seed, "fixed baseline (hit below 20)")]["mean_reward"], color="gray",
                   linestyle="--", label="evaluation, fixed baseline")
        ax.set_title(f"training seed {seed} (evaluation seed {EVAL_SEEDS[seed]})")
        ax.set_xlabel("training games")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean reward per game")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Q-learning on Blackjack: training curves (solid) vs evaluation (dotted/dashed)")
    fig.tight_layout()
    path = Q_DIR / "training_curves.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = ["fixed baseline (hit below 20)", "Q-learning, epsilon=0.2", "Q-learning, epsilon=0"]
    width = 0.25
    for i, name in enumerate(names):
        ax.bar([j + (i - 1) * width for j in range(len(seeds))],
               [evals[(seed, name)]["mean_reward"] for seed in seeds], width, label=name)
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([f"seed {s}\n(eval {EVAL_SEEDS[s]})" for s in seeds])
    ax.set_ylabel("mean reward, 10,000 evaluation games")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.legend(fontsize=8)
    ax.set_title("Evaluation only: frozen greedy policies vs baseline")
    fig.tight_layout()
    fig.savefig(Q_DIR / "evaluation_means.png", dpi=140)
    plt.close(fig)
    print(f"plots saved in {Q_DIR}")


def run_qlearning():
    Q_DIR.mkdir(parents=True, exist_ok=True)
    curves, evals, result_rows, training_rows = {}, {}, [], []
    for seed in FIXED_SEEDS:
        eval_seed = EVAL_SEEDS[seed]
        baseline = evaluate_policy(baseline_policy, eval_seed)
        evals[(seed, "fixed baseline (hit below 20)")] = baseline
        base_row = {"training_seed": seed, "policy": "fixed baseline (hit below 20)",
                    "evaluation_seed": eval_seed, **baseline}
        trained = []
        for eps in EPSILONS:
            print(f"[q-learning] seed {seed}, epsilon {eps:g}: training {Q_GAMES} games ...")
            ql, rewards, cutoffs = train_q(seed, eps)
            save_q_outputs(ql, seed, eps)
            curve = block_means(rewards)
            curves[(seed, eps)] = curve
            for row in curve:
                training_rows.append({"training_seed": seed, "epsilon": eps, **row})
            done = [r for r in rewards if r is not None]
            print(f"    training mean reward {sum(done) / len(done):+.4f}, cut-offs {cutoffs}, "
                  f"states visited {len({s for (s, _a) in ql.visits})}")

            eval_rng = random.Random(eval_seed)      # seeded generator for tie-breaking

            def greedy_choose(state, ql=ql, rng=eval_rng):
                best = ql.greedy_actions(state)      # reads only; the table is frozen
                return best[0] if len(best) == 1 else rng.choice(best)

            res = evaluate_policy(greedy_choose, eval_seed)
            name = f"Q-learning, epsilon={eps:g}"
            evals[(seed, name)] = res
            trained.append({"training_seed": seed, "policy": name,
                            "evaluation_seed": eval_seed, **res})
        result_rows += [base_row] + trained

    fields = ["training_seed", "policy", "evaluation_seed", "wins", "losses", "draws",
              "cutoffs", "games", "mean_reward"]
    write_csv(Q_DIR / "evaluation_results.csv", result_rows, fields)
    write_csv(Q_DIR / "training_curve.csv", training_rows,
              ["training_seed", "epsilon", "block", "games_trained", "completed_games",
               "cutoffs", "mean_reward"])
    md = ["| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | "
          "Mean reward |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in result_rows:
        md.append(f"| {r['training_seed']} | {r['policy']} | {r['evaluation_seed']} | {r['wins']} | "
                  f"{r['losses']} | {r['draws']} | {r['cutoffs']} | {r['mean_reward']:+.4f} |")
    write_text(Q_DIR / "evaluation_results.md", "\n".join(md) + "\n")
    print("\n".join(md))
    plot_results(curves, evals)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", nargs="?", default="all", choices=["fixed", "qlearning", "all"])
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    write_versions()
    if args.part in ("fixed", "all"):
        run_fixed()
    if args.part in ("qlearning", "all"):
        run_qlearning()


if __name__ == "__main__":
    main()