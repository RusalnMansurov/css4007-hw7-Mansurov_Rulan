"""Part C: reproduce the paper calculations on the supplied fixed histories.

Run from the repository root:

    python src/replay.py

Reads  data/paper-games.csv and data/states.csv  (no random dealing, no
Gymnasium). Writes everything to outputs/paper-replay/ and prints it too.
Only the standard library is needed.
"""
import csv
from pathlib import Path

from learners import (ACTION_NAMES, ACTIONS, END, HIT, STICK, ModelBased,
                      MonteCarlo, QLearning, TD0, fixed_policy_action)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs" / "paper-replay"

GAMMA = 1.0
ALPHA = 0.1
MODEL_SWEEPS = 2
TD_Q_PASSES = 2
MATCH_TOL = 1e-9
STATE_ORDER = ["A", "B", "C", "D", "E"]

# ---------------------------------------------------------------------------
# Paper results (transcribed from my handwritten calculations).
# Keys use (game, step) for per-transition lists; actions: 0 stick, 1 hit.
# ---------------------------------------------------------------------------
PAPER_PROB = {("A", HIT, "B"): 2 / 3, ("A", HIT, END): 1 / 3, ("B", STICK, END): 1.0,
              ("C", HIT, "D"): 1.0, ("D", HIT, "E"): 1.0, ("E", STICK, END): 1.0}
PAPER_MEAN_REWARD = {("A", HIT, "B"): 0.0, ("A", HIT, END): -1.0, ("B", STICK, END): 0.0,
                     ("C", HIT, "D"): 0.0, ("D", HIT, "E"): 0.0, ("E", STICK, END): 0.0}
PAPER_V = {1: {"A": -1 / 3, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0},
           2: {"A": -1 / 3, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0}}
PAPER_MC_RETURN = {(1, 1): 1.0, (1, 2): 1.0, (2, 1): -1.0, (3, 1): 0.0,
                   (3, 2): 0.0, (3, 3): 0.0, (4, 1): -1.0, (4, 2): -1.0}
PAPER_MC_AVG = {"A": -1 / 3, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0}
PAPER_MC_N = {"A": 3, "B": 2, "C": 1, "D": 1, "E": 1}
# New value after each update, in game order: (1,1) (1,2) (2,1) (3,1) (3,2) (3,3) (4,1) (4,2)
PAPER_TD_NEW = {1: [0.0, 0.1, -0.1, 0.0, 0.0, 0.0, -0.08, -0.01],
                2: [-0.073, 0.091, -0.1657, 0.0, 0.0, 0.0, -0.14003, -0.0181]}
PAPER_Q_NEW = {1: [0.0, 0.1, -0.1, 0.0, 0.0, 0.0, -0.08, -0.01],
               2: [-0.072, 0.091, -0.1648, 0.0, 0.0, 0.0, -0.13922, -0.0181]}
PAPER_TD_FINAL = {"A": -0.14003, "B": -0.0181, "C": 0.0, "D": 0.0, "E": 0.0}
PAPER_Q_FINAL = {("A", HIT): -0.13922, ("A", STICK): 0.0, ("B", HIT): 0.0,
                 ("B", STICK): -0.0181, ("C", HIT): 0.0, ("C", STICK): 0.0,
                 ("D", HIT): 0.0, ("D", STICK): 0.0, ("E", HIT): 0.0, ("E", STICK): 0.0}

# ---------------------------------------------------------------------------
LOG = []
COMPARISON = []


def say(text=""):
    print(text)
    LOG.append(text)


def compare(method, item, where, paper, program, note=""):
    diff = program - paper
    if not note:
        if diff == 0:
            note = "exact match"
        elif abs(diff) < MATCH_TOL:
            note = "match (floating-point rounding only)"
        else:
            note = "DIFFERENT - investigate"
    COMPARISON.append({"method": method, "state_action": item, "sweep_pass_update": where,
                       "paper_result": paper, "program_result": program,
                       "difference": diff, "explanation": note})


def write_csv(name, rows, fields):
    with open(OUT_DIR / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_states():
    with open(DATA_DIR / "states.csv", newline="", encoding="utf-8") as f:
        return {row["label"]: {"player_sum": int(row["player_sum"]),
                               "dealer_showing": int(row["dealer_showing"]),
                               "usable_ace": int(row["usable_ace"])}
                for row in csv.DictReader(f)}


def load_games():
    """Games in file order: {game_id: [transition dicts in step order]}."""
    games = {}
    with open(DATA_DIR / "paper-games.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            terminated = row["terminated"].strip().lower() == "true"
            t = {"game": int(row["game"]), "step": int(row["step"]),
                 "state": row["state"], "action": int(row["action"]),
                 "next_state": row["next_state"], "reward": float(row["reward"]),
                 "terminated": terminated}
            if terminated != (t["next_state"] == END):
                raise ValueError(f"terminated flag and END disagree: {row}")
            games.setdefault(t["game"], []).append(t)
    for transitions in games.values():
        transitions.sort(key=lambda t: t["step"])
    return games


def tup(t):
    return (t["state"], t["action"], t["reward"], t["next_state"])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    states = load_states()
    games = load_games()
    flat = [t for g in games.values() for t in g]      # 8 transitions, game order

    say("HW7 Part C - replay of the supplied paper histories")
    say(f"gamma = {GAMMA}, alpha = {ALPHA}, all values/Q start at 0, V(END) = 0")
    say("")
    say("States (data/states.csv):")
    for label in STATE_ORDER:
        s = states[label]
        say(f"  {label}: player sum {s['player_sum']}, dealer shows {s['dealer_showing']}, "
            f"usable ace {s['usable_ace']}")

    policy = {label: fixed_policy_action(states[label]["player_sum"]) for label in STATE_ORDER}
    say("")
    say("Fixed policy (hit below 20, stick at 20-21): " +
        ", ".join(f"{s}->{ACTION_NAMES[a]}" for s, a in policy.items()))
    consistent = all(t["action"] == policy[t["state"]] for t in flat)
    say(f"Every action in the supplied histories agrees with this policy: {consistent}")

    # ------------------------------------------------------------------ 1
    say("")
    say("=" * 72)
    say("1. MODEL-BASED LEARNING")
    say("=" * 72)
    model = ModelBased(GAMMA)
    for t in flat:
        model.observe(*tup(t))

    say("Counts, estimated probabilities and mean rewards:")
    model_rows = []
    for s in STATE_ORDER:
        for a in ACTIONS:
            n = model.n_sa.get((s, a), 0)
            if n == 0:
                say(f"  N({s},{ACTION_NAMES[a]}) = 0   (unobserved - the model knows nothing about it)")
                model_rows.append({"state": s, "action": ACTION_NAMES[a], "N_sa": 0,
                                   "next_state": "", "N_sas": "", "T": "", "mean_reward": ""})
                continue
            for s2 in model.successors(s, a):
                k = model.n_sas[(s, a, s2)]
                p = model.prob(s, a, s2)
                r = model.mean_reward(s, a, s2)
                say(f"  N({s},{ACTION_NAMES[a]}) = {n}; -> {s2}: {k}; "
                    f"T = {k}/{n} = {p:.6f}; mean reward = {r:+.6f}")
                model_rows.append({"state": s, "action": ACTION_NAMES[a], "N_sa": n,
                                   "next_state": s2, "N_sas": k, "T": p, "mean_reward": r})
                compare("Model-based", f"T({s},{ACTION_NAMES[a]},{s2})", "counts",
                        PAPER_PROB[(s, a, s2)], p)
                compare("Model-based", f"R({s},{ACTION_NAMES[a]},{s2})", "counts",
                        PAPER_MEAN_REWARD[(s, a, s2)], r)
    write_csv("model_counts.csv", model_rows,
              ["state", "action", "N_sa", "next_state", "N_sas", "T", "mean_reward"])

    say("")
    say(f"Synchronous policy evaluation, V0 = 0, {MODEL_SWEEPS} sweeps (no max over actions):")
    result = model.evaluate(policy, sweeps=MODEL_SWEEPS)
    sweep_rows = []
    previous = {s: 0.0 for s in STATE_ORDER}
    for k, values in enumerate(result["history"], start=1):
        say(f"  Sweep {k}:")
        for s in STATE_ORDER:
            terms = []
            for s2 in model.successors(s, policy[s]):
                nxt = 0.0 if s2 == END else previous[s2]
                terms.append(f"{model.prob(s, policy[s], s2):.4f}*({model.mean_reward(s, policy[s], s2):+g}"
                             f"+{nxt:.4f})")
            say(f"    V{k}({s}) = {' + '.join(terms)} = {values[s]:+.6f}")
            sweep_rows.append({"sweep": k, "state": s, "value": values[s]})
            compare("Model-based", f"V({s})", f"sweep {k}", PAPER_V[k][s], values[s])
        previous = values
    write_csv("model_sweeps.csv", sweep_rows, ["sweep", "state", "value"])
    say("  Unobserved pairs (not used by the fixed policy): " +
        ", ".join(f"({s},{ACTION_NAMES[a]})" for s in STATE_ORDER for a in ACTIONS
                  if model.n_sa.get((s, a), 0) == 0))

    # ------------------------------------------------------------------ 2
    say("")
    say("=" * 72)
    say("2. DIRECT EVALUATION (every-visit Monte Carlo, one pass)")
    say("=" * 72)
    mc = MonteCarlo(GAMMA)
    mc_rows = []
    for gid, transitions in games.items():
        records = mc.process_episode([tup(t) for t in transitions])
        for step, s, g in records:
            say(f"  Game {gid} step {step}: state {s}, return from here to the end = {g:+.6f}")
            mc_rows.append({"game": gid, "step": step, "state": s, "return": g})
            compare("Monte Carlo", f"G({s})", f"game {gid} step {step}", PAPER_MC_RETURN[(gid, step)], g)
    write_csv("mc_returns.csv", mc_rows, ["game", "step", "state", "return"])
    say("  Averages:")
    for s in STATE_ORDER:
        n = mc.count[s]
        avg = mc.value(s)
        say(f"    V({s}) = {mc.total[s]:+.6f} / {n} = {avg:+.6f}   (samples: {n})")
        compare("Monte Carlo", f"V({s})", "average", PAPER_MC_AVG[s], avg)
        compare("Monte Carlo", f"N({s})", "sample count", PAPER_MC_N[s], n)

    # ------------------------------------------------------------------ 3
    say("")
    say("=" * 72)
    say(f"3. TD(0), alpha = {ALPHA}, {TD_Q_PASSES} passes without resetting values")
    say("=" * 72)
    td = TD0(ALPHA, GAMMA)
    td_rows = []
    for p in range(1, TD_Q_PASSES + 1):
        say(f"  Pass {p}:")
        for i, t in enumerate(flat):
            s, _a, r, s2 = tup(t)
            u = td.update(s, r, s2)
            say(f"    G{t['game']} step {t['step']}  {s}->{s2}: old V({s}) = {u['old']:+.6f}, r = {r:+g}, "
                f"V({s2}) = {u['next_value']:+.6f}, target = {u['target']:+.6f}, new V({s}) = {u['new']:+.6f}")
            td_rows.append({"pass": p, "game": t["game"], "step": t["step"], "state": s,
                            "next_state": s2, **u})
            compare("TD(0)", f"V({s})", f"pass {p}, game {t['game']} step {t['step']}",
                    PAPER_TD_NEW[p][i], u["new"])
        say("    After the pass: " + ", ".join(f"{s} = {td.value(s):+.6f}" for s in STATE_ORDER))
    write_csv("td_updates.csv", td_rows, ["pass", "game", "step", "state", "next_state", "old",
                                          "reward", "next_value", "target", "new"])
    for s in STATE_ORDER:
        compare("TD(0)", f"V({s})", "final", PAPER_TD_FINAL[s], td.value(s))

    # ------------------------------------------------------------------ 4
    say("")
    say("=" * 72)
    say(f"4. Q-LEARNING, alpha = {ALPHA}, fresh zero table, {TD_Q_PASSES} passes")
    say("=" * 72)
    ql = QLearning(ALPHA, GAMMA)
    q_rows = []
    for p in range(1, TD_Q_PASSES + 1):
        say(f"  Pass {p}:")
        for i, t in enumerate(flat):
            s, a, r, s2 = tup(t)
            u = ql.update(s, a, r, s2)
            say(f"    G{t['game']} step {t['step']}  ({s},{ACTION_NAMES[a]}) -> {s2}: "
                f"old Q = {u['old']:+.6f}, r = {r:+g}, max over {{hit {u['q_next_hit']:+.6f}, "
                f"stick {u['q_next_stick']:+.6f}}} = {u['max_next']:+.6f}, target = {u['target']:+.6f}, "
                f"new Q = {u['new']:+.6f}")
            q_rows.append({"pass": p, "game": t["game"], "step": t["step"], "state": s,
                           "action": ACTION_NAMES[a], "next_state": s2, **u})
            compare("Q-learning", f"Q({s},{ACTION_NAMES[a]})",
                    f"pass {p}, game {t['game']} step {t['step']}", PAPER_Q_NEW[p][i], u["new"])
    write_csv("q_updates.csv", q_rows,
              ["pass", "game", "step", "state", "action", "next_state", "old", "reward",
               "q_next_stick", "q_next_hit", "max_next", "target", "new"])

    say("")
    say("Final Q-table and greedy actions:")
    final_rows = []
    for s in STATE_ORDER:
        greedy = ql.greedy_actions(s)
        label = "tie (hit = stick)" if len(greedy) == 2 else ACTION_NAMES[greedy[0]]
        tried = {a: ql.visits.get((s, a), 0) for a in ACTIONS}
        note = ", ".join(f"{ACTION_NAMES[a]} never tried" for a in ACTIONS if tried[a] == 0)
        say(f"  {s}: Q(hit) = {ql.q(s, HIT):+.6f}, Q(stick) = {ql.q(s, STICK):+.6f}  "
            f"-> greedy: {label}" + (f"   [{note}]" if note else ""))
        final_rows.append({"state": s, "Q_hit": ql.q(s, HIT), "Q_stick": ql.q(s, STICK),
                           "greedy": label, "untried": note,
                           "V_model_sweep2": result["values"][s], "V_monte_carlo": mc.value(s),
                           "V_td0": td.value(s)})
        for a in ACTIONS:
            compare("Q-learning", f"Q({s},{ACTION_NAMES[a]})", "final", PAPER_Q_FINAL[(s, a)], ql.q(s, a))
    write_csv("final_tables.csv", final_rows,
              ["state", "Q_hit", "Q_stick", "greedy", "untried", "V_model_sweep2",
               "V_monte_carlo", "V_td0"])

    say("")
    say("Final state-value tables of the three evaluation methods:")
    say("  state | model-based V2 | Monte Carlo | TD(0), 2 passes")
    for s in STATE_ORDER:
        say(f"    {s}   |    {result['values'][s]:+.6f}   |  {mc.value(s):+.6f}  |  {td.value(s):+.6f}")

    # ------------------------------------------------------------ comparison
    say("")
    say("=" * 72)
    say("PAPER vs PROGRAM")
    say("=" * 72)
    fields = ["method", "state_action", "sweep_pass_update", "paper_result", "program_result",
              "difference", "explanation"]
    write_csv("comparison.csv", COMPARISON, fields)
    with open(OUT_DIR / "comparison.md", "w", encoding="utf-8") as f:
        f.write("| Method | State / action | Sweep / pass / update | Paper result | Program result | "
                "Difference | Explanation |\n| --- | --- | --- | --- | --- | --- | --- |\n")
        for row in COMPARISON:
            f.write(f"| {row['method']} | {row['state_action']} | {row['sweep_pass_update']} | "
                    f"{row['paper_result']:.6f} | {row['program_result']:.6f} | "
                    f"{row['difference']:.1e} | {row['explanation']} |\n")
    for method in ["Model-based", "Monte Carlo", "TD(0)", "Q-learning"]:
        rows = [r for r in COMPARISON if r["method"] == method]
        worst = max(abs(r["difference"]) for r in rows)
        bad = [r for r in rows if abs(r["difference"]) >= MATCH_TOL]
        say(f"  {method:12s}: {len(rows) - len(bad)}/{len(rows)} entries match, "
            f"largest |difference| = {worst:.2e}")
    bad_all = [r for r in COMPARISON if abs(r["difference"]) >= MATCH_TOL]
    for r in bad_all:
        say(f"  MISMATCH: {r['method']} {r['state_action']} {r['sweep_pass_update']}: "
            f"paper {r['paper_result']} vs program {r['program_result']}")

    with open(OUT_DIR / "replay_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"\nFiles written to {OUT_DIR}")


if __name__ == "__main__":
    main()