"""Learning algorithms for HW7 (Blackjack), written from scratch.

Only the Python standard library is used. The same classes are used for the
fixed-history paper replay (Part C) and for the simulated games (Part D).

Conventions
-----------
* States are hashable labels (a letter such as "A" in the paper replay, a tuple
  (player_sum, dealer_showing, usable_ace) in the simulations).
* Terminal marker: the string END. It is not a playable state and its
  continuation value is always 0.
* Actions follow Gymnasium: 0 = stick, 1 = hit.
"""

END = "END"
STICK, HIT = 0, 1
ACTIONS = (STICK, HIT)
ACTION_NAMES = {STICK: "stick", HIT: "hit"}
TIE_TOL = 1e-12


def fixed_policy_action(player_sum):
    """Baseline policy of the assignment: hit below 20, stick at 20 or 21."""
    return HIT if player_sum < 20 else STICK


# --------------------------------------------------------------------------
# 1. Model-based learning
# --------------------------------------------------------------------------
class ModelBased:
    """Count transitions, estimate T and R, then evaluate a fixed policy."""

    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.n_sa = {}      # (s, a)      -> how many times the pair was tried
        self.n_sas = {}     # (s, a, s2)  -> how many times it led to s2
        self.r_sum = {}     # (s, a, s2)  -> sum of rewards seen on that triple
        self.succ = {}      # (s, a)      -> set of observed next states

    def observe(self, s, a, r, s2):
        self.n_sa[(s, a)] = self.n_sa.get((s, a), 0) + 1
        key = (s, a, s2)
        self.n_sas[key] = self.n_sas.get(key, 0) + 1
        self.r_sum[key] = self.r_sum.get(key, 0.0) + r
        self.succ.setdefault((s, a), set()).add(s2)

    def successors(self, s, a):
        """Observed next states of (s, a) in a deterministic order."""
        return sorted(self.succ.get((s, a), ()), key=str)

    def prob(self, s, a, s2):
        return self.n_sas[(s, a, s2)] / self.n_sa[(s, a)]

    def mean_reward(self, s, a, s2):
        return self.r_sum[(s, a, s2)] / self.n_sas[(s, a, s2)]

    def evaluate(self, policy, sweeps=None, tol=1e-6, max_sweeps=10000):
        """Synchronous policy evaluation on the learned model, V0 = 0.

        policy: dict state -> action. Every sweep uses only the previous sweep.
        sweeps: if given, run exactly that many sweeps (paper replay).
                If None, stop when the largest change is below tol or after
                max_sweeps (simulations) and report whether it converged.

        Gaps are not filled in:
          * missing  - the policy action of the state was never observed, so
                       the model says nothing about it (value reported as None);
          * affected - the state has data, but its value uses a successor that
                       is missing (or affected); treat it with caution.
        """
        states = list(policy)
        missing = {s for s in states if self.n_sa.get((s, policy[s]), 0) == 0}

        # Observed (next state, probability, mean reward) triples per state.
        plan = {}
        for s in states:
            if s in missing:
                continue
            a = policy[s]
            plan[s] = [(s2, self.prob(s, a, s2), self.mean_reward(s, a, s2))
                       for s2 in self.successors(s, a)]

        affected = set()
        changed = True
        while changed:
            changed = False
            for s in states:
                if s in missing or s in affected:
                    continue
                for s2, _p, _r in plan[s]:
                    if s2 != END and (s2 not in policy or s2 in missing or s2 in affected):
                        affected.add(s)
                        changed = True
                        break

        values = {s: 0.0 for s in states}
        history = []
        limit = sweeps if sweeps is not None else max_sweeps
        converged = None if sweeps is not None else False
        done = 0
        while done < limit:
            new_values = {}
            for s in states:
                if s in missing:
                    new_values[s] = 0.0   # placeholder only, reported as None
                    continue
                total = 0.0
                for s2, p, rbar in plan[s]:
                    nxt = 0.0 if s2 == END else values.get(s2, 0.0)
                    total += p * (rbar + self.gamma * nxt)
                new_values[s] = total
            delta = max((abs(new_values[s] - values[s]) for s in states), default=0.0)
            values = new_values
            done += 1
            history.append(dict(values))
            if sweeps is None and delta < tol:
                converged = True
                break

        reported = {s: (None if s in missing else values[s]) for s in states}
        return {"values": reported, "history": history, "sweeps": done,
                "converged": converged, "missing": missing, "affected": affected}


# --------------------------------------------------------------------------
# 2. Direct evaluation (every-visit Monte Carlo)
# --------------------------------------------------------------------------
class MonteCarlo:
    """Average the return from every visit of a state until the game ends."""

    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.total = {}
        self.count = {}

    def process_episode(self, transitions):
        """transitions: list of (s, a, r, s2) of ONE finished game, in order.

        Returns [(step_number, state, return)] for every nonterminal visit.
        """
        g = 0.0
        records = []
        for i in range(len(transitions) - 1, -1, -1):
            s, _a, r, _s2 = transitions[i]
            g = r + self.gamma * g
            self.total[s] = self.total.get(s, 0.0) + g
            self.count[s] = self.count.get(s, 0) + 1
            records.append((i + 1, s, g))
        records.reverse()
        return records

    def value(self, s):
        n = self.count.get(s, 0)
        return self.total[s] / n if n else None


# --------------------------------------------------------------------------
# 3. TD(0)
# --------------------------------------------------------------------------
class TD0:
    """V(s) <- V(s) + alpha * (r + gamma * V(s') - V(s)), V(END) = 0."""

    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.V = {}
        self.visits = {}

    def value(self, s):
        return self.V.get(s, 0.0)

    def update(self, s, r, s2):
        old = self.value(s)
        next_value = 0.0 if s2 == END else self.value(s2)
        target = r + self.gamma * next_value
        new = old + self.alpha * (target - old)
        self.V[s] = new
        self.visits[s] = self.visits.get(s, 0) + 1
        return {"old": old, "reward": r, "next_value": next_value,
                "target": target, "new": new}


# --------------------------------------------------------------------------
# 4. Q-learning
# --------------------------------------------------------------------------
class QLearning:
    """Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a)).

    The maximum is taken over BOTH actions, including ones never tried
    (their value is the initial 0). Terminal continuation is 0.
    """

    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.Q = {}
        self.visits = {}

    def q(self, s, a):
        return self.Q.get((s, a), 0.0)

    def greedy_actions(self, s):
        """All actions whose Q is (numerically) maximal; length 2 means a tie."""
        values = {a: self.q(s, a) for a in ACTIONS}
        best = max(values.values())
        return [a for a in ACTIONS if best - values[a] <= TIE_TOL]

    def update(self, s, a, r, s2):
        old = self.q(s, a)
        if s2 == END:
            q_next = {STICK: 0.0, HIT: 0.0}
            max_next = 0.0
        else:
            q_next = {b: self.q(s2, b) for b in ACTIONS}
            max_next = max(q_next.values())
        target = r + self.gamma * max_next
        new = old + self.alpha * (target - old)
        self.Q[(s, a)] = new
        self.visits[(s, a)] = self.visits.get((s, a), 0) + 1
        return {"old": old, "reward": r, "q_next_stick": q_next[STICK],
                "q_next_hit": q_next[HIT], "max_next": max_next,
                "target": target, "new": new}