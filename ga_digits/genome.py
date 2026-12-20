"""Genomes: the rules the genetic algorithm evolves.

A rule says: IF condition THEN p(no 0 in next batch) = p_true ELSE p_false.

- Experiment A: one condition per genome.
- Experiment B: three condition slots, each switched on or off, joined by AND or OR.
  If every switch goes off, one is turned back on at random.

A condition is [switch, feature, parameter, operator, threshold]:
- feature: which feature from the menu (for example gap_last0).
- parameter: the feature's setting, used only when it has one (k = 1 to 4 batches for
  zero_rate, speed alpha for ema_zero). Stored as a number in [0, 1) that picks one setting,
  so changing the feature never leaves an invalid parameter.
- operator: <= or >=.
- threshold: stored as a number in [0, 1] mapped onto the feature's range on the training
  rows (1st to 99th percentile), so it stays sensible whichever feature is picked.
"""
import copy
import re

from .scoring import P_MAX, P_MIN

SLOTS = {"A": 1, "B": 3}
MUTATION_STEP = 0.1  # spread of the nudge given to a mutated number gene


def feature_menu(columns):
    """Group sample columns into features: [(feature, [column per parameter setting])]."""
    groups = {}
    for column in columns:
        match = re.fullmatch(r"(zero_rate)_k\d+|(ema_zero)_a\d+", column)
        name = (match.group(1) or match.group(2)) if match else column
        groups.setdefault(name, []).append(column)
    return list(groups.items())


def percentile(sorted_values, q: float) -> float:
    """Value at quantile q of an already sorted list (nearest rank)."""
    return sorted_values[round(q * (len(sorted_values) - 1))]


def threshold_ranges(train_columns, low: float = 0.01, high: float = 0.99):
    """{column: (1st percentile, 99th percentile)} on the training rows."""
    ranges = {}
    for column, values in train_columns.items():
        ordered = sorted(values)
        ranges[column] = (percentile(ordered, low), percentile(ordered, high))
    return ranges


class Space:
    """Everything needed to build, read and change genomes for one experiment."""

    def __init__(self, menu, ranges, experiment: str):
        self.menu = menu
        self.ranges = ranges
        self.experiment = experiment
        self.slots = SLOTS[experiment]

    # building
    def random_condition(self, rng):
        return {"on": True, "feature": rng.randrange(len(self.menu)), "param": rng.random(),
                "op": rng.choice(("<=", ">=")), "thr": rng.random()}

    def random_genome(self, rng):
        conditions = [self.random_condition(rng) for _ in range(self.slots)]
        if self.slots > 1:
            for c in conditions:
                c["on"] = rng.random() < 0.5
        genome = {"conditions": conditions, "combine": rng.choice(("AND", "OR")),
                  "p_true": rng.uniform(P_MIN, P_MAX), "p_false": rng.uniform(P_MIN, P_MAX)}
        self.repair(genome, rng)
        return genome

    def repair(self, genome, rng):
        """Experiment A always has its one condition on; B gets one back on if all are off."""
        conditions = genome["conditions"]
        if self.slots == 1:
            conditions[0]["on"] = True
        elif not any(c["on"] for c in conditions):
            rng.choice(conditions)["on"] = True

    # reading
    def column(self, condition) -> str:
        columns = self.menu[condition["feature"]][1]
        return columns[min(int(condition["param"] * len(columns)), len(columns) - 1)]

    def threshold(self, condition) -> float:
        lo, hi = self.ranges[self.column(condition)]
        return lo + condition["thr"] * (hi - lo)

    def active(self, genome):
        return [c for c in genome["conditions"] if c["on"]]

    def predict(self, genome, rows):
        """p(y = 1) for each row; rows maps column name to a list of values."""
        checks = []
        for c in self.active(genome):
            values, thr = rows[self.column(c)], self.threshold(c)
            checks.append([v <= thr for v in values] if c["op"] == "<=" else [v >= thr for v in values])
        join = all if genome["combine"] == "AND" else any
        p_true, p_false = genome["p_true"], genome["p_false"]
        return [p_true if join(hold) else p_false for hold in zip(*checks)]

    def describe(self, genome) -> str:
        """The rule in words, e.g. IF gap_last0 >= 12 THEN p(no 0) = 0.31 ELSE 0.19."""
        parts = [f"{self.column(c)} {c['op']} {self.threshold(c):.4g}" for c in self.active(genome)]
        condition = f" {genome['combine']} ".join(parts)
        if len(parts) > 1:
            condition = f"({condition})"
        return f"IF {condition} THEN p(no 0) = {genome['p_true']:.3f} ELSE {genome['p_false']:.3f}"

    def features(self, genome):
        return [self.column(c) for c in self.active(genome)]

    # breeding
    def crossover(self, a, b, rng):
        """Uniform crossover: each gene comes from either parent with equal chance."""
        child = {key: copy.deepcopy(rng.choice((a, b))[key]) for key in ("combine", "p_true", "p_false")}
        child["conditions"] = [{key: rng.choice((ca, cb))[key] for key in ca}
                               for ca, cb in zip(a["conditions"], b["conditions"])]
        return child

    def mutate(self, genome, rng, rate: float):
        """Each gene changes with chance `rate`. Numbers are nudged, choices are redrawn."""
        def nudge(x, lo, hi):
            return min(max(x + rng.gauss(0, MUTATION_STEP), lo), hi)

        for c in genome["conditions"]:
            if self.slots > 1 and rng.random() < rate:
                c["on"] = not c["on"]
            if rng.random() < rate:
                c["feature"] = rng.randrange(len(self.menu))
            if rng.random() < rate:
                c["param"] = rng.random()
            if rng.random() < rate:
                c["op"] = "<=" if c["op"] == ">=" else ">="
            if rng.random() < rate:
                c["thr"] = nudge(c["thr"], 0.0, 1.0)
        if self.slots > 1 and rng.random() < rate:
            genome["combine"] = "OR" if genome["combine"] == "AND" else "AND"
        for key in ("p_true", "p_false"):
            if rng.random() < rate:
                genome[key] = nudge(genome[key], P_MIN, P_MAX)
        self.repair(genome, rng)
