"""The genetic algorithm: breed rules on training rows, pick the winner on validation rows.

Each generation:
1. Score every genome on the training rows (fitness = log-loss skill minus a small cost per
   active condition).
2. Score the generation's best genome on the validation rows. The best of these over all
   generations is the run's winner. Stop early once validation has not improved for PATIENCE
   generations: past that point the population is learning luck in the training rows.
3. Build the next generation: copy the ELITES best unchanged, then fill up with children of
   two tournament winners (uniform crossover at CROSSOVER_RATE, else a copy), each mutated.

Test rows are never seen here; the runner scores the winner on them once.
"""
import copy
import random

from .config import (CONDITION_PENALTY, CROSSOVER_RATE, ELITES, MAX_GENERATIONS, MUTATION_RATE,
                     PATIENCE, POPULATION, TOURNAMENT)
from .scoring import brier_skill, ece, log_loss_skill

SPLITS = ("train", "validation", "test")


def split_columns(samples, columns):
    """{split: {"y": [...], column: [...]}} from sample dicts with a "split" key."""
    data = {s: {"y": []} | {c: [] for c in columns} for s in SPLITS}
    for row in samples:
        part = data[row["split"]]
        part["y"].append(int(row["y"]))
        for c in columns:
            part[c].append(float(row[c]))
    return data


def fitness(space, genome, rows) -> float:
    ps = space.predict(genome, rows)
    return log_loss_skill(ps, rows["y"]) - CONDITION_PENALTY * len(space.active(genome))


def scores(space, genome, rows):
    """Log-loss skill (no penalty), Brier skill and ECE of a genome on some rows."""
    ps = space.predict(genome, rows)
    return {"skill": log_loss_skill(ps, rows["y"]), "brier_skill": brier_skill(ps, rows["y"]),
            "ece": ece(ps, rows["y"])}


def tournament(population, fits, rng, size: int = TOURNAMENT):
    picks = rng.sample(range(len(population)), size)
    return population[max(picks, key=lambda i: fits[i])]


def evolve(space, data, seed: int, population_size: int = POPULATION,
           max_generations: int = MAX_GENERATIONS, patience: int = PATIENCE):
    """Run one GA. Returns (winner genome, generations run, history of (train, validation) fitness)."""
    rng = random.Random(seed)
    population = [space.random_genome(rng) for _ in range(population_size)]
    best, best_val, stale, history = None, float("-inf"), 0, []
    for generation in range(max_generations):
        fits = [fitness(space, g, data["train"]) for g in population]
        order = sorted(range(population_size), key=lambda i: fits[i], reverse=True)
        champion = population[order[0]]
        val = fitness(space, champion, data["validation"])
        history.append((fits[order[0]], val))
        if val > best_val:
            best, best_val, stale = copy.deepcopy(champion), val, 0
        else:
            stale += 1
            if stale >= patience:
                break

        children = [copy.deepcopy(population[i]) for i in order[:ELITES]]
        while len(children) < population_size:
            a, b = tournament(population, fits, rng), tournament(population, fits, rng)
            child = space.crossover(a, b, rng) if rng.random() < CROSSOVER_RATE else copy.deepcopy(a)
            space.mutate(child, rng, MUTATION_RATE)
            children.append(child)
        population = children
    return best, len(history), history
