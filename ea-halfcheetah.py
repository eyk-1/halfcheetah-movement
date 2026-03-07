import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import random
import copy

# ─────────────────────────────────────────────
#  HYPERPARAMETERS
# ─────────────────────────────────────────────
K                = 5
POP_SIZE         = 20
NUM_GENERATIONS  = 30
MUTATION_RATE    = 0.2
MUTATION_STD     = 0.15
TRUNCATION_PCT   = 0.5
ELITE_COUNT      = 2

TORQUE_MIN   = -1.0
TORQUE_MAX   =  1.0
DURATION_MIN =  5
DURATION_MAX =  50

SEED_KEYFRAMES = [
    np.array([-0.10,  0.05, -0.08,  0.12, -0.06,  0.03, 25]),
    np.array([ 0.20, -0.15,  0.30, -0.10,  0.25, -0.05, 40]),
    np.array([ 0.80, -0.40,  0.60, -0.30,  0.50, -0.20, 15]),
    np.array([ 0.50, -0.20,  0.40, -0.15,  0.30, -0.10, 20]),
    np.array([ 0.10,  0.00, -0.10,  0.05, -0.05,  0.02, 30])
]


def random_chromosome():
    chromosome = []
    for _ in range(K):
        torques  = np.random.uniform(TORQUE_MIN, TORQUE_MAX, 6)
        duration = np.array([random.randint(DURATION_MIN, DURATION_MAX)])
        chromosome.append(np.concatenate([torques, duration]))
    return chromosome


def initialize_population():
    population = [copy.deepcopy(SEED_KEYFRAMES)]
    for _ in range(POP_SIZE - 1):
        population.append(random_chromosome())
    return population

# function from kf-halfcheetah.py
def evaluate(chromosome, env):
    observation, info = env.reset(seed=42)
    keyframe_index  = 0
    remaining_steps = int(chromosome[keyframe_index][-1])
    episode_reward  = 0.0
    while True:
        action = chromosome[keyframe_index][:-1]
        observation, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        remaining_steps -= 1
        if remaining_steps == 0:
            keyframe_index  = (keyframe_index + 1) % K
            remaining_steps = int(chromosome[keyframe_index][-1])
        if terminated or truncated:
            break
    return episode_reward


def evaluate_population(population, env):
    return [evaluate(chrom, env) for chrom in population]


# ── PARENT SELECTION ──────────────────────────

def binary_tournament_parent(population, fitnesses):
    i, j   = random.sample(range(len(population)), 2)
    winner = i if fitnesses[i] > fitnesses[j] else j
    return copy.deepcopy(population[winner])


def fitness_proportional_parent(population, fitnesses):
    shifted = np.array(fitnesses) - min(fitnesses) + 1e-6
    probs   = shifted / sum(shifted)
    idx     = np.random.choice(len(population), p=probs)
    return copy.deepcopy(population[idx])


def truncation_parent(population, fitnesses):
    cutoff  = max(1, int(len(population) * TRUNCATION_PCT))
    top_idx = np.argsort(fitnesses)[::-1][:cutoff]
    chosen  = random.choice(top_idx)
    return copy.deepcopy(population[chosen])


PARENT_STRATEGIES = {
    "binary_tournament":    binary_tournament_parent,
    "fitness_proportional": fitness_proportional_parent,
    "truncation":           truncation_parent,
}


# ── CROSSOVER ────────────────────────────────

def single_point_crossover(parent_a, parent_b):
    point = random.randint(1, K - 1)
    return copy.deepcopy(parent_a[:point]) + copy.deepcopy(parent_b[point:])


# ── MUTATION ─────────────────────────────────

def mutate(chromosome):
    mutated = copy.deepcopy(chromosome)
    for keyframe in mutated:
        for j in range(6):
            if random.random() < MUTATION_RATE:
                keyframe[j] += np.random.normal(0, MUTATION_STD)
                keyframe[j]  = np.clip(keyframe[j], TORQUE_MIN, TORQUE_MAX)
        if random.random() < MUTATION_RATE:
            keyframe[-1] += random.randint(-5, 5)
            keyframe[-1]  = np.clip(keyframe[-1], DURATION_MIN, DURATION_MAX)
    return mutated


# ── SURVIVOR SELECTION ───────────────────────

def binary_tournament_survival(population, fitnesses, offspring, offspring_fitnesses):
    combined         = population + offspring
    combined_fitness = fitnesses + offspring_fitnesses

    elite_idx  = np.argsort(combined_fitness)[::-1][:ELITE_COUNT]
    elites     = [copy.deepcopy(combined[i]) for i in elite_idx]
    elite_fits = [combined_fitness[i] for i in elite_idx]

    new_population = elites
    new_fitnesses  = elite_fits

    while len(new_population) < POP_SIZE:
        i, j   = random.sample(range(len(combined)), 2)
        winner = i if combined_fitness[i] > combined_fitness[j] else j
        new_population.append(copy.deepcopy(combined[winner]))
        new_fitnesses.append(combined_fitness[winner])

    return new_population, new_fitnesses


# ── MAIN EA LOOP ─────────────────────────────

def run_ea(parent_strategy="binary_tournament"):
    print(f"\n{'='*60}")
    print(f"  EA Run | Parent Selection : {parent_strategy}")
    print(f"          Survivor Selection: binary_tournament")
    print(f"{'='*60}")

    env           = gym.make("HalfCheetah-v5")
    select_parent = PARENT_STRATEGIES[parent_strategy]

    population = initialize_population()
    fitnesses  = evaluate_population(population, env)

    best_fitness    = max(fitnesses)
    best_chromosome = copy.deepcopy(population[np.argmax(fitnesses)])
    history         = [best_fitness]

    print(f"  Gen  0 | Best Fitness: {best_fitness:.2f}")

    for gen in range(1, NUM_GENERATIONS + 1):
        offspring           = []
        offspring_fitnesses = []

        while len(offspring) < POP_SIZE:
            parent_a = select_parent(population, fitnesses)
            parent_b = select_parent(population, fitnesses)
            child    = single_point_crossover(parent_a, parent_b)
            child    = mutate(child)
            fitness  = evaluate(child, env)
            offspring.append(child)
            offspring_fitnesses.append(fitness)

        population, fitnesses = binary_tournament_survival(
            population, fitnesses, offspring, offspring_fitnesses
        )

        gen_best = max(fitnesses)
        if gen_best > best_fitness:
            best_fitness    = gen_best
            best_chromosome = copy.deepcopy(population[np.argmax(fitnesses)])

        history.append(gen_best)
        print(f"  Gen {gen:2d} | Best Fitness: {gen_best:.2f} | All-time Best: {best_fitness:.2f}")

    env.close()
    return best_chromosome, best_fitness, history


# ── PLOT ─────────────────────────────────────

def plot_convergence(histories, labels):
    plt.figure(figsize=(10, 6))
    for history, label in zip(histories, labels):
        plt.plot(history, marker='o', markersize=3, label=label)
    plt.xlabel("Generation")
    plt.ylabel("Best Episode Reward (Fitness)")
    plt.title("EA Convergence - HalfCheetah Keyframe Optimization")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("convergence_plot.png", dpi=150)
    plt.show()
    print("Convergence plot saved as convergence_plot.png")


# ── SAVE KEYFRAMES ───────────────────────────

def save_best_keyframes(chromosome, filename="best_keyframes.txt"):
    with open(filename, "w") as f:
        f.write(f"{K}\n")
        for keyframe in chromosome:
            values = ", ".join(f"{v:.4f}" for v in keyframe)
            f.write(values + "\n")
    print(f"Best keyframes saved to {filename}")


# ── VISUALIZE ────────────────────────────────

def visualize_best(chromosome):
    print("\nVisualizing best chromosome...")
    env = gym.make("HalfCheetah-v5", render_mode="human")
    observation, info = env.reset(seed=42)
    keyframe_index  = 0
    remaining_steps = int(chromosome[keyframe_index][-1])
    episode_reward  = 0.0
    while True:
        action = chromosome[keyframe_index][:-1]
        observation, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        env.render()
        remaining_steps -= 1
        if remaining_steps == 0:
            keyframe_index  = (keyframe_index + 1) % K
            remaining_steps = int(chromosome[keyframe_index][-1])
        if terminated or truncated:
            break
    print(f"Visualization episode reward: {episode_reward:.2f}")
    env.close()


# ── MAIN ─────────────────────────────────────

if __name__ == "__main__":

    experiments = [
        "binary_tournament",
        "fitness_proportional",
        "truncation",
    ]

    all_histories           = []
    all_labels              = []
    results                 = []
    overall_best_fitness    = float("-inf")
    overall_best_chromosome = None

    for parent_strat in experiments:
        best_chrom, best_fit, history = run_ea(parent_strategy=parent_strat)
        label = f"Parent: {parent_strat}"
        all_histories.append(history)
        all_labels.append(label)
        results.append((parent_strat, best_fit))
        if best_fit > overall_best_fitness:
            overall_best_fitness    = best_fit
            overall_best_chromosome = best_chrom

    print("\n" + "="*60)
    print("  FINAL RESULTS COMPARISON")
    print("  Survivor Selection: Binary Tournament (all experiments)")
    print("="*60)
    for strat, fit in results:
        print(f"  Parent Selection : {strat}")
        print(f"  Best Reward      : {fit:.2f}\n")

    plot_convergence(all_histories, all_labels)
    save_best_keyframes(overall_best_chromosome, "best_keyframes.txt")
    print(f"\nOverall best reward: {overall_best_fitness:.2f}")
    visualize_best(overall_best_chromosome)