

import time
import math
import random
from copy import deepcopy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_cities(csv_path='algeria_20_cities_xy.csv'):
    df = pd.read_csv(csv_path)
    if 'x_km' not in df.columns or 'y_km' not in df.columns:
        raise ValueError("CSV must have 'x_km' and 'y_km' columns")
    names = df['city'].tolist()
    coords = df[['x_km', 'y_km']].values.astype(float)
    return names, coords


def distance_matrix(coords: np.ndarray) -> np.ndarray:
    n = len(coords)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(coords[i] - coords[j])
            D[i, j] = d
            D[j, i] = d
    return D


def route_length(route: list, D: np.ndarray) -> float:
    n = len(route)
    total = 0.0
    for k in range(n):
        a = route[k]
        b = route[(k + 1) % n]
        total += D[a, b]
    return total


def plot_route(coords, route, city_names=None, title='TSP route'):
    xs = coords[:, 0]
    ys = coords[:, 1]
    plt.figure(figsize=(8, 6))
    plt.scatter(xs, ys)
    if city_names:
        for i, name in enumerate(city_names):
            plt.annotate(name, (xs[i], ys[i]), fontsize=8)
    loop = route + [route[0]]
    pts = coords[loop]
    plt.plot(pts[:, 0], pts[:, 1], marker='o')
    plt.xlabel('x (km)')
    plt.ylabel('y (km)')
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def two_opt_swap(route: list, i: int, k: int) -> list:
    """Reverse the segment route[i:k+1]."""
    new_route = route[:i] + route[i:k + 1][::-1] + route[k + 1:]
    return new_route


def random_route(n: int, start=0) -> list:
    """Create a random route that starts with `start` city index."""
    others = [i for i in range(n) if i != start]
    random.shuffle(others)
    return [start] + others




def random_search(D, iterations=2000, start=0):
    n = D.shape[0]
    best = None
    best_len = float('inf')
    for _ in range(iterations):
        r = random_route(n, start=start)
        L = route_length(r, D)
        if L < best_len:
            best_len = L
            best = r
    return best, best_len


def local_search_2opt(route, D, max_iter=1000):
    route = route[:]  # copy
    best_len = route_length(route, D)
    n = len(route)
    it = 0
    improved = True
    while improved and it < max_iter:
        improved = False
        it += 1
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                cand = two_opt_swap(route, i, k)
                L = route_length(cand, D)
                if L + 1e-9 < best_len:
                    route = cand
                    best_len = L
                    improved = True
                    break
            if improved:
                break
    return route, best_len


def hill_climbing(D, restarts=10):
    n = D.shape[0]
    best = None
    best_len = float('inf')
    for _ in range(restarts):
        start_route = random_route(n, start=0)
        r, L = local_search_2opt(start_route, D)
        if L < best_len:
            best_len = L
            best = r
    return best, best_len


def simulated_annealing(D, init_route=None, T0=1000.0, alpha=0.99, iter_per_temp=100):
    n = D.shape[0]
    if init_route is None:
        route = random_route(n)
    else:
        route = init_route[:]
    best = route[:]
    best_len = route_length(route, D)
    T = T0
    while T > 1e-3:
        for _ in range(iter_per_temp):
            i = random.randint(1, n - 2)
            k = random.randint(i + 1, n - 1)
            newr = two_opt_swap(route, i, k)
            L_old = route_length(route, D)
            L_new = route_length(newr, D)
            delta = L_new - L_old
            if delta < 0 or random.random() < math.exp(-delta / T):
                route = newr
                if L_new < best_len:
                    best_len = L_new
                    best = newr[:]
        T *= alpha
    return best, best_len


def tabu_search(D, initial=None, tabu_size=40, iterations=300):
    n = D.shape[0]
    if initial is None:
        route = random_route(n)
    else:
        route = initial[:]
    best = route[:]
    best_len = route_length(route, D)

    tabu = []
    for it in range(iterations):
        neighborhood = []
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                newr = two_opt_swap(route, i, k)
                move = (i, k)
                L = route_length(newr, D)
                neighborhood.append((L, newr, move))
        neighborhood.sort(key=lambda x: x[0])
        chosen = None
        for L, newr, move in neighborhood:
            if move not in tabu or L < best_len:  # aspiration
                chosen = (L, newr, move)
                break
        if chosen is None:
            chosen = neighborhood[0]
        L, route, move = chosen
        tabu.append(move)
        if len(tabu) > tabu_size:
            tabu.pop(0)
        if L < best_len:
            best_len = L
            best = route[:]
    return best, best_len


# Genetic: roulette-selection genetic algorithm (order crossover + swap mutation)

def initial_population(D, pop_size):
    n = D.shape[0]
    population = []
    somme_fitness = 0.0
    others = list(range(1, n))
    for _ in range(pop_size):
        route = others.copy()
        random.shuffle(route)
        route = [0] + route
        fitness = 1.0 / (route_length(route, D) + 1.0)
        population.append((route, fitness))
        somme_fitness += fitness
    return population, somme_fitness


def roulette_selection(population, somme_fitness):
    r = random.random()
    s = 0.0  #cumulative probability.
    for route, fit in population:
        p = fit / somme_fitness
        s += p
        if s >= r:
            return route
    

def cross_over(parent1, parent2):
    
    size = len(parent1)
    child = [parent1[0]] + [None] * (size - 1)
    a, b = sorted(random.sample(range(1, size), 2))
    # copy slice from parent1
    child[a:b + 1] = parent1[a:b + 1]
    # fill remaining from parent2 preserving order
    p2_index = 1
    for i in range(1, size):
        if child[i] is None:
            while parent2[p2_index] in child:
                p2_index += 1
            child[i] = parent2[p2_index]
    return child


def mutate(route, mutation_rate=0.05):
    new_route = route.copy()
    if random.random() < mutation_rate:
        i, j = random.sample(range(1, len(route)), 2)
        new_route[i], new_route[j] = new_route[j], new_route[i]
    return new_route


def genetic_search(D, generations=150, population_size=50, mutation_rate=0.05):
    """Genetic algorithm using roulette selection, order crossover and swap mutation.
    Returns best_route, best_length.
    """
    population, somme_fitness = initial_population(D, population_size)

    for _ in range(generations):
        # selection
        selection = []
        for _ in range(len(population)):
            sel = roulette_selection(population, somme_fitness)
            selection.append(sel)

        # crossover + mutation
        new_population = []
        for i in range(0, len(selection) - 1, 2):
            p1 = selection[i]
            p2 = selection[i + 1]
            c1 = cross_over(p1, p2)
            c1 = mutate(c1, mutation_rate)
            c2 = cross_over(p2, p1)
            c2 = mutate(c2, mutation_rate)
            new_population.append(c1)
            new_population.append(c2)

        # build new population with fitness
        population = []
        somme_fitness = 0.0
        for r in new_population:
            fit = 1.0 / (route_length(r, D) + 1.0)
            population.append((r, fit))
            somme_fitness += fit

        # fallback if new_population empty
        if not population:
            population, somme_fitness = initial_population(D, population_size)

    best_route = min(population, key=lambda x: route_length(x[0], D))[0]
    best_len = route_length(best_route, D)
    return best_route, best_len


    for gen in range(generations):
        pop.sort(key=lambda r: route_length(r, D))
        new_pop = pop[: max(1, pop_size // 10)]  # keep top 10%
        while len(new_pop) < pop_size:
            p1, p2 = random.sample(pop[: pop_size // 2], 2)
            child = order_crossover(p1, p2)
            child = mutate_swap(child, mutation_rate)
            new_pop.append(child)
        pop = new_pop

    pop.sort(key=lambda r: route_length(r, D))
    return pop[0], route_length(pop[0], D)


# main

def main(csv_path='algeria_20_cities_xy.csv'):
    print('Loading cities...')
    names, coords = load_cities(csv_path)
    n = len(names)
    print(f'{n} cities loaded.')
    D = distance_matrix(coords)

    # make a fixed start city if possible (Alger / Algiers)
    start_idx = 0
    for candidate in ('Alger', 'Algiers'):
        if candidate in names:
            start_idx = names.index(candidate)
            break

    # If start is not 0, rotate arrays so the start city is index 0
    if start_idx != 0:
        names = [names[start_idx]] + names[:start_idx] + names[start_idx + 1:]
        coords = np.vstack([coords[start_idx], coords[:start_idx], coords[start_idx + 1:]])
        D = distance_matrix(coords)

    # Run methods
    t0 = time.time()
    rnd_route, rnd_len = random_search(D, iterations=2000, start=0)
    print('Random search:', round(rnd_len, 2))

    ls_route, ls_len = local_search_2opt(rnd_route, D)
    print('Local 2-opt:', round(ls_len, 2))

    hc_route, hc_len = hill_climbing(D, restarts=20)
    print('Hill climbing:', round(hc_len, 2))

    sa_route, sa_len = simulated_annealing(D, init_route=ls_route, T0=1000.0, alpha=0.995, iter_per_temp=200)
    print('Simulated annealing:', round(sa_len, 2))

    tab_route, tab_len = tabu_search(D, initial=sa_route, tabu_size=50, iterations=400)
    print('Tabu search:', round(tab_len, 2))

    ga_route, ga_len = genetic_search(D, generations=200, population_size=80, mutation_rate=0.06)
    print('Genetic algorithm:', round(ga_len, 2))

    results = [
        ('Random', rnd_len, rnd_route),
        ('Local', ls_len, ls_route),
        ('Hill', hc_len, hc_route),
        ('SA', sa_len, sa_route),
        ('Tabu', tab_len, tab_route),
        ('GA', ga_len, ga_route),
    ]
    results.sort(key=lambda x: x[1])
    best_name, best_len, best_route = results[0]
    print('\nBest overall:', best_name, round(best_len, 2))

    # map route indices to city names and print
    ordered = [names[i] for i in best_route]
    print('\nRoute:')
    for i, c in enumerate(ordered, 1):
        print(f'{i:2d}. {c}')

    plot_route(coords, best_route, city_names=names, title=f'Best: {best_name} len={best_len:.2f}')


if __name__ == '__main__':
    main()
