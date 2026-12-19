"""Offline finite checks for the forgetting and streaming bounds (standard library only)."""

import argparse
import cmath
import itertools
import math
import operator
import random
import sys
import time
from fractions import Fraction


CLOSE_TOL = 2e-10
PSD_RTOL = 1e-12
COMMUTATOR_RTOL = 1e-12


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def paired(first, second):
    require(len(first) == len(second), "length mismatch")
    return zip(first, second)


def shape(matrix):
    require(matrix and all(len(row) == len(matrix[0]) for row in matrix), "empty or ragged matrix")
    return len(matrix), len(matrix[0])


def close(actual, expected, message, tol=CLOSE_TOL):
    sequence = isinstance(actual, (list, tuple))
    require(sequence == isinstance(expected, (list, tuple)), message)
    if sequence:
        for first, second in paired(actual, expected):
            close(first, second, message, tol)
    else:
        if not abs(actual - expected) <= tol * (1 + abs(expected)):
            raise ArithmeticError(f"{message}: {actual} vs {expected}, tolerance {tol:g}*(1+|expected|)")


def dot(first, second):
    require(len(first) == len(second), "dot product length mismatch")
    return sum(map(operator.mul, first, second))


def norm_sq(vector):
    return dot(vector, vector)


def scaled(vector, factor):
    return [factor * value for value in vector]


def shift(vector, direction, factor=1):
    return [value + factor * delta for value, delta in paired(vector, direction)]


def unit(vector):
    return scaled(vector, 1 / math.sqrt(norm_sq(vector)))


def normal(rng, dim):
    return [rng.gauss(0, 1) for _ in range(dim)]


def diagonal(entries):
    return [[value if row == col else 0 for col in range(len(entries))]
            for row, value in enumerate(entries)]


def identity(dim):
    return diagonal([1] * dim)


def transpose(matrix):
    shape(matrix)
    return list(zip(*matrix))


def outer(first, second):
    return [scaled(second, value) for value in first]


def scale(matrix, factor):
    return [scaled(row, factor) for row in matrix]


def combine(first, second, factor=1):
    require(shape(first) == shape(second), "matrix sum shape mismatch")
    return [shift(row, other, factor) for row, other in zip(first, second)]


def matvec(matrix, vector):
    return [dot(row, vector) for row in matrix]


def multiply(first, second):
    require(shape(first)[1] == len(second), "matrix product shape mismatch")
    columns = transpose(second)
    return [[dot(row, column) for column in columns] for row in first]


def product(steps):
    result = identity(len(steps[0]))
    for step in steps:
        result = multiply(step, result)
    return result


def power(matrix, exponent):
    result = identity(len(matrix))
    while exponent:
        if exponent % 2:
            result = multiply(matrix, result)
        exponent //= 2
        if exponent:
            matrix = multiply(matrix, matrix)
    return result


def mean(matrices):
    require(matrices, "empty matrix average")
    dimensions = shape(matrices[0])
    require(all(shape(matrix) == dimensions for matrix in matrices), "matrix average shape mismatch")
    return [[sum(column) / len(matrices) for column in zip(*rows)]
            for rows in zip(*matrices)]


def pullback(matrix, transform):
    return multiply(transpose(transform), multiply(matrix, transform))


def gram(matrix):
    return multiply(transpose(matrix), matrix)


def residual(vector, frame):
    for _ in range(2):
        for basis in frame:
            vector = shift(vector, basis, -dot(vector, basis))
    return vector


def orthonormal(vectors):
    frame = []
    for vector in vectors:
        frame.append(unit(residual(vector, frame)))
    return frame


def eliminate(matrix, right):
    dim = len(matrix)
    require(shape(matrix) == (dim, dim) and shape(right)[0] == dim, "linear system shape mismatch")
    rows = [list(row) + list(extra) for row, extra in zip(matrix, right)]
    determinant = 1
    for col in range(dim):
        pivot = max(range(col, dim), key=lambda index: abs(rows[index][col]))
        if pivot != col:
            rows[col], rows[pivot] = rows[pivot], rows[col]
            determinant = -determinant
        value = rows[col][col]
        if value == 0:
            return 0, []
        determinant *= value
        rows[col] = scaled(rows[col], 1 / value)
        for index in range(dim):
            if index != col:
                rows[index] = shift(rows[index], rows[col], -rows[index][col])
    return determinant, [row[dim:] for row in rows]


def det(matrix):
    return eliminate(matrix, [[] for _ in matrix])[0]


def solve(matrix, right):
    determinant, solution = eliminate(matrix, right)
    require(determinant != 0, "singular system")
    return solution


def solve_vector(matrix, right):
    return [row[0] for row in solve(matrix, [[value] for value in right])]


def positive_definite(matrix, offset=0):
    """Strict floating Cholesky test for bisection and approximate comparisons only."""
    require(shape(matrix)[1] == len(matrix), "expected a square matrix")
    lower = []
    for index, row in enumerate(matrix):
        current = []
        for col, earlier in enumerate(lower):
            entry = (row[col] + matrix[col][index]) / 2
            current.append((entry - dot(current, earlier[:-1])) / earlier[-1])
        pivot = row[index] + offset - norm_sq(current)
        if not pivot > 0:
            return False
        current.append(math.sqrt(pivot))
        lower.append(current)
    return True


def dominated(smaller, bigger, message):
    difference = combine(bigger, smaller, -1)
    require(len(difference) == len(difference[0]), "expected square forms")
    size = max(sum(map(abs, row)) for matrix in (smaller, bigger) for row in matrix)
    slack = PSD_RTOL * size
    require(size == 0 or positive_definite(difference, slack), f"{message}: PSD slack {slack:g}")


def largest_eigenvalue(matrix):
    upper = max(sum(map(abs, row)) for row in matrix)
    lower = -upper
    negative = scale(matrix, -1)
    for _ in range(32):
        mid = (lower + upper) / 2
        if positive_definite(negative, mid):
            upper = mid
        else:
            lower = mid
    return (lower + upper) / 2


def exact_deletion():
    eye = identity(3)
    normals = [(1, 2, -1), (2, -1, 3), (0, 1, 1), (3, 1, -2)]
    steps = [combine(eye, outer(row, row), Fraction(-1, norm_sq(row))) for row in normals]
    start = [1, -3, 2]
    last_drop = deletion = 0
    mutation_detected = False
    for order in itertools.permutations(steps):
        forward = [start]
        for step in order:
            forward.append(matvec(step, forward[-1]))
        end = forward[-1]
        loss = norm_sq(start) - norm_sq(end)
        last_drop += norm_sq(forward[-2]) - norm_sq(end)
        reverse = end
        for step in reversed(order):
            reverse = matvec(step, reverse)
        require(loss - norm_sq(end) + norm_sq(reverse) == norm_sq(shift(start, reverse, -1)),
                "reverse defect identity")
        charge = cross = order_deletion = 0
        for slot in range(len(order)):
            omitted = start
            for index, step in enumerate(order):
                if index != slot:
                    omitted = matvec(step, omitted)
            change = shift(omitted, end, -1)
            propagated = shift(forward[slot], forward[slot + 1], -1)
            for step in order[slot + 1:]:
                propagated = matvec(step, propagated)
            require(propagated == change, "suffix propagation")
            charge += norm_sq(change)
            cross += dot(end, change)
            order_deletion += norm_sq(omitted) - norm_sq(end)
        deletion += order_deletion
        require(order_deletion == charge + 2 * cross, "signed deletion identity")
        require(charge <= loss and abs(cross) <= loss, "exact deletion budget")
        mutation_detected |= order_deletion != charge - 2 * cross
    require(deletion == len(steps) * last_drop, "exchangeability")
    require(mutation_detected and deletion != 0, "vacuous deletion test")
    print("exact deletion and reversal: 24 orders OK")


def shuffle_checks():
    rng = random.Random(4807)
    dim = 5
    eye = identity(dim)
    worst = 0.0
    for trial in range(16):
        count = 4 + trial % 2
        common = [normal(rng, dim) for _ in range(2)]
        steps = []
        for _ in range(count):
            frame = orthonormal(shift(row, normal(rng, dim), 0.2 ** (trial % 4))
                                for row in common)
            step = eye
            for row in frame:
                rate = rng.random() if trial % 3 == 0 else 1
                step = combine(step, outer(row, row), -rate)
            steps.append(step)
        energy = combine(scale(eye, count), mean(steps), -count)
        orders = list(itertools.permutations(steps))
        products = [product(order) for order in orders]

        def backward(matrix):
            return mean([pullback(matrix, transform) for transform in products])

        average = mean(products)
        close(average, transpose(average), "order reversal")
        defect = combine(eye, backward(eye), -1)
        displacement = combine(eye, average, -1)
        regularized = solve(combine(eye, energy), energy)
        dominated(regularized, scale(defect, 14), "regularized energy")
        dominated(displacement, scale(regularized, 4), "mean displacement vs energy")
        dominated(displacement, scale(defect, 56), "mean displacement vs defect")
        dominated(backward(energy), scale(defect, 8), "last epoch risk")
        for length in range(1, count):
            prefixes = [product(order[:length]) for order in orders]
            after = mean([pullback(energy, prefix) for prefix in prefixes])
            seen = mean([pullback(scale(combine(eye, mean(order[:length]), -1), length), prefix)
                         for order, prefix in paired(orders, prefixes)])
            spent = combine(eye, mean([gram(prefix) for prefix in prefixes]), -1)
            dominated(seen, scale(spent, 8), "prefix seen loss")
            dominated(after, scale(energy, 32), "prefix population loss")
        current = energy
        for epoch in range(1, 41):
            current = backward(current)
            worst = max(worst, epoch * largest_eigenvalue(current))
            dominated(scale(current, epoch), scale(eye, 1784), "independent epochs")
        cycle = products[0]
        for epoch in (1, 2, 12, 100):
            terminal = pullback(energy, power(cycle, epoch))
            dominated(scale(terminal, epoch), scale(eye, 2 * count ** 3), "cyclic bound")
            motion = scale(multiply(combine(eye, cycle, -1), power(cycle, epoch - 1)), epoch)
            dominated(gram(motion), scale(eye, count ** 2), "bilinear telescope")
    print("permutations and independent epochs: max nT E[G] = %.6f" % worst)


def real_form(matrix):
    shape(matrix)
    real = [[value.real for value in row] for row in matrix]
    imag = [[value.imag for value in row] for row in matrix]
    return ([first + scaled(second, -1) for first, second in paired(real, imag)] +
            [second + first for first, second in paired(real, imag)])


def power_near_identity(increment, exponent):
    """Power I+increment while retaining small changes to the diagonal."""
    eye = identity(len(increment))
    result = scale(eye, 0)
    while exponent:
        if exponent % 2:
            result = combine(combine(result, increment), multiply(result, increment))
        exponent //= 2
        if exponent:
            increment = combine(scale(increment, 2), multiply(increment, increment))
    return combine(eye, result)


def wave_check(tasks, epochs, dim, nullity):
    require(tasks >= 2 and epochs >= 1 and dim >= 2 and 1 <= nullity <= dim, "cyclic domain")
    length = tasks // 3 if tasks >= 12 else 0
    ramps = max(1, tasks // 4)
    dwell = tasks - length - 2 * ramps
    modes = max(1, min(dim // 4, nullity // 2, 1 + length // 256, epochs))
    alpha = min(1.0, math.sqrt(tasks * modes / epochs)) / 8
    require(modes >= min(tasks, nullity, epochs) / 1024, "mode count")
    require(ramps >= tasks / 8 and dwell >= 0 and dwell + 1 >= tasks / 6, "task counts")
    if modes == 1:
        base = [[1.0], [0.0]]
        extra = [0.0, 1.0]
        frames = [base] * length
        rotation_change = [[0.0]]
        pulse = [1.0]
    else:
        turn = 2 * math.pi / length
        phase = [turn * index / epochs for index in range(modes)]
        shares = [math.sin(angle) / (math.sin(angle) + math.sin(turn - angle))
                  for angle in phase]
        upper = diagonal([math.sqrt(1 - value) for value in shares])
        lower = diagonal([math.sqrt(value) for value in shares])
        base = real_form(upper + lower)
        extra = [row[0] for row in real_form(scale(lower, -1) + upper)]
        frames = [real_form(upper + scale(lower, cmath.exp(1j * turn * slot)))
                  for slot in range(1, length + 1)]
        changes = []
        for share, angle in paired(shares, phase):
            chord = 1 - share + share * cmath.exp(-1j * turn)
            require(math.isclose(cmath.phase(chord), -angle, rel_tol=CLOSE_TOL), "winding direction")
            loss_sq = 4 * share * (1 - share) * math.sin(turn / 2) ** 2
            log_radius = length * math.log1p(-loss_sq) / 2
            radius = math.exp(log_radius)
            loss = -math.expm1(log_radius)
            require(0 <= epochs * loss <= 1 / 8, "rotation loss")
            winding = length * angle
            changes.append(complex(-loss - 2 * radius * math.sin(winding / 2) ** 2,
                                   -radius * math.sin(winding)))
        rotation_change = real_form(diagonal(changes))
        pulse = [1 / math.sqrt(modes)] * modes + [0.0] * modes
    wave = matvec(base, pulse)

    def tilted(angle):
        displacement = shift(scaled(wave, -2 * math.sin(angle / 2) ** 2), extra, math.sin(angle))
        return combine(base, outer(displacement, pulse))

    frames.extend(tilted(alpha * slot / ramps) for slot in range(1, ramps + 1))
    frames.extend([tilted(alpha)] * dwell)
    frames.extend(tilted(alpha * slot / ramps) for slot in reversed(range(ramps)))
    require(len(frames) == tasks and len(base) <= dim and len(base[0]) <= nullity,
            "witness size")
    projectors = [multiply(frame, transpose(frame)) for frame in frames]
    cycle = product(projectors)
    delta = -math.expm1(2 * ramps * math.log1p(-2 * math.sin(alpha / (2 * ramps)) ** 2))
    require(0 < epochs * delta <= modes / 8, "tilt loss")
    tilt_change = scale(outer(pulse, pulse), -delta)
    coupling = multiply(tilt_change, rotation_change)
    increment = combine(combine(tilt_change, rotation_change), coupling)
    ordered = combine(identity(len(pulse)), increment)
    close(multiply(cycle, base), multiply(base, ordered), "constructed product")
    if modes > 1:
        commutator = combine(multiply(rotation_change, tilt_change), coupling, -1)
        observed = sum(map(norm_sq, commutator))
        center = sum(change.real for change in changes) / modes
        spread = sum((change.real - center) ** 2 + change.imag ** 2 for change in changes) / modes
        expected = 2 * delta ** 2 * spread
        require(expected > 0 and math.isclose(observed, expected, rel_tol=COMMUTATOR_RTOL),
                f"reversed product: squared commutator {observed:g} vs {expected:g}")
    end = matvec(base, matvec(power_near_identity(increment, epochs), pulse))
    if tasks * epochs * sys.float_info.epsilon < 1e-7:
        close(matvec(power(cycle, epochs), wave), end, "direct cycle power", tol=2e-6)
    require(dot(wave, end) >= 0.5, "coherent return")
    losses = [norm_sq(shift(end, matvec(proj, end), -1)) for proj in projectors]
    risk = sum(losses) / tasks
    require(risk >= alpha ** 2 / 96, "peak forgotten loss")
    require(risk <= min(1, 2 * tasks * min(tasks, nullity) / epochs) * (1 + CLOSE_TOL),
            "cyclic nullity bound")
    offset = tasks // 2
    start = frames[-offset - 1]
    tail = product(projectors[-offset:])
    coordinates = multiply(transpose(base), multiply(tail, start))
    initial = matvec(start, solve_vector(coordinates, pulse))
    require(norm_sq(initial) <= 4, "incomplete first traversal")
    close(matvec(tail, initial), wave, "partial traversal preimage")
    partial = (epochs * sum(losses) + sum(losses[-offset:])) / (4 * (epochs * tasks + offset))
    require(partial >= risk / 8, "partial traversal weights")
    return modes, epochs * risk / (tasks * modes)


def cyclic_checks():
    for tasks in range(2, 17):
        for epochs in (1, 3, 61):
            wave_check(tasks, epochs, 2, 1)
    for case in [(768, 2, 8, 4), (768, 10**10, 8, 4), (1536, 25000, 12, 6), (3072, 65000, 20, 10),
                 (2304, 31000, 16, 2)]:
        modes, ratio = wave_check(*case)
        print("cyclic T=%d n=%d modes=%d nF/(T*modes)=%.6g" % (*case[:2], modes, ratio))
    for epochs in (1, 2, 64, 256):
        cosine_sq = Fraction(2 * epochs - 1, 2 * epochs)
        loss = (1 - cosine_sq) * cosine_sq ** (2 * epochs - 1) / 2
        require(Fraction(1, 12) < epochs * loss <= Fraction(1, 8), "two-line exact rate")


def dirichlet(rng, count, shape=1.0):
    draws = [rng.gammavariate(shape, 1) for _ in range(count)]
    return scaled(draws, 1 / sum(draws))


def divergence(first, second):
    return sum(mass * math.log(mass / other) for mass, other in paired(first, second) if mass)


def information_checks():
    rng = random.Random(31337)
    signals = list(itertools.product([-1, 1], repeat=5))
    destinations = 7
    weights = [[rng.random() for _ in range(destinations)] for _ in signals]
    prior = dirichlet(rng, len(signals))
    alternative = dirichlet(rng, len(signals))
    order = 3
    mass = powers = 0.0
    cells = 0
    for rows in itertools.product(range(5), repeat=2):
        groups = {}
        for index, signal in enumerate(signals):
            label = tuple(signal[col] for col in rows)
            groups.setdefault(label, []).append(index)
        routed = [0.0] * destinations
        other = [0.0] * destinations
        for group in groups.values():
            weighted = [scaled(weights[index], prior[index]) for index in group]
            scores = list(map(sum, transpose(weighted)))
            choice = max(range(destinations), key=scores.__getitem__)
            routed[choice] += sum(prior[index] for index in group)
            other[choice] += sum(alternative[index] for index in group)
            mass += scores[choice]
            powers += sum(score ** order for score in scores)
            cells += 1
            for column, score in paired(transpose(weighted), scores):
                brute = sum(math.prod(replica) for replica in itertools.product(column, repeat=order))
                close(brute, score ** order, "collision expansion", tol=2e-13)
        require(divergence(routed, other) <= divergence(prior, alternative) + 1e-12,
                "information contraction")
    require(mass ** order <= powers * cells ** (order - 1), "routing Holder inequality")
    require(mass ** order > powers, "missing volume factor was not detected")
    for dim, copies in [(5, 3), (9, 4), (13, 5)]:
        origin = normal(rng, dim)
        directions = [shift(normal(rng, dim), origin, -1) for _ in range(copies - 1)]
        differences = transpose(directions)
        gram_volume = det(gram(differences))
        minors = [det(submatrix) ** 2 for submatrix in itertools.combinations(differences, copies - 1)]
        close(sum(minors), gram_volume, "Cauchy-Binet")
        require(max(minors) * len(minors) >= gram_volume, "minor selection")
        distance_product = 1.0
        frame = []
        for direction in directions:
            remainder = residual(direction, frame)
            distance_product *= norm_sq(remainder)
            frame.append(unit(remainder))
        close(distance_product, gram_volume, "affine distance product")
        for rows in (1, 2):
            inverse_scaled = det(gram(scale(differences, 0.125))) ** (-rows / 2)
            close(inverse_scaled, 8 ** (rows * (copies - 1)) * gram_volume ** (-rows / 2),
                  "inverse Gram homogeneity")
    for dim in (32, 63, 128, 257, 1024):
        exponent = Fraction(dim - 1, 2)
        replicas = (dim - 1) // 8
        require(replicas >= dim / 16, "replica count")
        for rows in (1, replicas):
            require(exponent - (replicas - 2) > rows, "integrability margin")
            price = Fraction(rows * (replicas - 1), replicas)
            require((replicas * exponent - rows * (replicas - 1)) / replicas + price
                    == exponent, "radius cancellation")
        require(math.exp(-dim / 4) + 0.4 ** (3 * dim / 4 - 1) < 1 / dim, "cap bound")
        for horizon in (1, replicas, replicas + 1, 4 * replicas + 2):
            budgets = [0] + [rng.randrange(dim ** 3) for _ in range(1, horizon)]
            charges = []
            for first in range(1, replicas + 1):
                cuts = [0] + list(range(first, horizon, replicas)) + [horizon]
                require(all(1 <= end - start <= replicas for start, end in paired(cuts[:-1], cuts[1:])),
                        "block lengths")
                charges.append(sum(budgets[index] for index in cuts[1:-1]))
            require(sum(charges) == sum(budgets) and replicas * min(charges) <= sum(budgets),
                    "bit-time cut averaging")
    print("routing, KL contraction, collisions, Gram volumes, exponents and cut averaging: OK")


def project_ball(vector):
    return scaled(vector, 1 / max(1, math.sqrt(norm_sq(vector))))


def positive_semidefinite(matrix, offset=0):
    """Exact Schur complements for the closed spectral test on the dyadic fixtures."""
    dim = len(matrix)
    require(shape(matrix) == (dim, dim), "expected a square Gram matrix")
    work = [list(map(Fraction, row)) for row in matrix]
    require(work == [list(row) for row in transpose(work)], "asymmetric Gram matrix")
    for index, row in enumerate(work):
        row[index] += Fraction(offset)
    for index, row in enumerate(work):
        pivot = row[index]
        if pivot < 0:
            return False
        if pivot == 0:
            if any(row[index + 1:]):
                return False
            continue
        for other in work[index + 1:]:
            if other[index]:
                factor = other[index] / pivot
                for col in range(index + 1, dim):
                    other[col] -= factor * row[col]
    return True


def batch_decision(rounded, height, dim):
    spent = 0
    retained = []
    for row in rounded:
        require(len(row) == dim and len(retained) < height, "batch shape mismatch")
        spent += norm_sq(row)
        if spent > 16 * height * dim:
            return "overflow", len(retained) + 1, None
        retained.append(row)
    require(len(retained) == height, "short batch")
    normal_matrix = gram(retained)
    if not positive_semidefinite(normal_matrix, -Fraction(height, 4)):
        return "spectral rejection", height, None
    return "accept", height, normal_matrix


def numerical_controls():
    print(f"tolerances: close {CLOSE_TOL:g}*(1+|expected|), PSD {PSD_RTOL:g}*max row sum, "
          f"squared commutator {COMMUTATOR_RTOL:g} relative, direct power 2e-6*(1+|expected|)")
    for operation, arguments in [(dot, ([1], [1, 2])), (shift, ([1], [])),
                                 (transpose, ([[1], [1, 2]],)), (combine, ([[1]], [[1], [2]])),
                                 (dominated, ([[1e-9]], [[0]], "false domination"))]:
        try:
            operation(*arguments)
        except ArithmeticError:
            continue
        raise ArithmeticError(f"negative control passed: {operation.__name__}")
    dominated([[0]], [[0]], "zero forms")
    require(positive_semidefinite([[2048]], -2048), "closed spectral endpoint")
    require(not positive_semidefinite([[0, 1], [1, 0]]), "zero pivot with coupling")
    dim = 32
    height = 256 * dim
    threshold = scale(identity(dim), 32) * 2
    full_row = [2048] + [0] * (dim - 1)
    for prefix, outcome in [(threshold, "accept"), (threshold[:-1], "spectral rejection"),
                            ([full_row], "spectral rejection"), (threshold * 64, "accept")]:
        padded = prefix + [[0] * dim] * (height - len(prefix))
        require(batch_decision(padded, height, dim)[:2] == (outcome, height), "batch boundary")
    require(batch_decision([full_row, threshold[0]], height, dim) == ("overflow", 2, None),
            "reject on prefix without consuming the suffix")
    print("shape, small false PSD inequality, inclusive batch thresholds, rank and overflow: OK")


def quantized_checks():
    rng = random.Random(284)
    dim = 32
    rows = 256 * dim
    target = unit(normal(rng, dim))
    epsilon = 1e-7
    step = 2.0 ** -8
    tick = epsilon / 100
    estimate = [0.0] * dim
    errors = []
    for _ in range(4):
        rounded = []
        stored = []
        for _ in range(rows):
            row = normal(rng, dim)
            label = dot(row, target) + math.copysign(tick, row[0])
            stored.append(tick * round((label - dot(row, estimate)) / tick))
            rounded.append([step * math.floor(value / step + rng.random()) for value in row])
        outcome, _, normal_matrix = batch_decision(rounded, rows, dim)
        require(outcome == "accept", outcome)
        change = solve_vector(normal_matrix, matvec(transpose(rounded), stored))
        projected = project_ball(shift(estimate, change))
        grid = tick / math.sqrt(dim)
        estimate = project_ball([grid * round(value / grid) for value in projected])
        require(norm_sq(shift(estimate, projected, -1)) <= tick ** 2, "net error")
        errors.append(math.sqrt(norm_sq(shift(estimate, target, -1))))
    require(errors[-1] < epsilon and errors[0] > epsilon, "block refinement")
    print("quantized residual solves: " + ", ".join("%.3g" % error for error in errors))


def stream_stress(seconds):
    rng = random.Random(945)
    start = time.monotonic()
    trials = 0
    peak = contraction = 0.0
    dim, rank, tasks = 64, 4, 50
    eye = identity(dim)
    while trials < 3 or time.monotonic() - start < seconds:
        cond = (1, 100, 10000)[trials % 3]
        prior = dirichlet(rng, 16)
        other = dirichlet(rng, 16)
        channel = [dirichlet(rng, 4, 0.3) for _ in prior]
        numerator = divergence(matvec(transpose(channel), prior), matvec(transpose(channel), other))
        contraction = max(contraction, numerator / divergence(prior, other))
        require(contraction <= 1 + 1e-10, "random channel KL")
        target = unit(normal(rng, dim))
        spread = [cond ** (-0.5 * index / (dim - 1)) for index in range(dim)]
        error = sketch = ridge = scaled(target, -1)
        covariance = cycle = eye
        saved = []
        energy = scale(eye, 0)
        for _ in range(tasks):
            frame = orthonormal([value * factor for value, factor in paired(normal(rng, dim), spread)]
                                for _ in range(rank))
            columns = transpose(frame)
            energy = combine(energy, gram(frame))
            cycle = combine(cycle, multiply(columns, multiply(frame, cycle)), -1)
            error = shift(error, matvec(columns, matvec(frame, error)), -1)
            tangent = transpose([residual(row, saved) for row in frame])
            correction = solve_vector(multiply(frame, tangent), matvec(frame, sketch))
            sketch = shift(sketch, matvec(tangent, correction), -1)
            if saved:
                close(matvec(saved, sketch), [0] * rank, "protected block")
            saved = frame
            gain = multiply(covariance, columns)
            small = combine(identity(rank), multiply(frame, gain))
            gain = transpose(solve(transpose(small), transpose(gain)))
            ridge = shift(ridge, matvec(gain, matvec(frame, ridge)), -1)
            covariance = combine(covariance, multiply(gain, multiply(frame, covariance)), -1)
        close(ridge, scaled(solve_vector(combine(eye, energy), target), -1), "RLS versus batch")
        close(error, scaled(matvec(cycle, target), -1), "stream versus product")
        energy = scale(energy, 1 / tasks)
        current = cycle
        for epoch in (1, 4, 16, 64):
            if epoch > 1:
                current = power(current, 4)
            peak = max(peak, epoch * largest_eigenvalue(pullback(energy, current)))
        if trials < 3:
            risks = [dot(vector, matvec(energy, vector)) for vector in (error, sketch, ridge)]
            print("kappa=%d normalized projection/sketch/ridge: %s" % (cond, risks))
        trials += 1
    print("stress: trials=%d, max KL ratio=%.6f, max nF=%.6f" % (trials, contraction, peak))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-seconds", type=float, default=0.0,
                        help="minimum duration of the preliminary diagnostic")
    args = parser.parse_args()
    require(math.isfinite(args.stress_seconds) and args.stress_seconds >= 0, "invalid duration")
    numerical_controls()
    stream_stress(args.stress_seconds)
    information_checks()
    quantized_checks()
    exact_deletion()
    shuffle_checks()
    cyclic_checks()
    print("PASS (finite checks, not a proof)")


if __name__ == "__main__":
    main()
