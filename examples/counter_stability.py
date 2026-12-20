"""Figure 2 and an exact check of Eq. (1) for small fractional counters."""

from fractions import Fraction as F
from itertools import accumulate
from typing import NamedTuple


def exact(x):
    if not isinstance(x, (int, F)):
        raise TypeError("Use integers or Fraction objects for exact arithmetic.")
    return F(x)


def spikes(probabilities, start):
    """Add the probability, spike on reaching one, and keep the remainder."""
    u = exact(start)
    if not 0 <= u < 1:
        raise ValueError("The initial counter must lie in [0, 1).")
    train = []
    for p in probabilities:
        if not 0 <= p <= 1:
            raise ValueError("A probability must lie in [0, 1].")
        u += exact(p)
        z = int(u >= 1)
        train.append(z)
        u -= z
    return tuple(train)


def patterns(probabilities):
    """One start per constant spike train, including the left endpoint."""
    probabilities = tuple(map(exact, probabilities))
    starts = {F(0)}
    for total in accumulate(probabilities):
        # floor(total + u) changes only when total + u reaches an integer.
        # An integer total maps to zero, the representative already present.
        starts.add((-total) % 1)
    return [(u, spikes(probabilities, u)) for u in sorted(starts)]


def dot(weights, train):
    return sum(w * z for w, z in zip(weights, train))


def winner(scores):
    """max returns the first class index on a tie."""
    return max(range(len(scores)), key=scores.__getitem__)


class Comparison(NamedTuple):
    reference: int
    rival: int
    margin: F
    starts: tuple

    @property
    def safe(self):
        return self.margin > 0 or (self.margin == 0 and self.reference < self.rival)


class CounterReadout:
    """Fixed probabilities p[i][t], spike weights A[a][i][t] and biases b[a]."""

    def __init__(self, p, A, b):
        self.p = [tuple(map(exact, row)) for row in p]
        self.A = [[tuple(map(exact, row)) for row in layer] for layer in A]
        self.b = tuple(map(exact, b))
        if not self.p or not self.p[0]:
            raise ValueError("Supply at least one neuron and one step.")
        shape = [len(row) for row in self.p]
        if len(set(shape)) != 1:
            raise ValueError("Every neuron must use the same number of steps.")
        if len(self.A) != len(self.b) or len(self.b) < 2:
            raise ValueError("Supply one bias per class and at least two classes.")
        if any([len(row) for row in layer] != shape for layer in self.A):
            raise ValueError("Each class needs a weight for each neuron and step.")

    def scores(self, starts):
        if len(starts) != len(self.p):
            raise ValueError("Supply one initial value per neuron.")
        trains = [spikes(row, u) for row, u in zip(self.p, starts)]
        return tuple(b + sum(dot(w, z) for w, z in zip(layer, trains))
                     for layer, b in zip(self.A, self.b))

    def check(self):
        """Return the exact minimum and one attaining state for each rival."""
        c = winner(self.scores([F(1, 2)] * len(self.p)))
        choices = [patterns(row) for row in self.p]
        results = []
        for j in range(len(self.b)):
            if j == c:
                continue
            margin = self.b[c] - self.b[j]
            starts = []
            for i, options in enumerate(choices):
                k = [a - b for a, b in zip(self.A[c][i], self.A[j][i])]
                # Eq. (1) permits a separate minimizing start for each neuron.
                term, start = min((dot(k, z), u) for u, z in options)
                margin += term
                starts.append(start)
            results.append(Comparison(c, j, margin, tuple(starts)))
        return results


P = (F(1, 4),) * 8
# An impulse at step t contributes (1/2) ** (8 - t) at the last step.
DECAY = tuple(F(1, 2) ** (8 - t) for t in range(1, 9))


def example(bias):
    zero = (0,) * 8
    return CounterReadout([P, P], [[DECAY, zero], [zero, DECAY]], [bias, 0])


def main():
    print("Figure 2   Two spikes in eight steps")
    print("Start     Spike steps     Final response")
    rows = list(reversed(patterns(P)))
    for u, z in rows:
        times = ", ".join(str(t) for t, bit in enumerate(z, 1) if bit)
        print(f"{str(u):<10}{times:<16}{dot(DECAY, z)}")

    print("\nReceiver A minus receiver B   (rows A, columns B)")
    print("A / B " + "".join(f"{str(u):>10}" for u, _ in rows))
    for u, z in rows:
        differences = [dot(DECAY, z) - dot(DECAY, other) for _, other in rows]
        print(f"{str(u):<6}" + "".join(f"{str(x):>10}" for x in differences))

    print("\nEquation (1)   Class 0 scores A + bias. Class 1 scores B.")
    for bias in (0, F(1, 2), 1):
        model = example(bias)
        result, = model.check()
        starts = ", ".join(map(str, result.starts))
        scores = model.scores(result.starts)
        status = "certified" if result.safe else "reversible"
        print(f"bias {str(bias):<4}  reset class {result.reference}  "
              f"minimum {str(result.margin):>8}  {status}")
        print(f"  starts ({starts}) give scores ({scores[0]}, {scores[1]}) "
              f"and class {winner(scores)}")


if __name__ == "__main__":
    main()
