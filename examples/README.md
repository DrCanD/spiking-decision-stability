# Two spikes, four possible responses

How can two neurons send the same number of spikes and still change a decision?
Run the eight steps of Figure 2, then use Equation (1) to find the largest
advantage a rival class can gain by changing the initial counters.

From the repository root, run these commands with Python 3.8 or later.
The example uses only the standard library and needs no data files.

```sh
python -B examples/counter_stability.py
python -B -m unittest discover -s examples -p "test_*.py" -v
```

## Read the output

At each step, the counter adds $1/4$. When it reaches one, it emits a spike
and subtracts one. The receiver starts at zero and updates its response by
$r_t = r_{t-1}/2 + z_t$, where $z_t$ is the spike at step $t$.

| Initial counter | Spike steps | Final response |
| --- | --- | --- |
| 3/4 | 1, 5 | 17/128 |
| 1/2 (reset) | 2, 6 | 17/64 |
| 1/4 | 3, 7 | 17/32 |
| 0 | 4, 8 | 17/16 |

Each row covers a quarter of the possible starts. For example, every start
in $[1/2,3/4)$ gives the reset pattern. Moving both spikes two steps earlier
gives the receiver two more steps to decay, reducing its response by a factor
of four.

The matrix in the output subtracts the response of receiver B (column)
from that of A (row). The minimum is $-119/128$ at $(u_A,u_B)=(3/4,0)$.
Both counters still fire twice.

## Turn the responses into a decision

Give class 0 the score $r_A+b$ and class 1 the score $r_B$. The smaller class
index wins a tie. With $b=0$, the two classes tie at reset. The next two
examples add a bias to show what happens with a strict lead at reset.

| Bias $b$ | Lowest margin of class 0 over class 1 | Outcome |
| --- | --- | --- |
| 0 | −119/128 | Class 1 wins at the minimizing starts. |
| 1/2 | −55/128 | Class 1 wins despite the initial lead of class 0. |
| 1 | 9/128 | Class 0 wins for every allowed pair of starts. |

Try $b=119/128$ and $b=-119/128$ in the example. In both cases the lowest
margin of the reset winner is zero. Only the positive bias preserves the
decision because class 0 has priority in a tie.

## Why the check covers every start

For neuron $i$ let $P_{it}$ be its cumulative firing probability through
step $t$. The cumulative count is $\lfloor P_{it}+u_i\rfloor$. As $u_i$
increases from zero toward one, this count changes only at an integer
crossing. The function `patterns` keeps zero and each distinct crossing below
one. Each left endpoint represents the entire interval up to the next one.

For reset class $c$ and rival $j$, the code evaluates Equation (1) directly.

$$
L_j = b_c-b_j + \sum_i \min_{0\le u_i<1}
\sum_t (A_{cit}-A_{jit})\,z_{it}(u_i).
$$

The inputs to `CounterReadout` are fixed firing probabilities `p[i][t]`,
spike weights `A[a][i][t]` and class biases `b[a]`. Use integers or
`fractions.Fraction` values. The calculation assumes fixed currents, independently
selectable initial counters and an affine readout. These conditions let us
combine each neuron's minimizing start for a given rival. Different rivals
can require different starts.

The result is certified when every comparison is safe. If a comparison fails,
its starts provide a witness that the reset class loses. The witness need
not occur in a recorded sequence. For clarity the code evaluates each
representative spike train in full. The tests independently enumerate small
grids containing every crossing and check the margins and witnesses,
including ties and a three-class example.
