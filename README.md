# Sharp Last-Iterate Forgetting Laws and Bit-Time Streaming Lower Bounds in Linear Regression

Peiwei Wu and Qian Peng · December 20, 2026 · [Repository](https://github.com/zxcipo753/continual-forgetting-and-streaming-linear-regression)

Correspondence: [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

## Results

**Nearest-solution fitting (Theorems 1–3).** The tasks share a solution. Task operator norms and initial error are at most one. Forgetting is the average squared residual over all visits, counted with multiplicity and evaluated at the last iterate. For $T,d\ge 2$:

- An exchangeable list satisfies $k\,\mathbb E G_k\le (1+\sqrt{3})^2\mathbb E D_A(x)$, where $G_k$ is the terminal row-space risk and $D_A(x)$ is the squared norm lost over the list.
- Worst-case expected forgetting is $\Theta(1/k)$ for $k\ge 2$ uniform independent visits, a uniform permutation prefix ($k\le T$), or independent reshuffling with a possibly incomplete last epoch.
- After $n\ge 1$ fixed-order passes, worst-case forgetting is $\Theta(\min\{1,T\min(T,q)/n\})$ if at least one task has kernel dimension at most $q$, $1\le q\le d$. Set $q=d$ for the unrestricted law. The same order holds after $nT+s$ visits for $0\le s<T$.

**One-pass estimation (Theorems 4–5).** Let $d\ge32$ and $0<\varepsilon\le 1/10$. For a uniform unit signal and fresh exact linear measurements, success probability at least $1/d$ at Euclidean error $\varepsilon$ requires

$$
N>d/4,\qquad N+d^{-2}\sum_{i=1}^{N-1}M_i\ge c_K d\log(1/\varepsilon).
$$

Here $M_i$ counts persistent bits after observation $i$. The independent entries have densities bounded by $K$ and second moments at most $K^2$. Bounded stopping and uncompressed access to the current pair are allowed.

For Gaussian rows and a constant budget $M\ge C d\log(d/\varepsilon)$, the sample complexity at success probability $2/3$ is

$$
\Theta\!\left(d\left[1+\frac{\log(1/\varepsilon)}{1+M/d^2}\right]\right).
$$

The upper bound uses only the terminal state for readout, works for every signal of norm at most one, and tolerates nonanticipating additive noise bounded by $\varepsilon/100$. The lower bound does not require the sufficient storage threshold.

## Reproduction

From the repository root, run:

```sh
python3 -I -B verify.py
tectonic main.tex
```

The verifier uses Python 3.8+ and only the standard library, without network access or input files. It checks finite examples and identities, not the universal claims. Add `--stress-seconds 60` to extend the preliminary diagnostic. Tectonic builds `main.pdf` from `main.tex` and may fetch TeX resources on its first run.
