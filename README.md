# Sharp Last-Iterate Forgetting Laws and Bit-Time Streaming Lower Bounds in Linear Regression

Peiwei Wu and Qian Peng · December 20, 2026 · [Repository](https://github.com/zxcipo753/continual-forgetting-and-streaming-linear-regression)

Correspondence: [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Zenodo concept DOI](https://doi.org/10.5281/zenodo.25423204) · [Previous release](https://doi.org/10.5281/zenodo.25423205)

## Results

**Nearest-solution fitting (Theorems 1–3).** The $T$ tasks in dimension $d$ share a solution. Start at zero; the task operator norms and the norm of the minimum-norm common solution are at most one. Forgetting $F_k$ averages squared residuals over all visits, with multiplicity, at the last iterate. The instance can depend on the horizon but is fixed before the order is sampled. If $k=1$, $T=1$ or $d=1$, exact fitting gives zero forgetting. For $T,d\ge 2$:

- An exchangeable list of $k\ge1$ visits satisfies $k\,\mathbb E G_k\le (1+\sqrt{3})^2\mathbb E D_A(x)$, where $G_k\ge F_k$ averages squared distances to the visited solution sets and $D_A(x)$ is the squared norm lost over the list.
- For $k\ge 2$, $\sup\mathbb E F_k=\Theta(1/k)$ under uniform i.i.d. visits, a uniform permutation prefix ($k\le T$), or independent uniform reshuffling with a possibly incomplete last epoch. The multi-epoch argument compares a uniform epoch's mean displacement operator $I-\mathbb E A$ to its defect $I-\mathbb E A^*A$.
- For a fixed cycle at $k=nT+s$, $n\ge1$, $0\le s<T$, the supremum of $F_k$ over instances with at least one kernel of dimension at most $q$, $1\le q\le d$, is $\Theta(\min\{1,T\min(T,q)/n\})$. Coupled real projections attain this order. Set $q=d$ for the unrestricted law. This is not an average over a permutation sampled once and reused.

**One-pass estimation (Theorems 4–5).** Let $d\ge32$ and $0<\varepsilon\le 1/10$. For a uniform unit signal and fresh exact linear equations, success probability at least $1/d$ at Euclidean error at most $\varepsilon$ requires

$$
N>d/4,\qquad N+d^{-2}\sum_{i=1}^{N-1}M_i\ge c_K d\log(1/\varepsilon).
$$

The design is independent of the signal and has independent entries with densities bounded by $K\ge1$ and second moments at most $K^2$. The horizon $N$ and persistent bit caps $M_i$ after observation $i$ are deterministic. Borel rules may stop by $N$ and use the current pair uncompressed. Each pair costs one sample.

For standard Gaussian rows and a budget $M\ge C d\log(d/\varepsilon)$ fixed across time, the sample complexity at success probability at least $2/3$ is

$$
\Theta\!\left(d\left[1+\frac{\log(1/\varepsilon)}{1+M/d^2}\right]\right).
$$

The upper bound uses only the terminal state for readout, works for every signal of norm at most one, and tolerates nonanticipating additive noise bounded by $\varepsilon/100$. It uses a rounded vector at low memory and rounded batches at high memory. The lower bound does not require the sufficient storage threshold. No matching upper bound is claimed for arbitrary time-varying caps.

Section 1.1 distinguishes prior i.i.d. and single-permutation results from the multi-epoch proof. It derives the uniform-in-memory Gaussian lower rate for terminal-state angular readout from OpenAI's finite-horizon bound and compares it with Sharan–Sidford–Valiant's noisy experiment. The proofs here do not rely on external manuscripts or computations.

## Reproduction

From the repository root, run:

```sh
python3 -I -B verify.py
tectonic main.tex
```

The verifier uses Python 3.8+ and only the standard library, without network access or input files. It checks finite examples and identities, not the universal claims. Add `--stress-seconds 60` to extend only the preliminary random diagnostic. Tectonic builds `main.pdf` from `main.tex` and may fetch TeX resources on its first run.

The default checks include `wave_check(768, 10**10, 8, 4)`. They compare the squared real commutator to its predicted scale, not a fixed absolute floor. Floating tolerances are printed at startup. The rounded-batch diagnostic tests both inclusive thresholds, prefix overflow and spectral rejection, using exact rational comparisons on the dyadic Gram matrices. Its projected grid is not the nonuniform codebook in the proof.

## Citation and deposit

`CITATION.cff` describes the verifier as software and gives the preprint as the preferred citation. The concept DOI identifies the series, not a new version-specific DOI. `.zenodo.json` targets the Zenodo RDM release importer, with `isVersionOf` for the concept and `isNewVersionOf` for the preceding record. The older `legacyrecord.json` schema does not list the root `version` field or the `isVersionOf` relation.
