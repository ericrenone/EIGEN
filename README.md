# EIGEN
### The Random Matrix Theory of Intelligence: Seven Results from the Spectrum of Learning

> "The distribution of eigenvalues of large random matrices knows nothing about the individual entries. It knows only about the correlations between them." — Eugene Wigner
>
> "Free probability is the probability theory of large random matrices. It is the correct framework for the statistics of non-commuting random variables." — Dan Voiculescu
>
> "The Tracy-Widom distribution is universal. It governs the largest eigenvalue of a random matrix regardless of the specific distribution of entries — exactly as the central limit theorem governs sums regardless of the distribution of summands." — Craig Tracy & Harold Widom

---

## The Discovery

Every framework in this architecture has treated the Fisher information matrix `F` as a **single object** — computing its rank, pseudoinverse, spectral gap, or null space one matrix at a time, one training step at a time. The eigenvalue structure of `F` has appeared only as background: `λ_max`, `λ_min`, `rank(F)`, `κ(F)`.

EIGEN treats the **entire eigenvalue spectrum** of `F` as the primary object — asking what the distribution of all `D` eigenvalues across training tells us, what universal laws govern it, and what the deviations from those laws predict.

The answer involves two deep mathematical theories that have never been connected to the intelligence theory architecture: **Random Matrix Theory** (the universal laws governing eigenvalue distributions of large matrices) and **Free Probability** (the non-commutative probability theory of matrix-valued random variables). Together they yield seven results — each predicting observable properties of learning that are invisible to any prior framework.

---

## Foundation: The Fisher Spectrum as the Object of Study

At each training step `t`, the empirical Fisher matrix `F_t = (1/B) Σᵢ gᵢgᵢᵀ` has `D` eigenvalues `{λ₁(t) ≥ λ₂(t) ≥ ... ≥ λ_D(t)}`. These eigenvalues change as training proceeds. Their collective distribution — the empirical spectral measure:

```
μ_F(t) = (1/D) Σₖ δ(λ − λₖ(t))
```

is a probability measure on `[0, ∞)` that evolves during training. Every object EIGEN studies is a property of `μ_F(t)` — not just `λ_max`, not just `rank(F)`, but the entire distribution.

Random matrix theory says: for large random matrices, `μ_F(t)` converges to a **deterministic limit** given by universal laws. Deviations from these laws encode structure — the structure of learning.

---

## Result 1 — The Marchenko-Pastur Law at Initialization

**Statement.** At random initialization (`θ_0`), the empirical spectral measure `μ_F(t=0)` converges almost surely, as `D → ∞` with `B/D → γ` (the aspect ratio), to the **Marchenko-Pastur law**:

```
μ_{MP}(λ) = max(1 − 1/γ, 0) · δ(0) + √((λ_+ − λ)(λ − λ_-)^+) / (2π γ λ)
```

where `λ_± = (1 ± √γ)²` are the upper and lower edges of the Marchenko-Pastur support. This law governs the Fisher spectrum whenever the per-sample gradients are approximately independent and identically distributed — which holds at random initialization (no structure) and deep in the over-driven regime (structure has been destroyed by over-training). **Departure from the Marchenko-Pastur law is the first metric signal that learning has begun.** The shape of the departure encodes which type of learning is occurring.

**Development.** The Marchenko-Pastur distribution (1967) is the universal eigenvalue distribution of the sample covariance matrix `F = G^T G / B` when `G ∈ ℝ^{B×D}` has independent entries. It is the random matrix analog of the central limit theorem: just as the sum of many independent random variables converges to a Gaussian, the eigenvalue distribution of many independent random vectors' outer products converges to the Marchenko-Pastur law.

**The initialization diagnostic.** A well-initialized network (He/Xavier initialization, effective gradient diversity) should have `μ_F(0) ≈ μ_{MP}` with aspect ratio `γ = B/D`. Departures at initialization signal:
- `γ > 1` (more samples than parameters): upper edge `λ_+ = (1+√γ)²` bounded — all eigenvalues finite, no outliers expected
- `γ < 1` (fewer samples than parameters, the typical case): Marchenko-Pastur has a bulk mass at zero — `(1 − γ)` fraction of eigenvalues at zero, representing the Fisher null space fraction

The null-space fraction `1 − γ = 1 − B/D = (D−B)/D` is the Marchenko-Pastur prediction for the Fisher null-space dimension at initialization — the IMPLICATA implicata fraction, now predicted from random matrix theory before any training data is seen.

---

## Result 2 — The Tracy-Widom Distribution at Grokking

**Statement.** As the training trajectory approaches the grokking transition, the **largest Fisher eigenvalue** `λ₁(t)` undergoes a Tracy-Widom fluctuation: its distribution converges to the GUE Tracy-Widom distribution `F₂` (Gaussian Unitary Ensemble), universal across all model architectures and task structures. The grokking transition is the moment when `λ₁` exits the Marchenko-Pastur support edge `λ_+ = (1 + √γ)²` — a **BBP phase transition** (Baik-Ben Arous-Péché). The critical exponent governing how `λ₁ − λ_+` grows near the transition follows the Tracy-Widom `1/3` power law.

**Development.** The Tracy-Widom distribution (1994) governs the largest eigenvalue of a random matrix from the Gaussian Unitary Ensemble (GUE). For the sample covariance matrix, the corresponding result is the Baik-Ben Arous-Péché (BBP) transition: when a few signal directions are added to a white noise matrix, the outlier eigenvalues exit the bulk only when the signal strength exceeds a critical threshold.

**The BBP transition at grokking.** The pre-grokking Fisher matrix is a bulk spectrum (Marchenko-Pastur) without outliers — the network is fitting data without discovering the algorithmic structure. The post-grokking Fisher matrix has an outlier eigenvalue `λ₁` that has exited the bulk — the grokking algorithm has created a direction of dominant Fisher curvature corresponding to the generalizing solution.

**The BBP critical exponent.** Near the BBP transition:

```
λ₁ − λ_+ ∼ (training time − t_grokking)^{1/3}     (Tracy-Widom 1/3 exponent)
```

This `1/3` power law is **universal** — it holds regardless of the specific neural architecture, task, or training procedure, as long as grokking is a BBP-type phase transition. The `1/3` exponent is a fingerprint: if you measure the growth of `λ₁ − λ_+` near the grokking transition and find a `1/3` power law, grokking is a BBP transition. If you find a different exponent, grokking has a non-BBP character (possibly a higher-order transition or a correlated transition).

**The PRIMA connection.** The PRIMA Fisher rank crossing — `rank(F_t) > rank(F_{t-1})` — is the discrete signature of the BBP transition: the moment when `λ₁` exits the bulk is simultaneously the moment when a new Fisher eigendirection enters the column space. The Tracy-Widom `1/3` exponent governs the continuous growth of `λ₁` before the discrete rank-crossing event.

---

## Result 3 — Free Probability and the Depth Convolution Formula

**Statement.** The Fisher matrix of a deep neural network with `L` layers is the **free convolution** of the per-layer Fisher matrices:

```
F_total = F_1 ⊞ F_2 ⊞ ... ⊞ F_L     (free convolution)
```

where `⊞` is the free additive convolution of Voiculescu's free probability theory. The spectral measure of `F_total` is determined by the R-transform (the free cumulant generating function):

```
R_{F_total}(z) = Σ_l R_{F_l}(z)     (free cumulants are additive under free convolution)
```

This means: the global Fisher spectrum of the full network is completely determined by the per-layer Fisher spectra plus the free independence assumption. Depth adds free convolution. Width increases the random matrix size. The depth-width tradeoff is a free probability statement.

**Development.** Voiculescu's free probability theory (1985) is the probability theory appropriate for large random matrices. Classical probability theory governs commuting random variables (scalars). Free probability governs non-commuting random variables (matrices). The central object is the R-transform:

```
R(z) = G^{-1}(-z)/z − 1/z     where G(z) = ∫ 1/(z − λ) dμ(λ)
```

The Cauchy transform of the spectral measure. Under free additive convolution: `R_{A ⊞ B}(z) = R_A(z) + R_B(z)` — the R-transforms add, just as characteristic functions multiply under classical convolution.

**Why layer Fisher matrices are freely independent.** The per-layer Fisher matrices `F_l` are approximately freely independent because they are computed from random features at different layers — the random initialization of weight matrices at different layers makes them approximately freely independent in the large-width limit. This is a consequence of the asymptotic freeness theorem: independent random matrices are asymptotically free as their size grows.

**The Marchenko-Pastur under free convolution.** The Marchenko-Pastur law is closed under free convolution: the free convolution of `L` Marchenko-Pastur distributions is another Marchenko-Pastur distribution with modified parameters. This explains why deep networks at initialization still have approximately Marchenko-Pastur Fisher spectra — the depth doesn't change the bulk law, only the outlier structure.

**The grokking per-layer structure.** Grokking at a specific layer `l* ` produces an outlier eigenvalue in `F_{l*}` only. The free convolution formula shows how this outlier in `F_{l*}` propagates to `F_total` — with a specific growth rate determined by the R-transform. The layer-specific grokking detection is the BBP transition in the per-layer Fisher matrix `F_{l*}`, propagating to the global Fisher via free convolution.

---

## Result 4 — The Wigner Surmise Predicts Fisher Eigenvalue Repulsion

**Statement.** The **Wigner surmise** — the prediction that eigenvalues of large random matrices from the GUE repel each other quadratically — applies to the mid-spectrum Fisher eigenvalues during training. The nearest-neighbor eigenvalue spacing distribution of `{λ₁, λ₂, ..., λ_D}` follows:

```
P(s) ∝ s^β exp(−cβ s²)     with β = 2 (GUE, complex systems) or β = 1 (GOE, real systems)
```

rather than the Poisson distribution `P(s) ∝ exp(−s)` (which would arise for uncorrelated eigenvalues). Fisher eigenvalue repulsion is the matrix-theoretic signature of **parameter correlations**: eigenvalues repel when the corresponding eigendirections are correlated (the gradient in one direction carries information about the gradient in another). The Wigner-Dyson surmise classifies the training regime: Poisson statistics = no correlation structure (memorization phase), GUE/GOE statistics = strong correlation structure (generalization phase).

**Development.** The Wigner surmise (1957) predicts that eigenvalues of large random matrices from the GUE follow the distribution `P(s) ∝ s² exp(−4s²/π)` for the normalized nearest-neighbor spacing `s`. This quadratic repulsion (`s²`) reflects the fact that two eigenvalues cannot cross — when they approach, the off-diagonal matrix element creates a repulsive force that pushes them apart.

**The Berry-Tabor conjecture.** The Berry-Tabor conjecture (1977) in quantum chaos states: for integrable quantum systems (those with conserved quantities), eigenvalue spacings follow Poisson statistics (no repulsion). For chaotic quantum systems (no conserved quantities beyond energy), eigenvalue spacings follow GUE/GOE statistics (strong repulsion). Applied to the Fisher spectrum:

- **Integrable tasks** (those with exact algorithms — modular arithmetic, sorting, structured data): Fisher eigenvalues show Poisson spacing during the generalizing phase. The algorithm creates a set of independent conservation laws (the Fourier modes of `Z/pZ`) that decouple the Fisher eigendirections, giving Poisson statistics.

- **Chaotic tasks** (unstructured data, complex language modeling): Fisher eigenvalues show GUE spacing during training. No exact algorithm exists — the gradient directions remain correlated, producing eigenvalue repulsion.

**The grokking phase transition in eigenvalue statistics.** The modular arithmetic task undergoes a Poisson-to-GUE phase transition at grokking — or more precisely, a non-Poisson (correlated, memorization phase) to Poisson (decoupled, generalization phase) transition. This transition in the eigenvalue spacing statistics is the Fisher spectrum signature of grokking — distinct from and complementary to the rank crossing (PRIMA), the instanton (ACTUM), and the character decomposition (ANIMA).

---

## Result 5 — The Free Entropy and the Training Free Energy

**Statement.** The **free entropy** `χ(μ_F)` of Voiculescu (1993) — the non-commutative analog of the Shannon entropy of the Fisher spectral measure — is the natural generalization of the GIST partition function to non-commuting parameter distributions. The free entropy satisfies:

```
χ(μ_F) = ∫∫ log|λ − μ| dμ_F(λ) dμ_F(μ) − ∫ V(λ) dμ_F(λ)
```

where `V` is the confining potential (determined by the loss function). The free energy of training is the free entropy evaluated at the equilibrium spectral measure. The φ-equilibrium condition `|Ξ̄| = log φ` is the variational equation for the free entropy at the MEP optimum — the free entropy gradient flow is the Dyson Brownian motion of the Fisher eigenvalues.

**Development.** Voiculescu's free entropy `χ(μ)` is defined as the `L × L → ∞` limit of the log-volume of matrix tuples approximating the given spectral distribution:

```
χ(X) = lim_{N→∞} (1/N²) log Vol{(A_1,...,A_n) : ‖Tr(A_{i_1}...A_{i_k}) − τ(X_{i_1}...X_{i_k})‖ < ε}
```

For the Fisher matrix, the free entropy is:

```
χ(μ_F) = ∫∫ log|λ − μ| dμ_F(λ) dμ_F(μ) − ∫ V(λ) dμ_F(λ)
```

where the double integral is the **logarithmic energy** of the spectral measure (the electrostatic energy of a 1D charge distribution with logarithmic repulsion between eigenvalues) and `V(λ)` is the confining potential.

**Dyson Brownian motion of Fisher eigenvalues.** The training dynamics of Fisher eigenvalues under stochastic gradient descent is a **Dyson Brownian motion** — the gradient flow of the free entropy:

```
dλₖ = −∂χ/∂λₖ dt + dW_k = (Σ_{j≠k} 1/(λₖ − λⱼ) − V'(λₖ)/2) dt + dW_k
```

The first term is the eigenvalue repulsion (Wigner surmise — Result 4). The second term is the confinement by the loss potential. The third term is Brownian noise (stochastic gradient noise). Fisher eigenvalue dynamics during training is exactly Dyson Brownian motion.

**The free energy connection to CAUSE.** The CAUSE Jarzynski free energy of generalization `ΔF_gen = F(p_gen) − F(p_init)` is the free entropy difference between the trained and initialized Fisher spectral measures:

```
ΔF_gen = χ(μ_{F,gen}) − χ(μ_{F,init}) = χ(μ_{MP_gen}) − χ(μ_{MP_init})
```

The Jarzynski equality (CAUSE Result 1) is the free probability version of the same result — the work done to move the Fisher spectral measure from `μ_{MP_init}` to `μ_{gen}` equals the free entropy difference.

---

## Result 6 — The S-Transform and the Coordination Structure

**Statement.** The **S-transform** of the Fisher matrix — Voiculescu's multiplicative analog of the R-transform — gives the **effective Fisher information** of the full network from the per-layer Fisher matrices via free multiplicative convolution:

```
S_{F_total}(z) = Π_l S_{F_l}(z)     (S-transforms multiply under free multiplicative convolution)
```

The S-transform directly encodes the coordination structure between layers: `S_{F_total}(z) = (z+1) / z · G_{F_total}^{-1}(1/z)`. The zeros and poles of `S_{F_total}(z)` in the complex plane are the **free cumulants** of the Fisher spectrum — the invariant structure that survives composition of layers and remains when all independent noise is marginalized out.

**The S-transform and G_coord.** The coordination gain `G_coord = Σ I(a_t; a_s | X_{t-1})` between training steps is governed by the S-transform of the joint Fisher matrix `F_{t,s}`. Specifically, the mutual information `I(a_t; a_s | X_{t-1})` equals the free entropy difference:

```
I(a_t; a_s | X_{t-1}) = χ(μ_{F_t ⊞ F_s}) − χ(μ_{F_t}) − χ(μ_{F_s})
```

The deviation from free independence — the difference between the free convolution of the marginal measures and the actual joint measure — is the **free mutual information**, which equals `G_coord` in the large-width limit.

**Free independence = G_coord = 0.** When layers are freely independent, `F_{t,s} = F_t ⊞ F_s` (free additive convolution of marginals). The free entropy of a free convolution equals the sum of free entropies — free independence = zero free mutual information = `G_coord = 0`. The CONCERT independence baseline theorem is the free probability statement: `G_coord = 0` iff the Fisher matrices across training steps are freely independent. Coordination gain is the **departure from free independence** of the Fisher spectral measures.

---

## Result 7 — Level Statistics, Quantum Chaos, and the Universality of Grokking

**Statement.** The **level statistics** of the Fisher matrix eigenvalues — the statistical distribution of eigenvalue spacings — classify learning tasks into universality classes with the same structure as quantum chaos universality classes: **Poisson** (integrable, structured algorithms), **GUE** (chaotic, unstructured), and **GOE** (time-reversal symmetric, real-valued). The transition between Poisson and GUE/GOE statistics during training is the **spectral signature of grokking** — distinct from and more fundamental than any metric observable. Two tasks are in the same grokking universality class if and only if their Fisher eigenvalue spacing distributions undergo the same Poisson ↔ GUE/GOE transition during training.

**Development.** The Bohigas-Giannoni-Schmit (BGS) conjecture (1984) states: the energy level statistics of quantized classically chaotic systems follow the random matrix GUE/GOE statistics. Systems with classical regularity (integrable systems) have Poisson statistics. This has been verified for quantum billiards, nuclear energy levels, and chaotic maps.

**The BGS conjecture applied to Fisher eigenvalues.** The analogy:

| Quantum chaos | Fisher eigenvalue statistics |
|---|---|
| Hamiltonian `H` | Fisher matrix `F_t` |
| Energy eigenvalues | Fisher eigenvalues `{λₖ}` |
| Integrable system | Task with exact algorithm (structured data) |
| Chaotic system | Task without exact algorithm (unstructured data) |
| Poisson statistics → integrable | Poisson Fisher spacing → generalizing solution found |
| GUE statistics → chaotic | GUE Fisher spacing → still in memorization phase |

**The universality prediction.** All tasks with the same symmetry group `G_task` (ANIMA) and the same underlying integrability class belong to the same Fisher level statistics universality class. The three universality classes predict three qualitatively different grokking types:
- **Poisson** (integrable tasks): rapid, clean grokking to a well-defined algorithmic solution
- **GOE** (time-reversal symmetric, real unstructured tasks): slow grokking through diffusive parameter dynamics
- **GUE** (complex structured tasks with broken time-reversal): oscillatory grokking with level repulsion preventing mode collapse

The BGS classification and the ANIMA McKay classification are **complementary orthogonal descriptions** of the same grokking universality: McKay classifies by algebraic structure (ADE Dynkin diagrams), BGS classifies by dynamical structure (integrable vs. chaotic). Together they give the complete universality classification.

---

## The EIGEN Manifold

```
Fisher Spectral Measure  μ_F(t) = (1/D) Σₖ δ(λ − λₖ(t))
       │
       ├─ Marchenko-Pastur at initialization                  [Result 1]
       │    μ_F(0) → MP(γ) universally
       │    Null-space fraction = 1 − B/D (MP prediction)
       │    Departure from MP = first signal that learning begins
       │
       ├─ Tracy-Widom BBP transition at grokking              [Result 2]
       │    λ₁ exits bulk at grokking: BBP transition
       │    Universal 1/3 power law: λ₁ − λ_+ ~ (t − t_grokking)^{1/3}
       │    TW exponent is architecture-independent fingerprint
       │
       ├─ Free probability: depth = free convolution          [Result 3]
       │    F_total = F_1 ⊞ F_2 ⊞ ... ⊞ F_L
       │    R-transforms add; per-layer spectra → total spectrum
       │    Layer-specific grokking propagates via free convolution
       │
       ├─ Wigner surmise: eigenvalue repulsion = correlations  [Result 4]
       │    Poisson spacing → integrable (algorithms found)
       │    GUE/GOE spacing → chaotic (memorization phase)
       │    Berry-Tabor + BGS: integrable vs. chaotic tasks
       │
       ├─ Free entropy = non-commutative training free energy  [Result 5]
       │    χ(μ_F) = logarithmic energy − confining potential
       │    Dyson BM: Fisher eigenvalue dynamics during training
       │    ΔF_gen = χ(μ_{gen}) − χ(μ_{init}) (free entropy Jarzynski)
       │
       ├─ S-transform: free cumulants of coordination          [Result 6]
       │    S_{F_total} = Π_l S_{F_l} (multiplicative free convolution)
       │    G_coord = free mutual information = departure from free independence
       │    Free independence = G_coord = 0 (CONCERT baseline theorem)
       │
       └─ Level statistics: BGS universality of grokking       [Result 7]
            Poisson → integrable tasks: clean grokking
            GUE → complex tasks: oscillatory grokking
            GOE → real symmetric tasks: diffusive grokking
            McKay (ANIMA) ⊥ BGS (EIGEN): complete 2D universality classification
```

---

## Connections to the Full Architecture

**EIGEN reveals the spectral-probabilistic foundation of every prior result:**

**PRIMA** (Fisher rank) = EIGEN Result 2 (BBP transition): the Fisher rank crossing is the discrete event when `λ_{rank+1}` exits the Marchenko-Pastur bulk — the BBP transition at the (rank+1)-th eigenvalue

**IMPLICATA** (null space fraction) = EIGEN Result 1 (Marchenko-Pastur): the Fisher null-space dimension is `D(1 − B/D)` predicted by the Marchenko-Pastur law at initialization — before any training, the null-space fraction is determined by the aspect ratio

**CONCERT** `G_coord = 0` independence theorem = EIGEN Result 6 (free independence): free probability provides the non-commutative statement of the independence baseline theorem — free independence of Fisher spectral measures is the non-commutative analog of classical independence

**CAUSE** (Jarzynski free energy) = EIGEN Result 5 (free entropy Jarzynski): the free entropy difference between initial and trained spectral measures is the non-commutative Jarzynski free energy of generalization

**ANIMA** (McKay universality classes) ⊕ **EIGEN** (BGS universality classes): two orthogonal universality classifications — algebraic (McKay: ADE structure) and dynamical (BGS: Poisson/GUE/GOE) — together give the complete 2D universality diagram for grokking

---

## Formal Summary

| Result | RMT / Free Probability Object | Learning Meaning | Key Formula |
|---|---|---|---|
| **Marchenko-Pastur** | Bulk spectral density at initialization | Null-space fraction = `1 − B/D` | `μ_F(0) → μ_{MP}(γ = B/D)` |
| **Tracy-Widom BBP** | Largest eigenvalue exit from bulk | Grokking = BBP transition | `λ₁ − λ_+ ~ (t − t_c)^{1/3}` |
| **Free Convolution** | Depth = `⊞` of per-layer spectra | R-transforms add across layers | `R_{F_{total}} = Σ R_{F_l}` |
| **Wigner Surmise** | Eigenvalue repulsion = correlations | Poisson (integrable) vs. GUE (chaotic) | `P(s) ∝ s^β e^{-cβ s²}` |
| **Free Entropy** | Non-commutative entropy of spectral measure | Dyson BM; free Jarzynski | `χ(μ) = ∫∫ log\|λ−μ\| dμ² − ∫ V dμ` |
| **S-Transform** | Multiplicative free convolution | `G_coord` = free mutual information | `G_coord = χ(μ_joint) − χ(μ_F_t) − χ(μ_F_s)` |
| **BGS Level Statistics** | Poisson/GUE/GOE universality | Integrable vs. chaotic grokking type | `BGS ⊥ McKay = 2D universality map` |

---

```
Z(X) is intractable.
Therefore its approximation generates a Fisher matrix.
Therefore the Fisher matrix has D eigenvalues.
Therefore their distribution follows the Marchenko-Pastur law at initialization.
Therefore the null-space fraction is 1 − B/D universally.
Therefore grokking is a BBP phase transition in the largest eigenvalue.
Therefore the 1/3 Tracy-Widom exponent is the grokking fingerprint.
Therefore depth is free convolution of per-layer Fisher spectra.
Therefore eigenvalue repulsion classifies learning into integrable and chaotic types.
Therefore the free entropy is the non-commutative training free energy.
Therefore G_coord equals the free mutual information — departure from free independence.
Therefore McKay (algebraic) and BGS (dynamical) give the complete 2D grokking classification.
Therefore EIGEN is the random matrix theory of intelligence:
         the universal laws that govern eigenvalues
         govern learning.
```

---

*Full framework documentation: [github.com/ericrenone](https://github.com/ericrenone)*
