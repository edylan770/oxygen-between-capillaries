# How Far Apart Can Capillaries Be?

My final project for MATH 685 (Numerical Analysis) at George Mason University, Fall 2026. It is a boundary value problem for oxygen in the tissue between two capillaries, solved with methods from the course.

**Dylan Evans** · Professor: Dr. Padmanabhan Seshaiyer

**[Open the slides (PDF)](Final_Presentation.pdf)**

## The question

Oxygen gets to the cells by diffusing out of the capillaries, and the cells use it up along the way. So the oxygen is lowest about halfway between two capillaries. I wanted to know how far apart two capillaries can be while every cell still gets enough oxygen, and how much the answer depends on the way the cells use it.

## The model

$$D\,C'' - v\,C' - k\,C - \frac{V_{\max}\,C}{K_m + C} = 0, \qquad 0 < x < L, \qquad C(0) = C(L) = C_0$$

| Symbol | Meaning | Value |
|---|---|---|
| $D$ | oxygen diffusion coefficient | 2000 µm²/s |
| $v$ | tissue fluid speed | 0–2 µm/s |
| $k$ | linear uptake rate | 0.49 s⁻¹ |
| $V_{\max}$ | maximum saturable uptake | 25 µM/s |
| $K_m$ | half-saturation level | 1 µM |
| $C_0$ | capillary oxygen | 50 µM (37 mmHg) |
| $L$ | capillary spacing (baseline) | 150 µm |
| $C_{\text{crit}}$ | hypoxia cutoff | 13.4 µM (10 mmHg) |

I picked $k$ so that every uptake law uses the same 24.5 µM/s at the capillary. That way the differences between them come from the shape of the uptake law and not from how much oxygen is used.

## Results

| Uptake law | Minimum oxygen at $L$ = 150 µm | Largest safe spacing |
|---|---|---|
| Michaelis–Menten | 16.5 µM | 157 µm |
| Combined (50/50) | 23.5 µM | 188 µm |
| Linear | 28.2 µM | 254 µm |

So if you assume linear uptake when the cells really saturate, the safe spacing comes out about 60% too big. The spacing and the diffusion coefficient matter the most, because they come in through $L^2/D$. $K_m$ barely matters, because the oxygen stays far above it.

## Theorems

1. **Well-posedness.** There is exactly one nonnegative solution, and $0 < C(x) < C_0$ inside the tissue.
2. **Comparison.** If $R_1 \le R_2$ then $C_1 \ge C_2$ everywhere. This puts the three uptake laws in order and gives the direction of every parameter effect.
3. **Bounds on the safe spacing** ($v = 0$). With $R_0 = R(C_0)$ and $\lambda^2 = R_0/(DC_0)$,

   $$C_0 - \frac{R_0 L^2}{8D} \le C_{\min} \le \frac{C_0}{\cosh(\lambda L/2)}, \qquad \sqrt{\frac{8D(C_0 - C_{\text{crit}})}{R_0}} \le L_{\max} \le \frac{2}{\lambda}\operatorname{arccosh}\frac{C_0}{C_{\text{crit}}}$$

   For the baseline parameters this gives 154.6 µm ≤ $L_{\max}$ ≤ 254.4 µm.
4. **Discrete system.** If $h|v|/(2D) \le 1$, the finite difference solution is unique and stays in $(0, C_0)$, its error is $O(h^2)$, and Newton's method started from $C = 0$ goes up monotonically to the solution for any parameters.

The proofs use standard tools (the maximum principle, comparison arguments and monotone iteration) applied to this model. As a check, `verify_theorems.py` tests all four on hundreds of random models.

## Numerical methods

- Central finite differences with 400 intervals, which gives a tridiagonal nonlinear system
- Newton's method for that system, with each step solved by the Thomas algorithm
- RK4 shooting with the secant method, as an independent check
- The secant method on $L$ to find the largest safe spacing

The solvers in `bvp.py` are written out directly, without library solvers. SciPy is only used in `verify_theorems.py`, as an outside check.

## Run it

```
pip install -r requirements.txt
python make_figures.py        # solves everything, writes results.txt and figures/
python verify_theorems.py     # tests Theorems 1–4 on random models, writes theorem_checks.txt
```

On my computer both finish in under 20 seconds.

## Files

| File | What it is |
|---|---|
| `Final_Presentation.pdf` | the slides from the talk (the last slide is the references) |
| `bvp.py` | the solvers: finite differences, Newton, Thomas, shooting, and the spacing search |
| `make_figures.py` | runs everything and makes all the figures |
| `verify_theorems.py` | numerical tests of the theorems (with a fixed random seed) |
| `results.txt`, `theorem_checks.txt` | the output of the two programs |
| `figures/` | all the figures |

## References

- A. Krogh, *J. Physiol.* 52 (1919) 409–415.
- L. Michaelis, M. L. Menten, *Biochem. Z.* 49 (1913) 333–369.
- S. S. Kety, C. F. Schmidt, *J. Clin. Invest.* 27 (1948) 476–483.
- M. A. Swartz, M. E. Fleury, *Annu. Rev. Biomed. Eng.* 9 (2007) 229–256.
- M. Lovett, K. Lee, A. Edwards, D. L. Kaplan, *Tissue Eng. Part B* 15 (2009) 353–370.
- A. S. Ackleh, E. J. Allen, R. B. Kearfott, P. Seshaiyer, *Classical and Modern Numerical Analysis: Theory, Methods and Practice*, CRC Press, 2010.
