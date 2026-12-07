# How Far Apart Can Capillaries Be?

A boundary value model of oxygen supply and consumption in living tissue.
MATH 685 (Numerical Analysis) final project, George Mason University, Fall 2026.

**Dylan Evans** · Professor: Dr. Padmanabhan Seshaiyer

**[Open the slides (PDF)](Final_Presentation.pdf)**

## The question

Oxygen reaches cells by diffusing out of capillaries, and cells use it along the way. How far apart can two capillaries be while every cell keeps enough oxygen, and how does the answer depend on the way cells consume it?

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

The value of $k$ is chosen so that every uptake law consumes the same 24.5 µM/s at the capillary.

## Results

| Uptake law | Minimum oxygen at $L$ = 150 µm | Largest safe spacing |
|---|---|---|
| Michaelis–Menten | 16.5 µM | 157 µm |
| Combined (50/50) | 23.5 µM | 188 µm |
| Linear | 28.2 µM | 254 µm |

Assuming linear uptake when cells actually saturate overestimates the safe spacing by about 60%. Spacing and diffusion matter most, because they act through $L^2/D$, and $K_m$ barely matters, because oxygen stays far above it.

## Theorems

1. **Well-posedness.** The model has exactly one nonnegative solution, and $0 < C(x) < C_0$ inside the tissue.
2. **Comparison.** If $R_1 \le R_2$ then $C_1 \ge C_2$ everywhere. This orders the three uptake laws and fixes the direction of every parameter effect.
3. **Safe-spacing bounds** ($v = 0$). With $R_0 = R(C_0)$ and $\lambda^2 = R_0/(DC_0)$,

   $$C_0 - \frac{R_0 L^2}{8D} \le C_{\min} \le \frac{C_0}{\cosh(\lambda L/2)}, \qquad \sqrt{\frac{8D(C_0 - C_{\text{crit}})}{R_0}} \le L_{\max} \le \frac{2}{\lambda}\operatorname{arccosh}\frac{C_0}{C_{\text{crit}}}$$

   For the baseline parameters, 154.6 µm ≤ $L_{\max}$ ≤ 254.4 µm.
4. **Discrete system.** If $h|v|/(2D) \le 1$, the finite-difference solution is unique and stays in $(0, C_0)$, its error is $O(h^2)$, and Newton's method started from $C = 0$ rises monotonically to the solution for every parameter choice.

The proofs use classical tools (the maximum principle, comparison arguments and monotone iteration), applied to this model.

## Numerical methods

- Central finite differences on 400 intervals, giving a tridiagonal nonlinear system
- Newton's method, with each step solved by the Thomas algorithm
- RK4 shooting with the secant method, as an independent check
- The secant method on $L$ to find the largest safe spacing

The solvers are written by hand in `bvp.py`. SciPy is used only as an outside check in `verify_theorems.py`.

## Run it

```
pip install -r requirements.txt
python make_figures.py        # solves everything, writes results.txt and figures/
python make_talk_figures.py   # draws the figures used on the slides
python verify_theorems.py     # tests Theorems 1–4 on random models, writes theorem_checks.txt
```

## Files

| File | What it is |
|---|---|
| `Final_Presentation.pdf` | the ten-slide talk |
| `bvp.py` | finite differences, Newton, Thomas, shooting, and the spacing search |
| `make_figures.py`, `make_talk_figures.py` | all results and figures |
| `verify_theorems.py` | seeded numerical tests of the theorems |
| `results.txt`, `theorem_checks.txt` | saved output of the runs |
| `figures/` | every figure |

## References

- A. Krogh, *J. Physiol.* 52 (1919) 409–415.
- L. Michaelis, M. L. Menten, *Biochem. Z.* 49 (1913) 333–369.
- S. S. Kety, C. F. Schmidt, *J. Clin. Invest.* 27 (1948) 476–483.
- M. A. Swartz, M. E. Fleury, *Annu. Rev. Biomed. Eng.* 9 (2007) 229–256.
- M. Lovett, K. Lee, A. Edwards, D. L. Kaplan, *Tissue Eng. Part B* 15 (2009) 353–370.
- A. S. Ackleh, E. J. Allen, R. B. Kearfott, P. Seshaiyer, *Classical and Modern Numerical Analysis: Theory, Methods and Practice*, CRC Press, 2010.
