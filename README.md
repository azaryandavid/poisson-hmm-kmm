# When Sensor Snapshots Hide a Change in Dynamics

Validating a neural Poisson solver under Markov switching

[Report (PDF)](output/pdf/report.pdf) · [Notebook](explore.ipynb) · [Experimental results](results/) · [LaTeX](report.tex)

Can we estimate the error of a neural Poisson solver from unlabeled readings after the heating pattern changes? We simulate a rod with two heating regimes. A hidden Markov chain sets how often the regime switches. The solver uses the current and previous sensor readings to predict the temperature along the rod.

![Two hidden heating regimes generate two sensor readings. Both readings go into the neural solver, which predicts the current temperature profile.](figures/observation.png)

## What this project adds

We extend the course solver to use the previous reading and test it after changing the frequency of switches. Proposition 1 gives the bias that remains even when we weight by the exact density ratio of sensor pairs. The proposed estimate combines the validation errors on stays and switches using proportions inferred from the solver's scores.

## What the experiment shows

At deployment, the probability of staying in the same regime drops from 90% to 10%. Both regimes still occur equally often, and the distribution of a single sensor reading stays the same. The solver continues to use the 90% value.

| At a sensor displacement of 5% of the grid spacing | Normalized error or estimate |
| --- | ---: |
| Solver with memory, before the change | 11.96% |
| Same solver, after the change | **26.25%** |
| Solver using only the current reading | 14.92% |
| Estimate from kernel mean matching on sensor pairs | 12.89% |
| Estimate with the exact density ratio of sensor pairs | 16.98% |
| Estimate from balanced simulations | 26.55% |

The error is the mean squared distance between the predicted and exact temperature profiles, divided by the expected squared norm of the exact profile. The last three rows estimate the error of the solver with memory after the change.

The balanced estimate averages 26.55% across runs, close to the reference of 26.25%. A single validation run can still miss the reference by several percentage points. At the same sample size of 192 pairs, simulating 96 of each transition reduced the mean absolute estimation error from **13.42 to 4.68 percentage points**. This improvement holds for the setting in the table. With the original switching rate, the plain source average does slightly better.

| Validation method | Information available |
| --- | --- |
| Source average | Prediction losses on source pairs |
| Kernel mean matching (KMM) | Source losses and source and target sensor readings |
| Transition matching | Source losses and simulated stay/switch labels, plus target readings. The balanced design generates 96 pairs of each transition type. |
| Exact-ratio and known-persistence controls | The true target persistence. The exact-ratio control also uses the known emission distributions. |

## Reproduce the results

The experiments use simulated data and run on a CPU. The notebook shows how sensor spacing affects the readings, fits one solver, and plots how its error changes with the switching probability. To rerun it, open it in Jupyter or VS Code and run all cells from the repository root.

**Check the saved results.** In the repository root, use Python 3.14 to install the dependencies and run the checks.

~~~sh
python -m pip install -r requirements.txt
python verify.py
~~~

**Repeat the experiments.** Run the scripts below in order. The first trains four solvers per sensor layout and writes the reference risks and validation estimates. The second uses the same training seeds and target readings to repeat validation with balanced transitions. The last checks the CSVs and writes the two LaTeX table bodies and plot data.

~~~sh
python dynamics.py
python balanced.py
python verify.py
~~~

| File | Contents |
| --- | --- |
| [model.py](model.py) | Source simulation, exact Poisson solution, and neural solver training |
| [dynamics.py](dynamics.py) | Main experiment with independent pairs of observations |
| [kmm.py](kmm.py) | Kernel mean matching for the validation baselines |
| [balanced.py](balanced.py) | Experiment with equal numbers of stays and switches |
| [verify.py](verify.py) | Numerical checks and generation of the report's tables and risk plot data |
| [dynamics_models.csv](results/dynamics_models.csv) | Reference errors and baselines for each trained solver |
| [dynamics_trials.csv](results/dynamics_trials.csv), [balanced_trials.csv](results/balanced_trials.csv) | Per-run validation estimates |
| [dynamics_summary.csv](results/dynamics_summary.csv), [balanced_summary.csv](results/balanced_summary.csv) | Results grouped by sensor layout and switching probability |

~~~sh
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf report.tex
~~~

Run pdfLaTeX twice to resolve cross-references. The build uses PGFPlots.

Table 1 reports results at `rho = 0.1`. Table 2 reports mean absolute estimation errors at `delta = 0.05`. [Generated tables](tables/)

## Use of AI

OpenAI Codex assisted with implementing and debugging the Python code. The repository includes the scripts and numerical checks needed to reproduce the reported results. Btw astra is not really good at writing reports.
