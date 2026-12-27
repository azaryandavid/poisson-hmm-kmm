# When Sensor Snapshots Hide a Change in Dynamics

**Validating a neural Poisson solver under Markov switching**

[Report (PDF)](output/pdf/report.pdf) · [Notebook](explore.ipynb) · [Experimental results](results/) · [LaTeX source](report.tex)

Can we tell when a neural solver with memory starts making larger errors if all we have are new sensor readings? This course project studies a rod that can be heated in two ways. A hidden Markov chain controls how often the heating pattern changes. The solver uses two consecutive readings to estimate the current temperature profile.

![Two hidden heating regimes generate two sensor readings. Both readings go into the neural solver, which predicts the current temperature profile.](figures/observation.png)

## What the experiment shows

The probability of staying in the same regime drops from 90% to 10%. The two regimes still occur equally often, so a single snapshot has the same distribution in both settings. The trained solver still expects the old switching frequency.

| At a sensor displacement of 5% of the grid spacing | Normalized error |
| --- | ---: |
| Solver with memory, before the change | 11.96% |
| Same solver, after the change | **26.25%** |
| Solver using only the current reading | 14.92% |
| Target error estimated by kernel mean matching on reading pairs | 12.89% |
| Target error estimated with the exact density ratio of reading pairs | 16.98% |
| Target error estimated from balanced simulations of stays and switches | 26.55% |

The error is the mean squared distance between the predicted and exact temperature profiles, divided by the expected squared norm of the exact profile. The last three rows estimate the error of the solver with memory after the change.

Section 3 of the report explains why even exact reweighting can fall short. For the same observed pair, a switch can be more likely under the new dynamics, changing the expected prediction error. The transition-based estimator uses simulator labels to measure the error separately on stays and switches, then estimates their proportions from unlabeled target readings. With 192 labeled pairs, simulating equal numbers of both transitions reduced the mean absolute error of this estimate from **13.42 to 4.68 percentage points** in this experiment. This design requires a simulator that can generate both types of transition.

## Reproduce the results

The experiments use synthetic data and run on a CPU. The notebook illustrates the sensor ambiguity, fits one model, and plots how the prediction error varies with the switching frequency. The saved outputs can be read on GitHub. To rerun them, open the notebook in Jupyter or VS Code and run all cells from the repository root. The reported experiments used Python 3.14.

From the repository root, install the dependencies and check the included results.

~~~sh
python -m pip install -r requirements.txt
python verify.py
~~~

To regenerate the results from the fixed random seeds, run these scripts in order.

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
| [verify.py](verify.py) | Numerical checks, summary checks, and data for the report figure |
| [dynamics_models.csv](results/dynamics_models.csv) | Reference errors and baselines for each trained solver |
| [dynamics_trials.csv](results/dynamics_trials.csv), [balanced_trials.csv](results/balanced_trials.csv) | Per-run validation estimates |
| [dynamics_summary.csv](results/dynamics_summary.csv), [balanced_summary.csv](results/balanced_summary.csv) | Results grouped by sensor layout and switching probability |

To build the report, run the following command twice with a TeX installation that includes PGFPlots.

~~~sh
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf report.tex
~~~

## Use of AI

OpenAI Codex assisted with implementing and debugging the Python code, drafting documentation, and editing the report. The repository includes the scripts and numerical checks needed to reproduce the reported results.
