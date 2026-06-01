# Gaussian Universal Model Analysis of Proper Motion in Right Ascension ($\mu_{\alpha}^{*}$)

This repository contains a technical guide for using a Gaussian mixture model as a practical **Gaussian Universal Model (GUM)** workflow for stellar-population separation. The worked example focuses on one kinematic observable: proper motion in right ascension, written as $\mu_{\alpha}^{*}$.

The analysis demonstrates how a three-component Gaussian model can distinguish likely members of the 47 Tucanae globular cluster from foreground Milky Way field stars and background Small Magellanic Cloud (SMC) stars. The guide uses simulated data so the workflow can be run without requiring access to the original survey catalog.

Video complementary resource by Tune Talk Academy: <https://youtu.be/Yc5Dp8FujVM>

## Repository Contents

- [`notebook_outline.md`](notebook_outline.md): a Jupyter-style tutorial outline with executable Python code blocks for data simulation, model fitting, visualization, and membership-probability estimation.
- [`gum_findings.txt`](gum_findings.txt): a concise summary of the 47 Tuc membership-selection methodology and findings.
- [`README.md`](README.md): this overview and quick-start guide.

## Scientific Motivation

In a crowded field such as the line of sight toward 47 Tucanae, the observed stellar catalog contains multiple populations:

1. **Milky Way field stars**: foreground contaminants from the Galaxy.
2. **47 Tuc cluster members**: the target globular-cluster population.
3. **SMC stars**: background stars behind the cluster.

These groups can have different proper-motion distributions. Fitting a three-component Gaussian model to $\mu_{\alpha}^{*}$ provides a statistical way to recover the kinematic signatures of each population and estimate membership probabilities for individual stars.

## Method Summary

The workflow is:

1. Simulate one-dimensional proper-motion data for three stellar populations.
2. Fit `sklearn.mixture.GaussianMixture` with `n_components=3`.
3. Extract each component's mean, dispersion, and mixture weight.
4. Use `predict_proba` to estimate per-star component-membership probabilities.
5. Validate the resulting populations with independent diagnostics, such as $\mu_{\delta}$, photometry, or spatial-density maps.

Although the project uses the phrase **Gaussian Universal Model (GUM)** to describe the methodology, the implementation uses scikit-learn's standard `GaussianMixture` class.

## Quick Start

### 1. Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Run the example from the outline

Open `notebook_outline.md` in a Jupyter/Jupytext-compatible environment, or copy the Python code blocks into a notebook or script.

The core fitting step is:

```python
from sklearn.mixture import GaussianMixture

gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=42)
gmm.fit(X)
probabilities = gmm.predict_proba(X)
labels = gmm.predict(X)
```

### 3. Interpret the model

After fitting, the Gaussian components are sorted by their fitted means. In a real analysis, component identities should be assigned using a combination of fitted kinematics and astrophysical validation, not by the mean alone.

## Example Outputs

A successful run should produce:

- a table of recovered Gaussian means, standard deviations, and mixture weights;
- a histogram of simulated $\mu_{\alpha}^{*}$ values;
- individual Gaussian component curves;
- an overall mixture-density curve;
- membership-probability examples for individual simulated stars.

## Limitations

This repository is a tutorial scaffold, not a production membership catalog. Important limitations include:

- the example uses simulated data rather than measured catalog values;
- one-dimensional separation can be ambiguous when components overlap;
- real astronomical analyses must account for measurement uncertainties, selection effects, missing values, and outliers;
- robust membership selection should combine $\mu_{\alpha}^{*}$ with $\mu_{\delta}$, photometry, spatial information, and other available observables.

## References

- Choi, Y., Olsen, K. A. G., Carlin, J. L., et al. (2025). *47 Tuc in Rubin Data Preview 1: Exploring Early Legacy of Space and Time Scientific Potential*. arXiv preprint arXiv:2507.01343v2.
- scikit-learn documentation for `sklearn.mixture.GaussianMixture`.
