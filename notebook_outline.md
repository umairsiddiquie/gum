---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.16.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Gaussian Universal Model Analysis of Proper Motion in Right Ascension ($\mu_{\alpha}^{*}$)

## 1. Introduction

This notebook demonstrates a Gaussian Universal Model (GUM) workflow for stellar-population membership selection, focusing on proper motion in right ascension, $\mu_{\alpha}^{*}$.

The example is inspired by 47 Tucanae membership-selection work in which three kinematic components are separated:

1. Milky Way field stars.
2. 47 Tuc cluster members.
3. Small Magellanic Cloud (SMC) background stars.

For an executable implementation in Python, this guide uses `sklearn.mixture.GaussianMixture`. The data are simulated so the method can be demonstrated without downloading an astronomical catalog.

## 2. Setup and Data Simulation

### 2.1 Import Libraries

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

np.random.seed(42)
```

### 2.2 Simulate Stellar Populations

The following illustrative parameters create three overlapping Gaussian populations in $\mu_{\alpha}^{*}$.

| Component | Population | Mean $\mu_{\alpha}^{*}$ [mas/yr] | Standard deviation [mas/yr] | Relative proportion |
| --- | --- | ---: | ---: | ---: |
| 1 | Milky Way | 0.0 | 1.5 | 0.50 |
| 2 | 47 Tuc | 5.5 | 0.5 | 0.40 |
| 3 | SMC | 1.0 | 0.8 | 0.10 |

```python
pop_params = [
    {"name": "Milky Way", "mu": 0.0, "sigma": 1.5, "weight": 0.50},
    {"name": "47 Tuc", "mu": 5.5, "sigma": 0.5, "weight": 0.40},
    {"name": "SMC", "mu": 1.0, "sigma": 0.8, "weight": 0.10},
]

n_total = 15_000
data_list = []
true_labels = []

for component_id, params in enumerate(pop_params):
    n_samples = int(n_total * params["weight"])
    samples = np.random.normal(params["mu"], params["sigma"], n_samples)
    data_list.append(samples)
    true_labels.extend([component_id] * n_samples)

X = np.concatenate(data_list).reshape(-1, 1)
true_labels = np.array(true_labels)

shuffle_index = np.random.permutation(len(X))
X = X[shuffle_index]
true_labels = true_labels[shuffle_index]

print(f"Total simulated stars: {len(X):,}")
```

## 3. Gaussian Mixture Implementation

### 3.1 Model Fitting

We initialize a three-component Gaussian mixture model and fit it using only $\mu_{\alpha}^{*}$.

```python
gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=42)
gmm.fit(X)
```

### 3.2 Extract and Sort Fitted Parameters

Sorting the components by mean makes the summary table and visualization stable across runs.

```python
means = gmm.means_.flatten()
weights = gmm.weights_
sigmas = np.sqrt(gmm.covariances_.flatten())

sort_index = np.argsort(means)
means = means[sort_index]
weights = weights[sort_index]
sigmas = sigmas[sort_index]

print(f"{'Component':<10} | {'Mean':>8} | {'Std Dev':>8} | {'Weight':>8}")
print("-" * 46)
for i in range(3):
    print(f"{i + 1:<10} | {means[i]:>8.3f} | {sigmas[i]:>8.3f} | {weights[i]:>8.3f}")
```

### 3.3 Membership Probabilities

The `predict_proba` method returns each star's posterior responsibility for every Gaussian component.

```python
probabilities = gmm.predict_proba(X)
raw_labels = gmm.predict(X)

# Map raw component labels into the sorted-by-mean order for easier interpretation.
label_to_sorted = {raw_label: sorted_label for sorted_label, raw_label in enumerate(sort_index)}
sorted_labels = np.array([label_to_sorted[label] for label in raw_labels])

print("Example membership probabilities for the first five stars:")
print(probabilities[:5])
```

## 4. Visualization

```python
plt.figure(figsize=(12, 7))

plt.hist(
    X,
    bins=100,
    density=True,
    alpha=0.30,
    color="gray",
    label="Simulated stars",
)

x_axis = np.linspace(X.min(), X.max(), 1_000)
colors = ["orange", "green", "blue"]
labels = ["Component 1", "Component 2", "Component 3"]

for i in range(3):
    component_pdf = weights[i] * norm.pdf(x_axis, means[i], sigmas[i])
    plt.plot(x_axis, component_pdf, label=labels[i], color=colors[i], linewidth=2)

overall_pdf = np.exp(gmm.score_samples(x_axis.reshape(-1, 1)))
plt.plot(x_axis, overall_pdf, color="black", linewidth=1.5, linestyle="--", label="Total GMM fit")

plt.title(r"GMM Decomposition of Proper Motion ($\mu_{\alpha}^{*}$)", fontsize=14)
plt.xlabel(r"Proper Motion in RA ($\mu_{\alpha}^{*}$) [mas/yr]", fontsize=12)
plt.ylabel("Probability density", fontsize=12)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.show()
```

## 5. Discussion

### 5.1 Effectiveness of a Single-Parameter Model

The fitted model decomposes the one-dimensional proper-motion distribution into three components. When the populations have distinct kinematic signatures, even a single observable such as $\mu_{\alpha}^{*}$ can provide useful membership information.

### 5.2 Membership Selection

In a real catalog, the component probabilities can be used to select likely 47 Tuc members. For example, researchers might retain stars with high posterior probability for the cluster-like component and then apply additional astrophysical filters.

### 5.3 Validation and Extensions

A one-dimensional model is useful for demonstration, but production analyses should include additional validation and often additional dimensions:

- compare the selected groups in $\mu_{\delta}$;
- inspect spatial-density maps;
- apply photometric and color-color diagram filters;
- account for uncertainties and missing values;
- consider a two-dimensional mixture model in $\mu_{\alpha}^{*}$ and $\mu_{\delta}$.

## References

1. Choi, Y., Olsen, K. A. G., Carlin, J. L., et al. (2025). *47 Tuc in Rubin Data Preview 1: Exploring Early Legacy of Space and Time Scientific Potential*. arXiv preprint arXiv:2507.01343v2.
2. scikit-learn documentation for `sklearn.mixture.GaussianMixture`.
