# ♻️ Computational Engineering of PETase (6EQE) for Enhanced Thermal Stability

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=flat&logo=pytorch)
![Bioinformatics](https://img.shields.io/badge/Bio-Enzyme%20Engineering-green?style=flat)
![Status](https://img.shields.io/badge/Status-Completed-success)

> **A Hybrid AI-Physics Pipeline: Leveraging Graph Neural Networks (GNN) and Normal Mode Analysis to engineer a heat-resistant variant of the plastic-eating enzyme, PETase.**

---

## 📋 Summary

Plastic pollution is one of the most critical environmental challenges of our time. The enzyme **PETase** (*Ideonella sakaiensis*, PDB: **6EQE**) has the unique ability to degrade PET plastic, but it suffers from **low thermal stability**, limiting its industrial application.

This project employs a cutting-edge computational pipeline combining **Generative AI** and **Biophysical Simulations** to discover single-point mutations that significantly enhance the thermodynamic stability ($\Delta\Delta G$) of PETase, aiming to make it viable for large-scale plastic recycling.

---

## 🎯 Background & Motivation

While PETase can break down Polyethylene Terephthalate (PET), it becomes unstable at temperatures above **30°C**. However, efficient industrial degradation requires temperatures near the glass transition temperature of PET (~65°C).



**Objective:**
To develop an *in silico* pipeline capable of screening thousands of potential mutations to identify variants that are **thermodynamically stable** at higher temperatures without compromising the catalytic triad (**S160, D206, H237**).

---

## 🛠️ Methodology: The Hybrid Pipeline

We employed a multi-stage filtering process to ensure high-confidence predictions:

1.  **Candidate Generation (Generative AI):**
    * Utilized **Graph Neural Networks (GNN)** trained on protein micro-environments to predict geometrically optimal mutations for the 6EQE structure.
    * *Exclusion Criteria:* Active sites (S160, D206, H237) are masked to preserve catalytic function.
2.  **Structural Validation (Folding AI):**
    * Deployed **ESMFold (Meta AI)** to predict the 3D structure of mutant sequences.
    * *Metric:* **pLDDT ≈ 0.90** (Ensures structural integrity).
3.  **Thermodynamic Validation (Physics-Based):**
    * Performed **Normal Mode Analysis (NMA)** using **DynaMut2** to calculate Gibbs Free Energy changes ($\Delta\Delta G$).
    * *Metric:* Positive $\Delta\Delta G$ indicates increased stability / rigidity.

---

## 📊 Results & Analysis

Out of the AI-generated candidates, rigorous physics-based validation identified **4 stabilizing variants**.

| Rank | Mutation | $\Delta\Delta G$ (kcal/mol) | pLDDT | Status | Potential Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **N184S** | **+0.47** | **0.90** | **🔥🔥 Super Stable** | **Steric Optimization** (Bulky Polar $\to$ Small Polar) |
| 2 | D158S | +0.37 | 0.89 | ✅ Stabilising | Electrostatic Relief (Negative $\to$ Neutral) |
| 3 | L89D | +0.29 | 0.90 | ✅ Stabilising | Surface Solubility Improvement |
| 4 | S179D | +0.06 | 0.90 | ✅ Stabilising | New Salt Bridge Potential |

### 🧬 Molecular Insights
* **Winner (N184S):** The substitution of Asparagine (N) with the smaller Serine (S) at position 184 likely relieves local steric tension while maintaining the ability to form hydrogen bonds with the solvent or backbone.
* **Runner Up (D158S):** Similar to results seen in other proteases, replacing a negatively charged Aspartate (D) with a neutral Serine (S) reduces electrostatic repulsion on the enzyme's surface.

---

## 📷 Visualization

### Result Test

<img src="/src/assets/image.png" alt="Result N184S" width="100%" />
<img src="/src/assets/image2.png" alt="Result D158S" width="100%" />

---

## 💻 Technical Implementation

### Prerequisites
* Python 3.8+
* GPU (Recommended for GNN inference)

### Installation
```bash
# Clone the repository
git clone [https://github.com/Tabyss/EnzymeDesign.git](https://github.com/Tabyss/EnzymeDesign.git)

# Install dependencies
pip install biopython torch requests numpy

# Start
python main.py --mode all