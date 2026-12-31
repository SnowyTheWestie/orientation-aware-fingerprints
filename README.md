# Orientation-Aware Molecular Fingerprints and Orientational Similarity

Reference Python implementation, datasets, and analysis notebooks accompanying the manuscript:

**Franzini, R. M. _Orientation-Aware Molecular Fingerprints and Orientational Similarity_.** Manuscript prepared for *Molecular Informatics*; publication details to be added when available.

Molecules are represented as graphs rooted at a specified attachment position. Bonds are oriented according to their shortest-path distance from the root, allowing structural features to be characterized relative to that position. The repository implements two fixed-length molecular fingerprints and complementary measures of connectivity and orientational similarity.

## Main methods

- **COAF (Circular Orientation-Aware Fingerprint)** uses rooted Weisfeiler–Lehman (WL) refinement to collect circular, direction-aware features.
- **POAF (Path-Based Orientation-Aware Fingerprint)** encodes directed molecular paths of bounded length.
- **Connectivity similarity, `S_C`**, compares unfolded, root-independent WL connectivity features.
- **Conditional orientational similarity, `S_O`**, compares the root-relative orientations of *shared connectivity features*, using unfolded paired WL features.

COAF and POAF are hashed into fixed-length binary fingerprints for conventional Tanimoto comparisons. The `S_C` and `S_O` measures are calculated separately from **unhashed, unfolded, binary** WL feature sets; they do **not** use the 1,024-bit fingerprints. They describe two-dimensional graph topology, not three-dimensional molecular orientation.

## Repository contents

```text
orientation-aware-fingerprints/
├── coaf.py                         # Fingerprints and S_C / S_O calculations
├── requirements.txt
├── README.md
├── LICENSE
├── data/
│   ├── SMILES_1aa.csv
│   ├── Combinatorial_FS_DEL.csv
│   ├── heterocycles.csv
│   └── LibraryComparison.csv
├── notebooks/
│   ├── 01_similarity_retention.ipynb
│   ├── 02_two_component_similarity.ipynb
│   ├── 03b_matched_attachment_positions.ipynb
│   ├── 04_matched_topology_benchmark.ipynb
│   ├── 05_unrestricted_nearest_neighbors_SC_SO.ipynb
│   └── 06_conditional_orientation_heterocycles.ipynb
└── validation/                    # Supporting benchmark modules
```

The notebook numbering reflects the development history; notebooks 05 and 06 correspond to manuscript Sections 3.7 and 3.6, respectively.

## Installation

Python 3.11 is recommended. Clone or download this repository, then install its requirements from the repository root:

```bash
git clone https://github.com/SnowyTheWestie/orientation-aware-fingerprints.git
cd orientation-aware-fingerprints
python -m pip install -r requirements.txt
```

The manuscript calculations used **Python 3.11.14** and **RDKit 2025.09.4**. The requirements file pins the principal computational dependencies. For Jupyter notebooks, launch JupyterLab using `jupyter lab`.

## Root-marker convention

Input SMILES for COAF and POAF contain exactly one designated root atom, represented by **`[Hg]`** by default. For example:

```text
[Hg]C(=O)c1cc2ccccc2o1
```

The `[Hg]` atom is a **computational attachment-site marker**, not a suggestion to include mercury in a chemical compound. A rooted molecular graph must be connected and contain exactly one marker. Each bond is directed toward the atom farther from the marker by shortest-path distance; equal-depth bonds are represented in both directions.

**Additional requirement for conditional similarity:** `coaf_paired_orientation_features()` and `coaf_conditional_orientational_similarity()` require the marker to be terminal and connected by exactly one **single bond**. For these measures, the marker is replaced by hydrogen to create an unrooted parent structure; the marker and its bond are excluded from WL feature generation but determine the directions of the remaining bonds.

For the manuscript's carboxylic-acid examples, `[Hg]` replaces the hydroxyl oxygen. In the standard **ECFP6** control, `[Hg]` is replaced by oxygen to recover the unrooted carboxylic acid; **ECFP6-RN** retains the `[Hg]` atom as an ordinary Morgan-fingerprint atom.

## Fingerprint generation

The principal manuscript settings are:

| Descriptor | Parameters | Representation |
|---|---|---|
| COAF6 | `radius=3`, `n_bits=1024` | Binary, folded WL fingerprint |
| POAF6 | `max_path_length=6`, `n_bits=1024` | Binary, folded directed-path fingerprint |
| ECFP6 | `radius=3`, `n_bits=1024`, marker replaced by O | Binary Morgan fingerprint |
| ECFP6-RN | `radius=3`, `n_bits=1024`, marker retained | Binary Morgan fingerprint |

Run this example with Python from the repository root:

```python
import coaf

smiles = "[Hg]C(=O)c1cc2ccccc2o1"

coaf6 = coaf.coaf_fingerprint_from_smiles(smiles, radius=3, n_bits=1024)
poaf6 = coaf.directed_linear_fingerprint_from_smiles(
    smiles, max_path_length=6, n_bits=1024
)
ecfp6 = coaf.ecfp_fingerprint(
    smiles, radius=3, n_bits=1024, marker_replacement="O"
)
ecfp6_rn = coaf.ecfp_fingerprint(smiles, radius=3, n_bits=1024)

# Conventional binary-fingerprint Tanimoto similarity
other = "[Hg]C(=O)c1cc2ccccc2s1"
other_coaf6 = coaf.coaf_fingerprint_from_smiles(other, radius=3, n_bits=1024)
print(coaf.tanimoto_similarity(coaf6, other_coaf6))
```

The original COAF algorithm collects WL features at iterations 0–3; the POAF parameter denotes the maximum number of edges in a path. SHA-256-based folding makes the original fingerprint mapping deterministic for the same inputs and parameters.

## Separate connectivity and orientational similarity

For molecules A and B, let `C_A` and `C_B` be the sets of unique connectivity WL features (iterations 1 through `radius`). The connectivity similarity is the binary Tanimoto coefficient:

$$
S_C(A,B) = \frac{|C_A \cap C_B|}{|C_A \cup C_B|}.
$$

Each atom-centered environment also yields a paired feature `(c, o)`, containing its connectivity identifier `c` and orientation-aware identifier `o`. Let `F_X` contain the unique pairs from molecule X. Only connectivity identifiers shared by A and B contribute to orientational similarity:

$$
C_{\mathrm{shared}} = C_A \cap C_B, \qquad
P_X = \{(c,o) \in F_X : c \in C_{\mathrm{shared}}\}.
$$

$$
S_O(A,B) = \frac{|P_A \cap P_B|}{|P_A \cup P_B|}.
$$

Both measures range from 0 to 1. Each distinct connectivity–orientation pair is counted once, even if it occurs repeatedly. `S_O` is **undefined (`NaN`) if there are no shared connectivity features**. An `S_O` near 1 should be interpreted together with the number of shared features: high agreement based on only a few shared environments provides limited evidence.

**Important implementation distinction:** The conditional similarities use initial Morgan connectivity invariants of the hydrogen-capped parent and WL rounds **1–3**, excluding the marker and its bond. The original folded COAF fingerprint includes the special `ROOT` label and round zero. Conditional `S_O` must not be confused with the former *signed difference* between rooted and connectivity similarities (`S_R - S_C`), which is not the measure defined here.

### Calculate `S_C` and `S_O` from two rooted SMILES

```python
import coaf

a = "[Hg]C(=O)c1cc2ccccc2o1"  # benzofuran derivative
b = "[Hg]C(=O)c1cc2ccccc2s1"  # benzothiophene derivative

result = coaf.coaf_conditional_orientational_similarity(a, b, radius=3)
print(f"S_C = {result['S_C']:.4f}")
print(f"S_O = {result['S_orient']:.4f}")
print(f"Shared connectivity features = {result['n_shared_C']}")
```

Expected output with the supplied implementation:

```text
S_C = 0.2000
S_O = 1.0000
Shared connectivity features = 10
```

For many pairwise comparisons, calculate features **once per molecule** and then reuse them:

```python
fa = coaf.coaf_paired_orientation_features(a, radius=3)
fb = coaf.coaf_paired_orientation_features(b, radius=3)
result = coaf.conditional_orientational_similarity(fa, fb)
```

The returned dictionary also provides feature-support counts (`n_shared_C`, `n_union_C`, `n_orient_match`, and `n_orient_union`).

## Datasets and manuscript analyses

| Notebook | Dataset | Purpose / manuscript section |
|---|---|---|
| `01_similarity_retention.ipynb` | `SMILES_1aa.csv` | Similarity retention after attaching building blocks to common scaffolds (Section 3.3) |
| `02_two_component_similarity.ipynb` | `Combinatorial_FS_DEL.csv` | Prediction of similarities between two-building-block products (Section 3.3) |
| `03b_matched_attachment_positions.ipynb` | `heterocycles.csv` | Attachment-position versus chemical-change sensitivity (Section 3.4) |
| `04_matched_topology_benchmark.ipynb` | `LibraryComparison.csv` | Chemically matched libraries with different attachment topologies (Section 3.5) |
| `06_conditional_orientation_heterocycles.ipynb` | `heterocycles.csv` | Conditional connectivity/orientation analysis of matched pairs (Section 3.6; Figure 5) |
| `05_unrestricted_nearest_neighbors_SC_SO.ipynb` | `heterocycles.csv` | Unrestricted top-five nearest-neighbor retrieval and evaluation (Section 3.7; Table 4) |

`heterocycles.csv` contains 241 rooted fused heteroaromatic structures in the analysis. In the conditional paired-class analysis, Class A comprises structures with the same scaffold/substitution pattern but different carboxylic-acid attachment positions; Class B comprises structures with the same position designation but chemical changes elsewhere. The unrestricted nearest-neighbor analysis **does not constrain retrieval to these classes**.

### Reproducing the analyses

1. Install the dependencies and make sure `coaf.py`, `data/`, `notebooks/`, and `validation/` are available together in the repository.
2. Open the notebooks in JupyterLab. Verify that the active kernel can import the repository's `coaf.py` and locate the relevant dataset.
3. Execute the analyses using the settings recorded in each notebook. Independent notebooks can be run separately; to follow the manuscript, run **06 before 05** for Sections 3.6 and 3.7.
4. Review the notebook output tables and figures and compare them with the manuscript and Supporting Information.

**Working-directory caveat:** Notebook 06 currently uses `ROOT = Path.cwd()` and imports `coaf` directly, so its kernel must run with the **repository root as the working directory**. If the kernel instead starts inside `notebooks/`, add `%cd ..` as the *first cell* before its imports, or explicitly configure the kernel to use the repository root. Notebook 05 contains project-folder detection and an optional GitHub-cache fallback; for reliable local reproducibility, use a complete local checkout.

The notebooks write results to `results/`, and notebook 06 also exports figures to `figures/`. Specific file names and random seeds are defined in the corresponding notebook. Notebook 06 can optionally export one vector molecular-structure panel to PDF with `cairosvg`; SVG export works without that optional package.

## Interpretation and limitations

- A higher fingerprint similarity is not, by itself, evidence of improved biological activity or better ligand binding.
- `S_O` measures agreement of root-relative *graph directions among shared connectivity features*, not three-dimensional substituent orientation.
- Interpretation of `S_O` becomes less robust when only a small number of features are shared.
- Stereochemistry, conformational flexibility, and pharmacophoric features are not explicitly encoded in the current COAF and POAF implementations.
- The nearest-neighbor experiment evaluates the selected neighbors using COAF-derived `S_C` and `S_O`; this evaluation is not independent of the COAF representation.

## Citation and license

If you use the code or datasets, please cite the associated manuscript:

> Franzini, R. M. *Orientation-Aware Molecular Fingerprints and Orientational Similarity*. Manuscript prepared for *Molecular Informatics*. Publication details forthcoming.

The repository is distributed under the **MIT License** (see [`LICENSE`](LICENSE)).
