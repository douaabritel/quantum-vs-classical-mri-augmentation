# Quantum vs. Classical Data Augmentation for Brain Tumor MRI Classification

Capstone project (EGR 4402, Spring 2026), Al Akhawayn University.
Author: Douaa Britel. Supervisor: Dr. Lamiae Bouanane.

## What this project does
It tests whether synthetic MRI images made with a hybrid quantum-classical generator can help a small CNN classify brain tumors (glioma, meningioma, pituitary, no tumor) when real training data is scarce. The quantum generator is compared with no augmentation and with a classical DCGAN.

![Comparison figure for the MRI augmentation experiments](figures/final_four_condition_comparison__diversity_.png)

At 200 real training images per class, quantum augmentation reached 80.69% test accuracy in one run. Across three seeds, none of the tested augmentation methods reliably improved on the tuned CNN baseline.

## Method in short
- **Encoders:** PCA, Kernel PCA, convolutional autoencoder, VAE (8-dim latent, scaled to [0, pi]).
- **Quantum generator:** 8-qubit variational circuit (Hadamard init, 3 layers of RY + CNOT chain, 24 parameters), COBYLA 150 steps, Qiskit 1.0.2 + Aer 0.14.2, 1024 shots.
- **Generation:** each synthetic latent is anchored to a real latent, then decoded to an image.
- **Ensemble variant:** K-Means (k=5) per class, one circuit per centroid.
- **Classifier:** small CNN (3 conv blocks, BatchNorm, Dropout 0.3), Adam, 50 epochs.
- **Dataset:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (Kaggle, CC BY 4.0). Not included in this repo.

## Results (test accuracy)
| Setting | Baseline | DCGAN | VQC + PCA | VQC + AE (single) | VQC + AE (ensemble) |
|---|---|---|---|---|---|
| Full data | 89.94 | 89.62 | 88.88 | n/a | n/a |
| 200 per class, one seed | 76.56 | 77.06 | 75.69 | 79.87 | 80.69 |
| 400 per class, one seed | 83.13 | 83.69 | n/a | 84.06 | n/a |
| 200 per class, 3 seeds (mean ± std) | 79.88 ± 0.47 | 79.92 ± 0.92 | n/a | 78.87 ± 0.62 | 78.81 ± 0.28 |

### How to read these numbers honestly
- **Over 3 seeds, no augmentation method reliably beats the tuned baseline.** The differences are within noise.
- The single-seed peaks (79.87, 80.69) are optimistic. Configurations were chosen using test accuracy.
- The 80.69 ensemble result did not reproduce in a later run (77.44).
- The 76.56 single-seed baseline used an older, simpler CNN. The 3-seed baseline (79.88) used the improved CNN, so the two baselines are not directly comparable.
- This is a simulation on a classical computer. No quantum hardware advantage is claimed.

## Repository layout
| Folder | Notebooks |
|---|---|
| `01_preprocessing/` | `01_preprocessing_eda` |
| `02_baseline/` | `02_cnn_baseline` (full data), `02b_cnn_baseline_scarce` |
| `03_dcgan/` | `03_dcgan_augmentation`, `03b_dcgan_scarce` |
| `04_quantum/` | `04_quantum_generator`, `04b_quantum_scarce`, `04c_quantum_autoencoder`, `04d_encoding_comparison`, `04e_ensemble_vqc` |
| `05_multiseed/` | `05a` baseline, `05b` DCGAN, `05c` VQC+AE single, `05d` VQC+AE ensemble (seeds 42, 123, 2026) |
| `figures/` | figure generation notebook and final comparison figure |
| `docs/` | presentation |

## Reproduce the three-seed comparison

Open either notebook in Google Colab with a GPU runtime. Both use 200 real training images per class and seeds 42, 123, and 2026.

| Notebook | What it runs | Output |
|---|---|---|
| [CNN baseline](05_multiseed/05a_multiseed_baseline.ipynb) | Trains the CNN on real images only. | `05a_results.json` |
| [Quantum ensemble](05_multiseed/05d_multiseed_vqc_ensemble.ipynb) | Generates synthetic training images with an autoencoder and an ensemble of variational quantum circuits, then trains the CNN. | `05d_results.json` |

1. Download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle in your browser and upload the ZIP to the Colab session as `/content/brain-tumor-mri-dataset.zip`. This keeps Kaggle credentials out of the notebooks.
2. For the quantum notebook, run its dependency installation cell and restart the Colab session when prompted. Upload the ZIP after restarting if the session cleared it.
3. Skip the notebook's Kaggle download cell. In a new code cell, extract the uploaded archive with `!unzip -q /content/brain-tumor-mri-dataset.zip -d /content/archive`. The notebooks expect `Training/` and `Testing/` directly under `/content/archive/`.
4. Run the remaining cells. The final cell downloads a JSON file with per-seed results and the mean and standard deviation for accuracy, macro F1, glioma recall, and meningioma recall.

## Reproducibility notes
- Notebooks `02b`, `03b`, `04b`, `04c` were run at both 200 and 400 images per class by editing a single setting. Check the `REAL_PER_CLASS` value in each.
- Model weights (`.pth`) and the dataset are excluded via `.gitignore`.

## License and data
Code: add a license of your choice (for example MIT). Data: CC BY 4.0, credit Masoud Nickparvar.
