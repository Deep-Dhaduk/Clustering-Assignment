# Clustering Assignments Collection

This repository contains a collection of Jupyter Notebooks demonstrating various clustering algorithms and techniques, ranging from basic implementations from scratch to advanced applications using Large Language Model (LLM) embeddings for multi-modal data.

## Assignments Overview

The assignments are organized alphabetically:

| File | Algorithm | Dataset | Description |
|------|-----------|---------|-------------|
| **a_kmeans_scratch.ipynb** | K-Means (From Scratch) | MNIST | Implementation of the K-Means algorithm from scratch without using sklearn's implementation. |
| **b_hierarchical.ipynb** | Hierarchical (Agglomerative) | Fashion MNIST | Demonstrates hierarchical clustering and dendrogram visualization. |
| **c_gmm.ipynb** | Gaussian Mixture Models (GMM) | Beans | Uses GMM for clustering and visualizes the probability distributions. |
| **d_dbscan_pycaret.ipynb** | DBSCAN (via PyCaret) | Glass Identification | Utilizes the PyCaret low-code library to implement density-based clustering. |
| **e_anomaly_pyod.ipynb** | Isolation Forest (via PyOD) | Wine Quality | Applies anomaly detection techniques to identify outliers in tabular data. |
| **f_timeseries_clustering.ipynb** | Time Series K-Means (DTW) | Trace (UCR Archive) | Clusters time series data using Dynamic Time Warping (DTW) as a distance metric. |
| **g_document_clustering.ipynb** | K-Means with SBERT | 20 Newsgroups | Clusters text documents using state-of-the-art sentence embeddings (`sentence-transformers`). |
| **h_image_clustering.ipynb** | K-Means with ImageBind | CIFAR-10 | Clusters images using vision embeddings extracted from the multimodal ImageBind model. |
| **i_audio_clustering.ipynb** | K-Means with ImageBind | ESC-50 (Samples) | Clusters audio clips using audio embeddings extracted from the multimodal ImageBind model. |

## Installation & Requirements

To run these notebooks, you will need a Python environment with the following key libraries installed.

### General Dependencies
```bash
pip install numpy pandas matplotlib scikit-learn datasets
```

### Specialized Libraries
*   **PyCaret** (for Assignment D): `pip install pycaret`
*   **PyOD** (for Assignment E): `pip install pyod`
*   **Tslearn** (for Assignment F): `pip install tslearn`
*   **Sentence Transformers** (for Assignment G): `pip install sentence-transformers`

### ImageBind Dependencies (Assignments H & I)
Assignments H and I require the ImageBind model and PyTorch. A GPU is recommended.
```bash
pip install torch torchvision torchaudio
pip install git+https://github.com/facebookresearch/ImageBind.git
```

## Usage

1.  Clone this repository.
2.  Install the required dependencies.
3.  Open the desired notebook in VS Code or Jupyter Lab.
4.  Run the cells sequentially.

**Note:** Some notebooks (H and I) download pretrained models and may require significant disk space and GPU memory.
