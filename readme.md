# EAGO: Edge-Attribute Graph Optimization Network

Official implementation of **EAGO**, a context-enhanced graph neural network operator designed for edge-to-edge learning, specifically optimized for human mobility and urban computing networks.

## 📖 Introduction

**EAGO** (Edge-Attribute Graph Optimization) addresses the limitations of conventional GNNs in handling rich edge attributes. While standard GNNs primarily propagate information between nodes, EAGO introduces a **context-enhanced operator** that treats edges as first-class citizens.

By utilizing a **Criss-Cross Attention** mechanism, the model captures long-range spatial dependencies between flows (edges) while maintaining computational efficiency, making it ideal for tasks like Origin-Destination (OD) flow prediction.

## 📂 Repository Structure

```text
EAGO/
├── main_flow.py           # Training script for Population Flow/OD Prediction
├── main_checkin.py        # Training script for Check-in Behavior Analysis
├── Optim.py               # Custom optimizer with gradient clipping & scheduler
├── models/
│   ├── module.py          # Core EAGO Operator (E2E, E2N, N2E logic)
│   ├── model_flow.py      # EAGONet architecture for flow regression
│   └── model_checkin.py   # EAGONet architecture for node-level check-in tasks
└── utils/
    └── utils_metrics.py   # Spatial metrics: CPC, JSD, NRMSE, Spearman

```

---

## 🛠 Methodology: The EAGO Operator

The core contribution lies in `models/module.py`, which implements a tri-directional fusion strategy:

1. **Edge-to-Edge (E2E) Aggregation**: Uses a criss-cross attention map to let every edge "attend" to other edges in the same row/column of the adjacency matrix, capturing global flow contexts.
2. **Edge-to-Node (E2N) Fusion**: Aggregates surrounding flow intensities to update regional (node) characteristics.
3. **Node-to-Edge (N2E) Fusion**: Refines flow predictions based on the semantic similarity of the origin and destination nodes.

---

## 🚀 Quick Start

### Installation

```bash
pip install torch torch-geometric numpy pandas scipy scikit-learn

```

### Data
Please download the checkpoint data via https://figshare.com/s/68ff5716b6106be564bd

### Usage

To train the model for **Human Mobility Flow Generation**:

```bash
python main_flow.py --gnn_type GCN --epochs 500 --batch_size 64

```

To train the model for **Check-in Prediction**:

```bash
python main_checkin.py --gnn_type GAT --lr 0.001

```

---

## 📊 Evaluation Metrics

The framework includes standard geographical interaction metrics:

* **CPC (Common Part of Commuters)**: Measures the overlap between predicted and observed flows.
* **JSD (Jensen-Shannon Distance)**: Evaluates the similarity between spatial distributions.
* **NRMSE**: Normalized Root Mean Square Error for regression accuracy.

---

## 📜 Citation

If you find this work useful for your research, please cite:

```bibtex
@article{wang2025context,
  title={A Context-Enhanced Graph Neural Network Operator for Edge-to-Edge Learning in Human Mobility Networks},
  author={Wang, Sheng and Zhu, Di},
  journal={Transactions in GIS},
  volume={29},
  number={7},
  pages={e70154},
  year={2025},
  publisher={Wiley Online Library}
}

```

---

*Maintained by the authors of "A Context-Enhanced Graph Neural Network Operator..."*