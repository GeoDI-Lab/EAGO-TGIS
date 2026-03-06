import math
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.utils import add_self_loops

from .module import EAGO

warnings.filterwarnings('ignore')


class EAGONet(nn.Module):
    def __init__(self, node_input_dim, node_hidden_dims, edge_input_dim, edge_hidden_dims, dropout_rate, gnn_type):
        """
        Initialize the EAGONet model.

        Args:
            node_input_dim (int): Input dimension for node features.
            node_hidden_dims (list): List of hidden dimensions for node GNN layers.
            edge_input_dim (int): Input dimension for edge features.
            edge_hidden_dims (list): List of hidden dimensions for edge NN layers.
            dropout_rate (float): Dropout rate.
            gnn_type (str): Type of GNN ('GCN' or 'GAT').
            edge_nn: Edge neural network class.
        """
        super(EAGONet, self).__init__()
        self.node_hidden_dims = node_hidden_dims
        self.edge_hidden_dims = edge_hidden_dims
        self.p = dropout_rate
        self.gnn_type = gnn_type
        self.add_self_loops = True

        self.EAGO_lists = nn.ModuleList()

        # Create layers for edge and node processing
        for i in range(len(edge_hidden_dims)):
            edge_in_dim = edge_input_dim if i == 0 else edge_hidden_dims[i - 1]
            node_in_dim = node_input_dim if i == 0 else self.node_hidden_dims[i - 1]

            self.EAGO_lists.append(EAGO(node_in_channels=node_in_dim, node_hidden_channels=self.node_hidden_dims[i], edge_in_channels=edge_in_dim, edge_hidden_channels=edge_hidden_dims[i], gnn_type=self.gnn_type))


        self.final_linear_node = nn.Linear(node_hidden_dims[-1], 1)
        #self.final_linear_edge = nn.Linear(in_features=edge_hidden_dims[-1], out_features=1)


    def forward(self, node_input_x, edge_input_x, adjacency_index):
        """
        Forward pass of the model.

        Args:
            node_input_x (Tensor): Input node features.
            edge_input_x (Tensor): Input edge features.
            adjacency_index (Tensor): Adjacency index.

        Returns:
            Tensor: Generated scores.
        """
        edge_features = edge_input_x
        node_features = node_input_x

        # Pass through the encoder layers
        for EAGO in self.EAGO_lists:
            node_features, edge_features = EAGO(node_features, edge_features, adjacency_index)

        # decoder layer
        checkin_regression = self.final_linear_node(node_features).squeeze(-1) + torch.sum(self.final_linear_edge(edge_features).squeeze(-1), dim=0)

        return checkin_regression
