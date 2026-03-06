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

def diag_flatten_function(matrix):
    """
    Extracts the upper triangular part of the matrix, excluding the diagonal.
    """
    mask = torch.triu(torch.ones_like(matrix), diagonal=1).bool()
    return torch.masked_select(matrix, mask)

def remove_diag_and_flatten(tensor):
    """
    Removes the diagonal elements from a 2D tensor and flattens the remaining elements into a 1D vector.

    Args:
        tensor (torch.Tensor): The input 2D tensor.

    Returns:
        torch.Tensor: A flattened 1D tensor excluding the diagonal elements.
    """
    # Create a mask to exclude diagonal elements
    mask = ~torch.eye(tensor.size(0), dtype=bool)

    # Use the mask to filter out the diagonal elements
    off_diag_elements = tensor[mask]

    # Flatten the remaining elements
    flattened_elements = off_diag_elements.flatten()

    return flattened_elements

class DistMultDecoder(nn.Module):
    def __init__(self, embedding_dim, graph_undirected=True):
        """
        Initialize the DistMult Decoder module.

        Args:
            embedding_dim (int): Dimension of the embeddings.
            graph_undirected (bool): If True, use undirected graph settings.
        """
        super(DistMultDecoder, self).__init__()
        self.embedding_dim = embedding_dim
        self.graph_undirected = graph_undirected

        if graph_undirected:
            self.weight = nn.Parameter(torch.Tensor(embedding_dim))
            nn.init.uniform_(self.weight, a=-0.1, b=0.1)  # Initialize weights uniformly
        else:
            self.source_weight = nn.Parameter(torch.Tensor(embedding_dim))
            self.target_weight = nn.Parameter(torch.Tensor(embedding_dim))
            nn.init.uniform_(self.source_weight, a=-0.1, b=0.1)  # Initialize source weights uniformly
            nn.init.uniform_(self.target_weight, a=-0.1, b=0.1)  # Initialize target weights uniformly

    def forward(self, z):
        """
        Forward pass to compute scores using DistMult.

        Args:
            z (Tensor): Input embeddings of shape (num_nodes, embedding_dim).
        
        Returns:
            Tensor: Scores for each pair of nodes.
        """
        if self.graph_undirected: 
            scores = torch.matmul(z * self.weight, z.T)  # Compute scores for undirected graph
        else:
            scores = torch.matmul(z * self.source_weight, (z * self.target_weight).T)  # Compute scores for directed graph
        return scores

    def generate(self, z):
        """
        Generate scores using the forward method.

        Args:
            z (Tensor): Input embeddings of shape (num_nodes, embedding_dim).
        
        Returns:
            Tensor: Generated scores.
        """
        return self.forward(z)

class EAGONet(nn.Module):
    def __init__(self, node_input_dim, node_hidden_dims, edge_input_dim, edge_hidden_dims, dropout_rate, gnn_type="gcn", graph_undirected=True):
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
        self.graph_undirected = graph_undirected

        self.EAGO_lists = nn.ModuleList()

        # Create layers for edge and node processing
        for i in range(len(edge_hidden_dims)):
            edge_in_dim = edge_input_dim if i == 0 else edge_hidden_dims[i - 1]
            node_in_dim = node_input_dim if i == 0 else self.node_hidden_dims[i - 1]

            self.EAGO_lists.append(EAGO(node_in_channels=node_in_dim, node_hidden_channels=self.node_hidden_dims[i], edge_in_channels=edge_in_dim, edge_hidden_channels=edge_hidden_dims[i], gnn_type=self.gnn_type))


        self.decoder = DistMultDecoder(embedding_dim=node_hidden_dims[-1], graph_undirected=self.graph_undirected)
        self.final_linear = nn.Linear(in_features=edge_hidden_dims[-1], out_features=1)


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
        if self.graph_undirected:
            generated_scores = diag_flatten_function(self.final_linear(edge_features).squeeze(-1))
        else:
            generated_scores = remove_diag_and_flatten(self.final_linear(edge_features).squeeze(-1)) + remove_diag_and_flatten(self.decoder.generate(node_features))

        return generated_scores
