import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

def INF(B, H, W):
    """
    Generate a tensor filled with negative infinity values to mask the diagonal elements.
    
    Args:
        B (int): Batch size.
        H (int): Height of the input feature map.
        W (int): Width of the input feature map.
    
    Returns:
        Tensor: A tensor of shape (B*W, H, H) filled with -inf along the diagonal.
    """
    return -torch.diag(torch.tensor(float("inf")).cuda().repeat(H), 0).unsqueeze(0).repeat(B * W, 1, 1)

class E2E_Aggregation(nn.Module):
    def __init__(self, in_channels, out_channels, gated=False):
        """
        Initialize the Edge-to-Edge (E2E) Aggregation module.
        This module performs attention-based feature aggregation between edges in a feature map.
        It uses a criss-cross attention mechanism to capture long-range dependencies both horizontally and vertically.

        The module works by:
        1. Projecting input features into query, key and value spaces
        2. Computing attention scores between edges in both horizontal and vertical directions
        3. Using these attention scores to aggregate features across edges
        4. Combining the aggregated features with the input th`rough a learnable weight (gamma)

        Args:
            in_channels (int): Number of input channels. The query and key projections will reduce this 
                             to in_channels/8 while value projection maintains the same dimensionality.
        """
        super(E2E_Aggregation, self).__init__()
        self.query_conv = nn.Conv2d(in_channels, out_channels//8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, out_channels//8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.reverse_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.INF = INF
        self.gated = gated

        if gated:
            self.gated_conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        else:
            self.gamma = nn.Parameter(torch.zeros(1))


    def forward(self, x):
        """
        Forward pass of the Edge-to-Edge (E2E) Aggregation module.

        The process involves:
        1. Reshaping input tensor and generating Q,K,V projections
        2. Computing attention scores:
           - Horizontal attention between pixels in each row
           - Vertical attention between pixels in each column
        3. Applying softmax to normalize attention scores
        4. Using attention scores to aggregate value features
        5. Combining aggregated features with input through learnable gamma parameter

        Args:
            x (Tensor): Input tensor of shape (C, H, W) representing a feature map
                       C: channels, H: height, W: width
        
        Returns:
            Tensor: Output tensor of shape (C, H, W) with aggregated edge features
        """
        x = x.permute(2, 0, 1).unsqueeze(0)
        b, c, h, w = x.size()
        
        # Generate Q, K, V
        proj_query = self.query_conv(x)  # [b, c', h, w]
        # [b, w, c', h] --> [b*w, c', h] --> [b*w, h, c']
        proj_query_h = proj_query.permute(0, 3, 1, 2).contiguous().view(b*w, -1, h).permute(0, 2, 1)
        # [b, h, c', w] --> [b*h, c', w] --> [b*h, w, c']
        proj_query_w = proj_query.permute(0, 2, 1, 3).contiguous().view(b*h, -1, h).permute(0, 2, 1)

        proj_key = self.key_conv(x) # [b, c', h, w]
        # [b, w, c', h] --> [b*w, c', h]
        proj_key_h = proj_key.permute(0, 3, 1, 2).contiguous().view(b*w, -1, h)        
        # [b, h, c', w] --> [b*h, c', w]
        proj_key_w = proj_key.permute(0, 2, 1, 3).contiguous().view(b*h, -1, w)        


        proj_value = self.value_conv(x) # [b, c, h, w]
        # [b, w, c, h] --> [b*w, c, h]
        proj_value_h = proj_value.permute(0, 3, 1, 2).contiguous().view(b*w, -1, h)        
        # [b, h, c, w] --> [b*h, c, w]
        proj_value_w = proj_value.permute(0, 2, 1, 3).contiguous().view(b*h, -1, w)     
        
        # [b*w, h, c'] * [b*w, c', h] --> [b*w, h, h] --> [b, w, h, h] --> [b, h, w, h]
        energy_h = (torch.bmm(proj_query_h, proj_key_h) + self.INF(b, h, w)).view(b, w, h, h).permute(0, 2, 1, 3)
        # [b*h, w, c'] * [b*h, c', w] --> [b*h, w, w] --> [b, h, w, w]
        # energy_w = (torch.bmm(proj_query_w, proj_key_w) + self.INF(b, w, h)).view(b, h, w, w)
        energy_w = torch.bmm(proj_query_w, proj_key_w).view(b, h, w, w)
        # Attention map
        concate = F.softmax(torch.concat([energy_h, energy_w], dim=3))
        # [b, h, w, h] --> [b, w, h, h] --> [b*w, h, h]
        attention_h = concate[:, :, :, 0:h].permute(0, 2, 1, 3).contiguous().view(b*w, h, h)
        attention_w = concate[:, :, :, h:h+w].contiguous().view(b*h, w, w)
        # Contextual information
        # [b * w, h, c] * [b*w, h, h] --> [b w, c, h] --> [b, c, h, w]
        out_h = torch.bmm(proj_value_h, attention_h.permute(0, 2, 1)).view(b, w, -1, h).permute(0, 2, 3, 1)
        out_w = torch.bmm(proj_value_w, attention_w.permute(0, 2, 1)).view(b, h, -1, w).permute(0, 2, 1, 3)
        
        # Combine with input and reverse edge
        reverse_x = self.reverse_conv(x).squeeze(0).permute(0, 2, 1).unsqueeze(0)  # [1, C, W, H]

        if self.gated:
            gate = self.gated_conv(x)
            out = gate * (out_h + out_w + reverse_x) + proj_value
        else:
            out = self.gamma * (out_h + out_w + reverse_x) + proj_value
        out = out.squeeze(0).permute(1, 2, 0)
        
        # return F.relu(out)
        return out

class EAGO(nn.Module):
    """
    Edge-Aware Graph Operation (EAGO) module that performs edge and node feature aggregation and fusion.
    This module combines Edge-to-Edge (E2E), Edge-to-Node (E2N), and Node-to-Node (N2N) operations.
    """

    def __init__(self, node_in_channels, node_hidden_channels, edge_in_channels, edge_hidden_channels, i_layer, observed_ratio):
        """
        Initialize the EAGO module.

        Args:
            node_in_channels (int): Number of input channels for node features
            node_hidden_channels (int): Number of hidden channels for node features
            edge_in_channels (int): Number of input channels for edge features  
            edge_hidden_channels (int): Number of hidden channels for edge features
        """
        super(EAGO, self).__init__()

        self.node_in_channels = node_in_channels
        self.node_hidden_channels = node_hidden_channels
        self.edge_in_channels = edge_in_channels
        self.edge_hidden_channels = edge_hidden_channels


        self.E2E_Aggregation = E2E_Aggregation(edge_in_channels, edge_hidden_channels)
        if self.gnn_type == "gcn":
            self.N2N_Aggregation_Max = GCNConv(in_channels=node_in_channels, out_channels=node_hidden_channels)
            self.N2N_Aggregation_Avg = GCNConv(in_channels=node_in_channels, out_channels=node_hidden_channels)
        else:
            self.N2N_Aggregation_Max = GATConv(in_channels=node_in_channels, out_channels=node_hidden_channels, heads=4, concat=False, edge_dim=1)
            self.N2N_Aggregation_Avg = GATConv(in_channels=node_in_channels, out_channels=node_hidden_channels, heads=4, concat=False, edge_dim=1)
        self.edge_mlp = nn.Linear(edge_in_channels, edge_hidden_channels)
        

        
    def forward(self, node_features, edge_features, edge_indices):
        """
        Forward pass of the EAGO module.

        Args:
            node_features (Tensor): Input node features
            edge_features (Tensor): Input edge features
            edge_index (Tensor): Graph connectivity in COO format

        Returns:
            tuple: Updated node features, edge features, max-pooled and average-pooled edge features
        """
        # Edge-to-Edge aggregation

        # edge_features_2d = self.e2e_aggregation(edge_features_2d)
        edge_features = F.leaky_relu(self.E2E_Aggregation(edge_features))

        # print(edge_features_1d.shape)
        # Edge-to-Node fusion using max and average pooling
        avg_edge_features, max_edge_features = self.E2N_Fusion(edge_features)
        if self.gnn_type == "gcn":
            max_node_features = F.leaky_relu(self.N2N_Aggregation_Max(x = node_features, edge_indices = edge_indices, edge_weight = max_edge_features))
            avg_node_features = F.leaky_relu(self.N2N_Aggregation_Avg(x = node_features, edge_indices = edge_indices, edge_weight = avg_edge_features))
        else:
            max_node_features = F.leaky_relu(self.N2N_Aggregation_Max(x = node_features, edge_index = edge_indices, edge_attr = max_edge_features))
            avg_node_features = F.leaky_relu(self.N2N_Aggregation_Avg(x = node_features, edge_index = edge_indices, edge_attr = avg_edge_features))
        node_features = max_node_features + avg_node_features
        
        edge_features = self.N2E_Fusion(node_features, edge_features, edge_indices, shape="2d")
        # edge_features_1d = self.N2E_Fusion(node_features, edge_features_1d, edge_indices[1], shape="1d")

        return node_features, edge_features    
        # return node_features, edge_features_2d
    

    def src_dest_select(self, edge_index, edge_features):
        """
        Select per-edge features from dense [N, N, 1] edge_features tensor using edge_index.

        Args:
            edge_index (LongTensor): [2, num_edges]
            edge_features (Tensor): [N, N, 1]

        Returns:
            Tensor: [num_edges, 1] edge features
        """
        src, dest = edge_index
        return edge_features[src, dest]  # shape: [num_edges, 1]

    def E2N_Fusion(self, edge_features):
        """
        Edge-to-Node fusion by computing both average and maximum of edge features.

        Args:
            edge_features (Tensor): Input edge features

        Returns:
            tuple: Max-pooled and average-pooled edge features
        """
        avg_edge_features = torch.mean(edge_features, dim=2).unsqueeze(-1)
        max_edge_features = torch.max(edge_features, dim=2)[0].unsqueeze(-1)

        # max_edge_features_1d = self.src_dest_select(edge_index, max_edge_features)
        # avg_edge_features_1d = self.src_dest_select(edge_index, avg_edge_features)

        return avg_edge_features, max_edge_features

    def N2E_Fusion(self, node_features, edge_features, edge_index, shape="2d"):
        """
        Node-to-Edge fusion by computing edge weights from node features.

        Args:
            node_features (Tensor): Input node features
            edge_features (Tensor): Input edge features

        Returns:
            Tensor: Updated edge features weighted by node similarity
        """
        if shape == "2d":
            edge_weight = torch.sigmoid(torch.mm(node_features, node_features.t()))
            return edge_weight.unsqueeze(-1) * edge_features +  edge_features
        elif shape == "1d":
            edge_weight = self.src_dest_select(edge_index, torch.sigmoid(torch.mm(node_features, node_features.t())))
            return edge_weight.unsqueeze(-1) * edge_features +  edge_features
        else:
            raise ValueError(f"Invalid shape: {shape}")