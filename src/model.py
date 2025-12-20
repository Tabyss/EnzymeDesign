import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from src.config import HIDDEN_DIM, OUTPUT_DIM

class EnzymeGNN_Large(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM):
        super().__init__()
        # Layer 1: Input -> Hidden
        self.conv1 = GCNConv(input_dim, hidden_dim)
        # Layer 2: Hidden -> Hidden (Deep Reasoning)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        # Layer 3: Hidden -> Hidden
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        
        # Output Layer: Hidden -> 20 Asam Amino
        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x, edge_index, batch):
        # Block 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        # Block 2
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        # Block 3
        x = self.conv3(x, edge_index)
        x = F.relu(x)

        # Classifier
        out = self.classifier(x)
        return out