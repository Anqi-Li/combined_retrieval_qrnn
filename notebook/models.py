"""

Machine learning model for GMI Retrievals.
"""
from torch import nn

from quantnn.models.pytorch.encoders import SpatialEncoder
from quantnn.models.pytorch.decoders import SpatialDecoder
from quantnn.models.pytorch.fully_connected import MLP, FullyConnectedBlock
#import quantnn.models.pytorch.torchvision as blocks
from torch import nn
import torch
from quantnn.models.pytorch.common import PytorchModel, activations
import numpy as np


class GMIModel(PytorchModel, nn.Module):
    """
    A fully-connected neural network model for ICI retrievals.
    """

    def __init__(
        self,
        n_inputs,
        n_outputs,
        n_layers,
        width,
        activation=nn.ReLU,
        batch_norm=False,
        skip_connections=False,
    ):
        """
        Create a fully-connect neural network model.

        Args:
            n_inputs: The number of input features to the network.
            n_outputs: The number of outputs of the model.
            layers: The number of hidden layers in the model.
            width: The number of neurons in the hidden layers.
            activation: The activation function to use in the hidden
                  layers.
            batch_norm: Whether to include a batch-norm layer after
                 each hidden layer.
        """
        self.skips = skip_connections

        super().__init__()
        nn.Module.__init__(self)

        if isinstance(activation, str):
            activation = activations[activation]

        nominal_width = width
        if self.skips:
            nominal_width = (nominal_width - n_inputs) // 2

        n_in = n_inputs
        n_out = nominal_width

        modules = []
        for i in range(n_layers):
            modules.append(
                FullyConnectedBlock(n_in, n_out, activation, batch_norm=batch_norm)
            )
            if self.skips:
                if i == 0:
                    n_in = n_out + n_inputs
                else:
                    n_in = 2 * n_out + n_inputs
            else:
                n_in = n_out

        #modules.append(nn.Linear(n_in, n_outputs))
        #self.mods = nn.ModuleList(modules)
        
        # Modify to output two sets of quantiles
        print(len(n_outputs))
        modules.append(nn.Linear(n_in, sum(n_outputs)))

        self.mods = nn.ModuleList(modules)
        
        self.n_variables = len(n_outputs)

    def forward(self, x):
        """Propagate input through network."""

        y_p = []
        y_l = self.mods[0](x)
        

        for layer in self.mods[1:]:
            if self.skips:
                y = torch.cat(y_p + [y_l, x], 1)
                y_p = [y_l]
            else:
                y = y_l
            y_l = layer(y)
            
        #print(y_l.shape)
        
        # Split the output into two tensors
        #out1 = y_l[:, :self.quantiles1]
        #out2 = y_l[:, self.quantiles1:]
        if self.n_variables > 1:
            out = y_l.view(y_l.shape[0], -1, self.n_variables)
        else:
            out = y_l
        #return out1, out2

        return out
