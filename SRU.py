import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, ch_in, ch_out, k_size=3, stride=1, padding=1, bias=True):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=k_size, stride=stride, padding=padding, bias=bias),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class SRUCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, backnet):
        super(SRUCell, self).__init__()
        self.input_dim = in_channels
        self.hidden_dim = hidden_channels
        self.update_gate = backnet 

    def forward(self, input_tensor, cur_state):
        h_cur = cur_state
        x_in = input_tensor
        update = torch.sigmoid(self.update_gate(x_in))
        x_out = torch.tanh(self.update_gate(x_in)) 
        h_new = h_cur + x_out * (1 - update)
        return h_new

    def init_hidden(self, b, h, w, device):
        return torch.zeros(b, self.hidden_dim, h, w, device=device)


class SRU(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers, batch_first=False, backnet=None):
        super(SRU, self).__init__()
        hidden_channels = self._extend_for_multilayer(hidden_channels, num_layers)
        self.input_dim = in_channels
        self.hidden_dim = hidden_channels
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.backnet = backnet
        self.conv = ConvBlock(64, 32)

        self.cell_list = nn.ModuleList([
            SRUCell(
                in_channels=self.input_dim if i == 0 else self.hidden_dim[i - 1],
                hidden_channels=self.hidden_dim[i],
                backnet=self.backnet
            ) for i in range(self.num_layers)
        ])

    def forward(self, input_tensor, hidden_state=None):
        if not self.batch_first:
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4) 

        if hidden_state is not None:
            raise NotImplementedError()
        else:
            b, _, _, h, w = input_tensor.shape
            hidden_state = self._init_hidden(b, h, w, input_tensor.device)

        cur_layer_input = input_tensor

        for layer_idx in range(self.num_layers):
            h = hidden_state[layer_idx]
            output_inner = []
            for t in range(input_tensor.size(1)):
                h = self.cell_list[layer_idx](input_tensor=cur_layer_input[:, t, :, :, :], cur_state=h)
                output_inner.append(h)

            output_inner[0] = self.conv(output_inner[0])
            cur_layer_input = torch.stack(output_inner, dim=1)

        return cur_layer_input[:, -1, :, :, :], hidden_state[-1]

    def _init_hidden(self, b, h, w, device):
        return [self.cell_list[i].init_hidden(b, h, w, device) for i in range(self.num_layers)]

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        return [param] * num_layers if not isinstance(param, list) else param
