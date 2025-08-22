import copy
import matplotlib
matplotlib.use('Agg')  # 使用非 GUI 后端来避免线程问题
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import os
import torch
from torch import nn
from torch.nn import LayerNorm, Linear, Dropout, Softmax
import torch.nn.functional as F
import math
from einops import rearrange
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

def img2windows(img, H_sp, W_sp):
    """
    Input: Image (B, C, H, W)
    Output: Window Partition (B', N, C)
    """
    B, C, H, W = img.shape
    img_reshape = img.view(B, C, H // H_sp, H_sp, W // W_sp, W_sp)
    img_perm = img_reshape.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(-1, H_sp* W_sp, C)
    return img_perm

def windows2img(img_splits_hw, H_sp, W_sp, H, W):
    """
    Input: Window Partition (B', N, C)
    Output: Image (B, H, W, C)
    """
    B = int(img_splits_hw.shape[0] / (H * W / H_sp / W_sp))

    img = img_splits_hw.view(B, H // H_sp, W // W_sp, H_sp, W_sp, -1)
    img = img.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return img

def gumbel_softmax(logits, tau=1, hard=False):
    """
    ST-gumple-softmax
    input: [*, n_class]
    return: flatten --> [*, n_class] an one-hot vector
    from https://github.com/ericjang/gumbel-softmax
    when we use torch.nn.functional.gumbel_softmax and set amp-opt-level==1, train failed(Gradient overflow always)
    """
    y = gumbel_softmax_sample(logits, tau)

    if not hard:
        return y

    shape = y.size()
    _, ind = y.max(dim=-1)
    y_hard = torch.zeros_like(y).view(-1, shape[-1])
    y_hard.scatter_(1, ind.view(-1, 1), 1)
    y_hard = y_hard.view(*shape)
    # Set gradients w.r.t. y_hard gradients w.r.t. y
    y_hard = (y_hard - y).detach() + y
    return y_hard

def gumbel_softmax_sample(logits, tau=1):
    y = logits + sample_gumbel(logits.size())
    return F.softmax(y / tau, dim=-1)

def sample_gumbel(shape, eps=1e-20):
    U = torch.rand(shape)
    U = U.cuda()
    return -torch.log(-torch.log(U + eps) + eps)

class Embeddings(nn.Module):
    """
    Construct the embeddings from patch, position embeddings.
    """

    def __init__(self, img_size, in_channels=64):
        super(Embeddings, self).__init__()

        n_patches = img_size * img_size
        self.patch_embeddings = nn.Conv2d(in_channels=in_channels, out_channels=64, kernel_size=3,
                                          stride=1, padding=1)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches + 1, 64))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 64))
        self.dropout = Dropout(0.5)
        self.act_fn = nn.ReLU()

    def forward(self, x):
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)

        x = self.patch_embeddings(x)
        x = x.flatten(2)
        x = x.transpose(-1, -2)
        x = torch.cat((cls_tokens, x), dim=1)

        embeddings = x + self.position_embeddings
        embeddings = self.dropout(embeddings)

        return embeddings

class Mlp(nn.Module):
    def __init__(self, encoder_dim):
        super(Mlp, self).__init__()
        self.fc1 = Linear(encoder_dim, encoder_dim)
        self.act_fn = nn.GELU()
        self.dropout1 = Dropout(0.5)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout1(x)
        return x

class Attentionbase(nn.Module):
    def __init__(self, encoder_dim):
        super(Attentionbase, self).__init__()
        self.num_attention_heads = 4
        self.attention_head_size = int(encoder_dim / self.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(encoder_dim, self.all_head_size)
        self.key = Linear(encoder_dim, self.all_head_size)
        self.value = Linear(encoder_dim, self.all_head_size)

        self.out = Linear(encoder_dim, encoder_dim)
        self.attn_dropout = Dropout(0.1)
        self.proj_dropout = Dropout(0.1)

        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):

        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states):
        mixed_query_layer = self.query(hidden_states)
        mixed_key_layer = self.key(hidden_states)
        mixed_value_layer = self.value(hidden_states)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        weights = attention_probs
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output, weights

class Block(nn.Module):
    def __init__(self, encoder_dim):
        super(Block, self).__init__()
        self.attention_norm = LayerNorm(encoder_dim, eps=1e-6)
        self.ffn_norm = LayerNorm(encoder_dim, eps=1e-6)
        self.ffn = Mlp(encoder_dim)
        self.attn = Attentionbase(encoder_dim)

    def forward(self, x):
        h = x
        x = self.attention_norm(x)
        x, weights = self.attn(x)
        x = x + h

        h = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = x + h
        return x, weights

class Part_Structure(nn.Module):
    def __init__(self, encoder_dim):
        super(Part_Structure, self).__init__()
        self.act_fn = nn.ReLU()
        self.dropout = Dropout(0.1)
        self.relative_coord_predictor = RelativeCoordPredictor()
        self.gcn = GCN(2, 32, encoder_dim, dropout=0.2)

    def forward(self, hidden_states, attention_map):
        B, C, H, W = attention_map.shape
        structure_info, basic_anchor, position_weight = self.relative_coord_predictor(
            attention_map)
        structure_info = self.gcn(structure_info, position_weight)

        for i in range(B):
            index = int(basic_anchor[i, 0] * H + basic_anchor[i, 1])
            hidden_states[i, 0] = hidden_states[i, 0] + structure_info[i, index, :]

        return hidden_states


class Part_Attention(nn.Module):
    def __init__(self):
        super(Part_Attention, self).__init__()

    def forward(self, x):
        last_map = x[0]
        last_map = last_map[:, :, 0, 1:]
        B, C = last_map.size(0), last_map.size(1)
        patch_num = last_map.size(-1)
        H = patch_num ** 0.5
        H = int(H)
        attention_map = last_map.view(B, C, H, H)

        return attention_map


class Encoder(nn.Module):
    def __init__(self, encoder_dim, depth):
        super(Encoder, self).__init__()
        self.attention_norm = LayerNorm(encoder_dim, eps=1e-6)
        self.layer = nn.ModuleList()
        for _ in range(depth):
            layer = Block(encoder_dim)
            self.layer.append(copy.deepcopy(layer))
        self.part_select = Part_Attention()
        self.part_layer = Block(encoder_dim)
        self.part_norm = LayerNorm(encoder_dim, eps=1e-6)
        self.part_structure = Part_Structure(encoder_dim)

    def forward(self, hidden_states):
        for i, layer in enumerate(self.layer):
            hidden_states, weights = layer(hidden_states)

            temp_weight = []
            temp_weight.append(weights)
            a_map = self.part_select(temp_weight)
            hidden_states = self.part_structure(hidden_states, a_map)
            hidden_states = self.part_norm(hidden_states)

        return hidden_states


class BaseFeatureExtraction(nn.Module):
    def __init__(self, encoder_dim, depth):
        super(BaseFeatureExtraction, self).__init__()
        self.encoder = Encoder(encoder_dim, depth)

    def forward(self, input):
        part_encoded = self.encoder(input)
        # print(hid.shape)
        return part_encoded


class InvertedResidualBlock(nn.Module):
    def __init__(self, inp, oup, expand_ratio):
        super(InvertedResidualBlock, self).__init__()
        hidden_dim = int(inp * expand_ratio)
        self.bottleneckBlock = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, bias=False),
            # nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.ReflectionPad2d(1),
            nn.Conv2d(hidden_dim, hidden_dim, 3, groups=hidden_dim, bias=False),
            # nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, bias=False),
            # nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        return self.bottleneckBlock(x)


class ECAAttention(nn.Module):

    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = x.unsqueeze(-1).permute(0, 2, 1)  # bs,1,c
        y = self.conv(y)  # bs,1,c
        y = self.sigmoid(y)  # bs,1,c
        out = x * y.squeeze(1)
        return out

class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class PVT2FFN(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.fc2(x)
        return x

class WindowFrequencyModulation(nn.Module):
    def __init__(self, dim, window_size):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.ratio = 1
        self.complex_weight = nn.Parameter(torch.cat(
            (torch.ones(self.window_size, self.window_size // 2 + 1, self.ratio * dim, 1, dtype=torch.float32), \
             torch.zeros(self.window_size, self.window_size // 2 + 1, self.ratio * dim, 1, dtype=torch.float32)),
            dim=-1))

    def forward(self, x, H, W, spatial_size=None):
        B, L, C = x.shape

        x = x.view(B, H, W, self.ratio * C)
        B, H, W, C = x.shape

        x = rearrange(x, 'b (w1 p1) (w2 p2) c -> b w1 w2 p1 p2 c', p1=self.window_size, p2=self.window_size)

        x = x.to(torch.float32)

        x = torch.fft.rfft2(x, dim=(3, 4), norm='ortho')

        weight = torch.view_as_complex(self.complex_weight)
        x = x * weight
        x = torch.fft.irfft2(x, s=(self.window_size, self.window_size), dim=(3, 4), norm='ortho')

        x = rearrange(x, 'b w1 w2 p1 p2 c -> b (w1 p1) (w2 p2) c ')

        x = x.view(B, -1, C)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

class Attention_Layer(nn.Module):
    def __init__(self,
        trans_dim,
        num_heads,
        mlp_ratio,
        drop_path=0.,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(trans_dim)
        self.norm2 = norm_layer(trans_dim)

        self.attn = Attention(trans_dim, num_heads)
        self.mlp = PVT2FFN(in_features=trans_dim, hidden_features=int(trans_dim * mlp_ratio))
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        trans_x = x.permute(0, 2, 3, 1) #（b,c,h,w）->(b,h,w,c)
        trans_x = rearrange(trans_x, 'b h w c -> b (h w) c')
        trans_x = trans_x + self.drop_path(self.attn(self.norm1(trans_x), H, W))
        trans_x = trans_x + self.drop_path(self.mlp(self.norm2(trans_x), H, W))
        trans_x = rearrange(trans_x, 'b (h w) c -> b h w c', h=H, w=W)
        x_out = trans_x.permute(0, 3, 1, 2)  # （b,h,w,c）->(b,c,h,w)
        return x_out

class FM_Layer(nn.Module):
    def __init__(self, trans_dim, window_size_fm, mlp_ratio, drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.trans_dim = trans_dim
        # 频率调制模块，用于增强窗口的特征学习能力
        self.fm = WindowFrequencyModulation(trans_dim, window_size_fm)
        # 定义两层的前馈神经网络 (Feed-Forward Network, FFN)，第一层将维度扩展4倍，第二层将其恢复到 dim，并使用 GELU 激活函数
        self.ffn = nn.Sequential(
            nn.Linear(trans_dim, 4 * trans_dim),
            nn.GELU(),
            nn.Linear(4 * trans_dim, trans_dim),
         )
        # 定义第二个归一化层
        self.norm2 = norm_layer(trans_dim)
        # 定义1*1卷积
        self.conv1_1 = nn.Conv2d(self.trans_dim, self.trans_dim, 1, 1, 0, bias=True)
        # 定义mlp层
        self.mlp = PVT2FFN(in_features=trans_dim, hidden_features=int(trans_dim * mlp_ratio))
        # 定义drop_path ，缓解过拟合
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
    def forward(self, x, x_size):
        H ,W = x_size
        b,c,h,w = x.shape
        trans_x = x.permute(0, 2, 3, 1) #（b,c,h,w）->(b,h,w,c)
        trans_x = self.norm2(trans_x)
        #trans_x = trans_x.permute(0, 3, 1, 2)
        trans_x = self.ffn(trans_x)
        trans_x = rearrange(trans_x, 'b h w c -> b (h w) c')
        x_ffn = self.fm(trans_x,H,W)
        x_ffn = self.norm2(x_ffn)
        x_ffn = self.drop_path(self.mlp(x_ffn,H,W))
        x_ffn = rearrange(x_ffn, 'b (h w) c -> b h w c',h=h,w=w)
        x_ffn = x_ffn.permute(0, 3, 1, 2) #（b,h,w,c）->(b,c,h,w)
        x_out = x + x_ffn
        # x_out = self.conv1_1(x_out)

        return x_out

class WindowAttention(nn.Module):
    def __init__(self, dim, idx, split_size=4, dim_out=None, num_heads=2, attn_drop=0., proj_drop=0., qk_scale=None,
                 position_bias=True):
        super().__init__()
        # 储存输入参数
        self.dim = dim
        self.dim_out = dim_out or dim
        self.split_size = split_size
        self.num_heads = num_heads
        self.idx = idx
        self.position_bias = position_bias
        # 每个头的维度，并根据维度计算缩放因子
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        # 根据idx参数为不同的注意分支设置不同的窗口尺寸
        if idx == 0:
            H_sp, W_sp = self.split_size * 2, self.split_size * 2
        elif idx == 1:
            H_sp, W_sp = self.split_size // 2, self.split_size // 2
        elif idx == 2:
            H_sp, W_sp = self.split_size // 2, self.split_size * 2
        elif idx == 3:
            H_sp, W_sp = self.split_size * 2, self.split_size // 2
        else:
            print("ERROR MODE", idx)
            exit(0)

        # # 消融1（没有LL）
        # if idx == 0:
        #     H_sp, W_sp = self.split_size * 2, self.split_size * 2
        # elif idx == 1:
        #     H_sp, W_sp = self.split_size // 2, self.split_size // 2
        # elif idx == 2:
        #     H_sp, W_sp = self.split_size // 2, self.split_size * 2
        # elif idx == 3:
        #     H_sp, W_sp = self.split_size // 2, self.split_size // 2
        # else:
        #     print("ERROR MODE", idx)
        #     exit(0)

        # 保存计算得到的窗口大小
        self.H_sp = H_sp
        self.W_sp = W_sp
        window_size = [H_sp, W_sp]
        self.attn_drop = nn.Dropout(attn_drop)
        self.window_size = window_size
        # 创建一个相对位置偏置表，用于存储每个头相对位置的偏置值，维度为 (2*H-1)*(2*W-1)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # 计算窗口内每个token的相对位置索引，并注册为缓冲区。用于在计算注意力时引入相对位置偏置信息。
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)
# 将输入 x 转换为窗口，输入 x 的形状为 (B, N, C)，其中 B 是批次大小，N 是总的token数量，C 是通道数。通过 img2windows 函数将图像按窗口大小 H_sp 和 W_sp 切分为窗口，输出每个窗口的查询、键、值向量。
    def im2win(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(-2, -1).contiguous().view(B, C, H, W)
        x = img2windows(x, self.H_sp, self.W_sp)
        x = x.reshape(-1, self.H_sp * self.W_sp, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        return x

    def forward(self, qkv, H, W, mask=None):
        """
        Input: qkv: (B, 3*L, C), H, W, mask: (B, N, N), N is the window size
        Output: x (B, H, W, C)
        """
        q, k, v = qkv[0], qkv[1], qkv[2]

        B, L, C = q.shape
        assert L == H * W, "flatten img_tokens has wrong size"

        # partition the q,k,v, image to window
        q = self.im2win(q, H, W)
        k = self.im2win(k, H, W)
        v = self.im2win(v, H, W)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)
        N = attn.shape[3]

        # use mask for shift window
        if mask is not None:
            nW = mask.shape[0]

            attn = attn.view(B, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = nn.functional.softmax(attn, dim=-1, dtype=attn.dtype)
        attn = self.attn_drop(attn)

        x = (attn @ v)
        x = x.transpose(1, 2).reshape(-1, self.H_sp * self.W_sp, C)  # B head N N @ B head N C

        # merge the window, window to image
        x = windows2img(x, self.H_sp, self.W_sp, H, W)  # B H' W' C

        return x

class TFD(nn.Module):

    def __init__(self, encoder_dim, num_heads,
                 window_size=2, window_size_fm=4, shift_size=1, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0.15, attn_drop=0., drop_path=0.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        # 保存输入参数到类的属性
        self.encoder_dim = encoder_dim
        self.num_heads = num_heads
        self.split_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        # 1*1卷积层
        self.conv1_1 = nn.Conv2d(self.encoder_dim, self.encoder_dim, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv2d(self.encoder_dim, self.encoder_dim, 1, 1, 0, bias=True)
        # 创建一个线性层，将输入 dim 映射到 dim*3，用于生成查询 (Q)、键 (K) 和值 (V)
        self.qkv = nn.Linear(encoder_dim, encoder_dim * 3, bias=qkv_bias)
        # 定义第一层归一化层，用于标准化输入
        self.norm1 = norm_layer(encoder_dim)
        # 定义了4个分支，用于分块处理不同的注意力机制
        self.branch_num = 4
        # 定义投影层，将处理后的特征维度映射回输入维度，并使用 dropout 防止过拟合
        self.proj = nn.Linear(encoder_dim, encoder_dim)
        self.proj_drop = nn.Dropout(drop)
        # 创建一个包含4个 WindowAttention 模块的 ModuleList，分别处理输入的不同部分（基于 branch_num 的分块处理）
        self.attns = nn.ModuleList([
            WindowAttention(
                encoder_dim // self.branch_num, idx=i,
                split_size=window_size, num_heads=num_heads // self.branch_num, dim_out=encoder_dim // self.branch_num,
                qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, position_bias=True)
            for i in range(self.branch_num)])

        self.conv11 = nn.Sequential(
            nn.Conv2d(self.encoder_dim, self.encoder_dim, 1, 1, 0),
            nn.BatchNorm2d(self.encoder_dim),
            nn.ReLU(),  # No effect on order
        )
        # 定义第二个归一化层
        self.norm2 = norm_layer(encoder_dim)

    def forward(self, x, x_size):
        x = self.proj(x)
        x = self.proj_drop(x)

        H, W = x_size
        B, L, C = x.shape
        assert L == H * W, "flatten img_tokens has wrong size"

        qkv = self.qkv(x).reshape(B, -1, 3, C).permute(2, 0, 1, 3)  # 3, B, HW, C

        if self.shift_size > 0:
            qkv = qkv.view(3, B, H, W, C)

            qkv0, qkv1, qkv2, qkv3 = qkv.chunk(4, 4)
            qkv_0 = torch.roll(qkv0, shifts=(-self.split_size, -self.split_size), dims=(2, 3))
            qkv_0 = qkv_0.view(3, B, L, C // 4)

            qkv_1 = torch.roll(qkv1, shifts=(-self.split_size // 4, -self.split_size // 4), dims=(2, 3))
            qkv_1 = qkv_1.view(3, B, L, C // 4)

            qkv_2 = torch.roll(qkv2, shifts=(-self.split_size // 4, -self.split_size), dims=(2, 3))
            qkv_2 = qkv_2.view(3, B, L, C // 4)

            qkv_3 = torch.roll(qkv3, shifts=(-self.split_size, -self.split_size // 4), dims=(2, 3))
            qkv_3 = qkv_3.view(3, B, L, C // 4)

            x1_shift = self.attns[0](qkv_0, H, W)
            x2_shift = self.attns[1](qkv_1, H, W)
            x3_shift = self.attns[2](qkv_2, H, W)
            x4_shift = self.attns[3](qkv_3, H, W)

            x1 = torch.roll(x1_shift, shifts=(self.split_size, self.split_size), dims=(1, 2))
            x2 = torch.roll(x2_shift, shifts=(self.split_size // 4, self.split_size // 4), dims=(1, 2))
            x3 = torch.roll(x3_shift, shifts=(self.split_size // 4, self.split_size), dims=(1, 2))
            x4 = torch.roll(x4_shift, shifts=(self.split_size, self.split_size // 4), dims=(1, 2))



            x1 = x1.view(B, L, C // 4)
            x2 = x2.view(B, L, C // 4)
            x3 = x3.view(B, L, C // 4)
            x4 = x4.view(B, L, C // 4)

        else:
            qkv0, qkv1, qkv2, qkv3 = qkv.chunk(4, 3)
            x1 = self.attns[0](qkv0, H, W).view(B, L, C // 4)
            x2 = self.attns[1](qkv1, H, W).view(B, L, C // 4)
            x3 = self.attns[2](qkv2, H, W).view(B, L, C // 4)
            x4 = self.attns[3](qkv3, H, W).view(B, L, C // 4)

        return x1,x2,x3,x4

class Block21(nn.Module):
    def __init__(self, encoder_dim, head_dim, window_size, window_size_fm,drop_path, type='S', norm_layer=nn.LayerNorm):
        super(Block21, self).__init__()
        self.trans_dim = encoder_dim
        self.head_dim = head_dim
        self.drop_path = drop_path
        self.type = type
        self.TFD_block = TFD(
            encoder_dim=encoder_dim,
            num_heads=head_dim,
            window_size=window_size,
            window_size_fm=window_size_fm,
            shift_size=0 if (type == 'W') else window_size // 2)
        # 定义第一层归一化层，用于标准化输入
        self.norm1 = norm_layer(encoder_dim)
        # 卷积
        self.conv1_1 = nn.Conv2d(self.trans_dim, self.trans_dim, 1, 1, 0, bias=True)
       # self.conv1_2 = nn.Conv2d(self.trans_dim, self.trans_dim, 1, 1, 0, bias=True)

    def forward(self, x):
        trans_x = self.conv1_1(x) # 初步卷积
        trans_x = trans_x.permute(0, 2, 3, 1)  # (b,c,h,w)->(b,h,w,c)
        h = trans_x.shape[1]
        w = trans_x.shape[2]
        img = self.norm1(trans_x) # 层归一化
        img = img.permute(0, 3, 1, 2)  # (b,h,w,c)->(b,c,h,w)
        img = rearrange(img, 'b c h w -> b (h w) c')
        x1,x2,x3,x4 = self.TFD_block(img, (h, w))  # Swin Transformer 处理
        return x1,x2,x3,x4

class CNN_Encoder(nn.Module):
    """
    多尺度编码器：逐波段提取多源数据的多尺度信息
    """
    def __init__(self, l, middle_dim):
        super(CNN_Encoder, self).__init__()

        self.conv11 = nn.Sequential(
            nn.Conv2d(l, middle_dim, 3, 1, 1),
            nn.BatchNorm2d(middle_dim),
            nn.ReLU(),  # No effect on order
        )

        self.conv12 = nn.Sequential(
            nn.Conv2d(l, middle_dim, 5, 1, 2),
            nn.BatchNorm2d(middle_dim),
            nn.ReLU(),  # No effect on order
        )

        self.conv13 = nn.Sequential(
            nn.Conv2d(l, middle_dim, 7, 1, 3),
            nn.BatchNorm2d(middle_dim),
            nn.ReLU(),  # No effect on order
        )

        self.conv = nn.Conv2d(3, 1, 3, padding=1, bias=False)

    def forward(self, x):
        b, c, _, _ = x.size()

        x_add1 = self.conv11(x)
        x_add2 = self.conv12(x)
        x_add3 = self.conv13(x)

        p = x_add3.shape[2]
        dim = x_add3.shape[1]

        num1 = x_add1.shape[1] // dim
        num2 = x_add2.shape[1] // dim
        num3 = x_add3.shape[1] // dim

        x_out = torch.empty(x.shape[0], dim, p, p).cuda()
        for i in range(dim):
            x1_tmp = x_add1[:, i * num1:(i + 1) * num1, :, :]
            x2_tmp = x_add2[:, i * num2:(i + 1) * num2, :, :]
            x3_tmp = x_add3[:, i * num3:(i + 1) * num3, :, :]

            x_tmp = torch.cat((x1_tmp, x2_tmp, x3_tmp), dim=1)
            addout = x1_tmp + x2_tmp + x3_tmp
            avgout = torch.mean(x_tmp, dim=1, keepdim=True)
            maxout, _ = torch.max(x_tmp, dim=1, keepdim=True)
            x_tmp = torch.cat([addout, avgout, maxout], dim=1)
            x_tmp = self.conv(x_tmp)
            x_out[:, i:i + 1, :, :] = x_tmp

        return x_out


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.sa = nn.Conv2d(2, 1, 7, padding=3, padding_mode='reflect', bias=True)

    def forward(self, x):
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        x2 = torch.concat([x_avg, x_max], dim=1)
        sattn = self.sa(x2)
        return sattn


class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super(ChannelAttention, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, padding=0, bias=True),
        )

    def forward(self, x):
        x_gap = self.gap(x)
        cattn = self.ca(x_gap)
        return cattn


class PixelAttention(nn.Module):
    def __init__(self, dim):
        super(PixelAttention, self).__init__()
        self.pa2 = nn.Conv2d(2 * dim, dim, 7, padding=3, padding_mode='reflect', groups=dim, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, pattn1):
        B, C, H, W = x.shape
        x = x.unsqueeze(dim=2)  # B, C, 1, H, W
        pattn1 = pattn1.unsqueeze(dim=2)  # B, C, 1, H, W
        x2 = torch.cat([x, pattn1], dim=2)  # B, C, 2, H, W
        x2 = rearrange(x2,'b c t h w -> b (c t) h w',c=C,t=2)
        pattn2 = self.pa2(x2)
        pattn2 = self.sigmoid(pattn2)
        return pattn2

class FDTN(nn.Module):
    def __init__(self, num_classes, patchsize, encoder_dim, head_number, num_heads,  window_size, window_size_fm, mlp_ratio, drop_path, reduction, type, c1, c2):
        super(FDTN, self).__init__()

        self.CNN_Encoder1 = CNN_Encoder(c1, encoder_dim)
        self.CNN_Encoder2 = CNN_Encoder(c2, encoder_dim)

        self.hsi_Block21 = Block21(encoder_dim,head_number, window_size, window_size_fm, drop_path,type)
        self.lidar_Block21 = Block21(encoder_dim,head_number,window_size, window_size_fm, drop_path,type)

        self.sa = SpatialAttention()
        self.ca = ChannelAttention(int(encoder_dim/4), reduction)
        self.pa = PixelAttention(int(encoder_dim/4))
        self.conv = nn.Conv2d(int(encoder_dim/4), int(encoder_dim/4), 1, bias=True)
        self.sigmoid = nn.Sigmoid()

        self.FM_Layer = FM_Layer(encoder_dim, window_size_fm, mlp_ratio, drop_path)
        self.Attention_Layer = Attention_Layer(encoder_dim, num_heads, mlp_ratio, drop_path)

        self.fc = nn.Linear(int(encoder_dim/4), 2)

        # self.embeddings = Embeddings(img_size=patchsize)

        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.conv_cls_head = nn.Linear(encoder_dim, int(encoder_dim / 2))

        self.Classifier = nn.Sequential(
            Linear(int(encoder_dim/2), num_classes),
            nn.ELU(inplace=True),
            nn.BatchNorm1d(num_classes),
        )

        # self.feature_extract_1 = nn.Sequential(
        #     nn.Conv2d(c1, 64, 3, 1, 1),
        # )
        # self.feature_extract_2 = nn.Sequential(
        #     nn.Conv2d(c2, 64, 3, 1, 1),
        # )

        # self.loss_fun2 = nn.MSELoss()  # 测试浅层特征与深层特征之间的相似性

        self.eca = ECAAttention(kernel_size=3)

        self.conv1 = nn.Conv2d(
            in_channels=20,  # 输入通道数
            out_channels=64,  # 输出通道数
            kernel_size=1,  # 1x1卷积（仅调整通道，不改变空间尺寸）
            stride=1,
            padding=0 ) # 无填充
        self.conv2 = nn.Conv2d(
            in_channels=1,  # 输入通道数
            out_channels=64,  # 输出通道数
            kernel_size=1,  # 1x1卷积（仅调整通道，不改变空间尺寸）
            stride=1,
            padding=0)  # 无填充


    def forward(self, x):
        [b, c, h, w] = x.shape
        hsi = x[:, 0:-1, :, :]
        lidar = x[:, -1, :, :][:, None, :, :]

        # Block 1
        data1 = self.CNN_Encoder1(hsi)
        data2 = self.CNN_Encoder2(lidar)

        # data1 = self.conv1(hsi)
        # data2 = self.conv2(lidar)

        # Block 2
        data_hsi_LL, data_hsi_HH, data_hsi_HL, data_hsi_LH = self.hsi_Block21(data1)
        data_lidar_LL, data_lidar_HH, data_lidar_HL, data_lidar_LH = self.lidar_Block21(data2)

        # # 融合模块
        data_hsi_LL = rearrange(data_hsi_LL, 'b (h w) c -> b c h w', h=h, w=w)
        data_hsi_HH = rearrange(data_hsi_HH, 'b (h w) c -> b c h w', h=h, w=w)
        data_hsi_HL = rearrange(data_hsi_HL, 'b (h w) c -> b c h w', h=h, w=w)
        data_hsi_LH = rearrange(data_hsi_LH, 'b (h w) c -> b c h w', h=h, w=w)
        data_lidar_LL = rearrange(data_lidar_LL, 'b (h w) c -> b c h w', h=h, w=w)
        data_lidar_HH = rearrange(data_lidar_HH, 'b (h w) c -> b c h w', h=h, w=w)
        data_lidar_HL = rearrange(data_lidar_HL, 'b (h w) c -> b c h w', h=h, w=w)
        data_lidar_LH = rearrange(data_lidar_LH, 'b (h w) c -> b c h w', h=h, w=w)
        hybrid_LL = data_hsi_LL + data_lidar_LL
        hybrid_HH = data_hsi_HH + data_lidar_HH
        hybrid_HL = data_hsi_HL + data_lidar_HL
        hybrid_LH = data_hsi_LH + data_lidar_LH


        cattn_LL = self.ca(hybrid_LL)
        sattn_LL = self.sa(hybrid_LL)
        pattn1_LL = cattn_LL + sattn_LL
        pattn2_LL = self.sigmoid(self.pa(hybrid_LL, pattn1_LL))
        result_LL = hybrid_LL + pattn2_LL * data_hsi_LL + (1 - pattn2_LL) * data_lidar_LL
        result_LL = self.conv(result_LL)

        cattn_HH = self.ca(hybrid_HH)
        sattn_HH = self.sa(hybrid_HH)
        pattn1_HH = cattn_HH + sattn_HH
        pattn2_HH = self.sigmoid(self.pa(hybrid_HH, pattn1_HH))
        result_HH = hybrid_HH + pattn2_HH * data_hsi_HH + (1 - pattn2_HH) * data_lidar_HH
        result_HH = self.conv(result_HH)

        cattn_HL = self.ca(hybrid_HL)
        sattn_HL = self.sa(hybrid_HL)
        pattn1_HL = cattn_HL + sattn_HL
        pattn2_HL = self.sigmoid(self.pa(hybrid_HL, pattn1_HL))
        result_HL = hybrid_HL + pattn2_HL * data_hsi_HL + (1 - pattn2_HL) * data_lidar_HL
        result_HL = self.conv(result_HL)

        cattn_LH = self.ca(hybrid_LH)
        sattn_LH = self.sa(hybrid_LH)
        pattn1_LH = cattn_LH + sattn_LH
        pattn2_LH = self.sigmoid(self.pa(hybrid_LH, pattn1_LH))
        result_LH = hybrid_LH + pattn2_LH * data_hsi_LH + (1 - pattn2_LH) * data_lidar_LH
        result_LH = self.conv(result_LH)

        data_fuse = torch.cat([result_LL, result_HH, result_HL, result_LH], dim=1)
        # data_fuse = torch.cat([hybrid_LL, hybrid_HH, hybrid_HL, hybrid_LH], dim=1)

        # Block 3
        data3 = self.FM_Layer(data_fuse,(h,w))
        data3 = self.FM_Layer(data3, (h, w))
        data3 = self.FM_Layer(data3, (h, w))
        data3 = self.FM_Layer(data3, (h, w))
        # #
        # data3 = self.FM_Layer(data3, (h, w))
        # data3 = self.FM_Layer(data3, (h, w))
        # data3 = self.FM_Layer(data3, (h, w))
        # data3 = self.FM_Layer(data3, (h, w))
        #
        # data3 = self.FM_Layer(data3, (h, w))
        # data3 = self.FM_Layer(data3, (h, w))
        # data3 = self.FM_Layer(data3, (h, w))
        # data3 = self.FM_Layer(data3, (h, w))

        # data3 = self.Attention_Layer(data_fuse, h, w)
        # data3 = self.Attention_Layer(data3, h, w)
        # data3 = self.Attention_Layer(data3, h, w)
        # data3 = self.Attention_Layer(data3, h, w)
        # #
        data3 = self.Attention_Layer(data3, h, w)
        data3 = self.Attention_Layer(data3, h, w)
        data3 = self.Attention_Layer(data3, h, w)
        data3 = self.Attention_Layer(data3, h, w)
        #
        data3 = self.Attention_Layer(data3, h, w)
        data3 = self.Attention_Layer(data3, h, w)
        data3 = self.Attention_Layer(data3, h, w)
        data3 = self.Attention_Layer(data3, h, w)

        # conv classification
        detailfeature = self.pooling(data3).flatten(1)
        # detailfeature = self.pooling(data_fuse).flatten(1)
        conv_cls = self.conv_cls_head(detailfeature)

        # fusion
        # final_class = torch.cat([tran_cls, conv_cls], dim=1)

        final_class = self.eca(conv_cls)

        final_class = self.Classifier(final_class)

        # con_loss = con_loss2 ** 2 / (con_loss1 + 1.01)
        final_class = final_class.view(b, -1)

        return final_class


if __name__ == '__main__':
    x1 = torch.randn(64, 20, 8, 8).cuda()
    print(x1.shape)
    b, c1, m, n = x1.shape
    x2 = torch.randn(64, 1, 8, 8).cuda()
    print(x2.shape)
    b, c2, m, n = x2.shape
    num_classes = 15
    patchsize = 8
    spatial_size = 8  # patch size
    epoches = 100  # 设置迭代次数
    encoder_dim = 64
    head_number = 8
    num_heads = 4
    window_size = 2
    window_size_fm = 4
    mlp_ratio = 8
    drop_path = 0.15
    reduction = 8
    type = 'W'
    dimension = 20
    band2 = 1
    data = torch.cat((x1, x2), dim=1)  # HSI与Lidar数据叠加
    net = FDTN(num_classes, patchsize, encoder_dim, head_number, num_heads,  window_size, window_size_fm, mlp_ratio,  drop_path, reduction, type,c1=dimension, c2=band2).cuda()
    output = net(data)
    print(output.shape)


