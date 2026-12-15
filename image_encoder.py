"""Completed P1 image encoder reused for Project 4.

TODO-01 through TODO-06 are implemented using NumPy and supplied parameters.
The public classes retain the final project's interface. helpers.py is provided.
"""
import numpy as np
from helpers import LayerNorm, GELU, attention_weights, causal_mask, unit_vector


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight']  # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads

    def split_heads(self, x):
        """TODO-02。输入 [B,N,D]，返回 [B,H,N,D/H]。

        本图像模型中 D=768，H=12，D/H=64。使用 reshape/transpose。
        请自行研究多头的组织方式，并保持 token 顺序不变。
        """
        # TODO-02 约定：[B,N,D] 转成 [B,H,N,D/H]。
        # 图像模型：D=768，H=12，D/H=64。
        # 第 1 步：把特征轴 D 拆成 H 组，每组 head_dim 个特征。
        batch, tokens, width = x.shape
        grouped = x.reshape(batch, tokens, self.heads, self.head_dim)
        # 第 2 步：把头维度移到 batch 维度旁边，token 顺序保持不变。
        # [B,N,H,hd] -> [B,H,N,hd]；这里不复制数据，只改变视图。
        return grouped.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        # 已提供：线性层权重按 [out,in] 存储，参数固定不变。
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q = self.split_heads(qkv[:, :, :self.width])
        k = self.split_heads(qkv[:, :, self.width:2*self.width])
        v = self.split_heads(qkv[:, :, 2*self.width:])

        # TODO-03a：计算 query 与 key 的相关性，并除以 sqrt(head_dim) 缩放。
        # q、k、v：[B,H,N,64]。scores 必须是 [B,H,N,N]。
        # 第 1 步：对每张图、每个头，让每个 query 行与所有 key 行做点积。
        # k 的形状是 [B,H,N,hd]，所以只交换最后两个轴：[B,H,hd,N]。
        scores = q @ k.transpose(0, 1, 3, 2)
        # 第 2 步：除以 sqrt(head_dim)，让 softmax 保持数值稳定。
        scores = scores / np.sqrt(np.float32(self.head_dim))

        # 已提供，用于后续文本编码器兼容。图像使用 causal=False。
        if causal:
            scores = causal_mask(scores)
        coefficients = attention_weights(scores)  # 提供的数值 helper

        # TODO-03b：用系数对 value 行加权混合；然后合并各头的输出。
        # context：[B,H,N,64]；merged：[B,N,D]。
        # 第 1 步：每个输出行都是 value 行的系数加权和。
        context = coefficients @ v
        # 第 2 步：撤销 split_heads。[B,H,N,hd] -> [B,N,H,hd]，再把 H 和 hd 展平。
        merged = context.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], self.width)

        # TODO-03c：用 out_weight 和 out_bias 做输出投影。
        # 返回 [B,N,D]。注意存储的线性层权重方向。
        # 权重按 [out,in] 存储，所以乘它的转置，再加 bias。
        return merged @ self.out_weight.T + self.out_bias


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'], weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'], weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix+'.attn', heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        # 已提供：对每个 token 做归一化，并计算注意力更新。
        update = self.attention(self.norm1(x), causal=causal)

        # TODO-04a：第一条残差相加。结果命名为 residual。
        # 注意力分支加回未归一化的输入 x。
        residual = x + update

        # 已提供：第二个 Norm，以及与 checkpoint 匹配的精确激活函数。
        u = self.norm2(residual)

        # TODO-04b：MLP = GELU(u @ W1.T + b1) @ W2.T + b2。
        # hidden：[B,N,3072]；mlp_update：[B,N,768]（图像塔）。
        # 返回 residual + mlp_update。两条残差路径都保持 [B,N,D]。
        # 第 1 步：768 -> 3072 扩展（存储的 W1 为 [out,in]）。
        hidden = self.gelu(u @ self.fc1_weight.T + self.fc1_bias)
        # 第 2 步：3072 -> 768 投影（存储的 W2 为 [out,in]）。
        mlp_update = hidden @ self.fc2_weight.T + self.fc2_bias
        # 第 3 步：MLP 分支周围的第二条残差相加。
        return residual + mlp_update


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']  # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = [TransformerBlock(weights, 'visual.transformer.resblocks.' + str(i), 12)
                       for i in range(12)]
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']  # [768,512]，已经是 [in,out]

    def patchify(self, images):
        """TODO-01。[B,3,224,224] -> [B,49,3072]。

        从左到右、从上到下访问 patch。每个 patch 内按 C,H,W 顺序展平。
        每个 32x32 的 RGB patch 贡献 3*32*32 个值。
        使用 reshape/transpose。不要缩放已经预处理好的输入。
        """
        # TODO-01：拆出 patch 网格的两个轴；重排；展平。
        # 输入 [B,3,224,224]，返回 [B,49,3072]。
        # 第 1 步：把 H、W 各切成 7 个 32 像素的格子。
        batch, channels, height, width = images.shape
        grid_h, grid_w = height // 32, width // 32
        # [B,C,H,W] -> [B,C,7,32,7,32]；两个 32 是 patch 内的像素。
        grid = images.reshape(batch, channels, grid_h, 32, grid_w, 32)
        # 第 2 步：把轴排成 图像、patch 行、patch 列、通道、patch 内高、patch 内宽。
        # 这样访问顺序就是从左到右、从上到下。
        grid = grid.transpose(0, 2, 4, 1, 3, 5)
        # 第 3 步：按 C,H,W 顺序展平最后三个轴 -> 3*32*32 = 3072。
        return np.ascontiguousarray(grid).reshape(batch, grid_h * grid_w, channels * 32 * 32)

    def embed(self, images):
        patches = self.patchify(images)  # [B,49,3072]

        # TODO-05a：把 patch 投影到 [B,49,768]。这里没有 patch bias。
        # 存储的 patch_weight 是 [768,3072]，即 [out,in]，所以使用它的转置。
        patch_tokens = patches @ self.patch_weight.T

        # 已提供：每张图一个 CLS 行。
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # TODO-05b：在 token 轴上把 CLS 放到最前面，再加可学习的位置编码。
        # 返回 [B,50,768]。self.position 会按 B 广播。
        # 第 1 步：CLS 占 token 0；49 个 patch 行按网格顺序跟在后面。
        tokens = np.concatenate([cls, patch_tokens], axis=1)
        # 第 2 步：把同一张 50x768 的位置表加到每张图上。
        return tokens + self.position

    def encode_tokens(self, images):
        """已提供的 token 输入与 12 层 block 的组装；[B,50,768]。"""
        x = self.pre_norm(self.embed(images))
        for block in self.blocks:
            x = block(x)
        return x

    def __call__(self, images):
        """TODO-06。每张图返回一个归一化的输出 token [B,512]。"""
        tokens = self.encode_tokens(images)

        # 选择 CLS，做 post_norm，再用 self.projection 投影。
        # [B,50,768] -> [B,768] -> [B,512]。visual.proj 已经是 [in,out]。
        # 把投影后的数组命名为 output。最后单位化的 helper 已提供。
        # 第 1 步：token 0 是概括整张图的 CLS 行。
        cls_token = tokens[:, 0]                 # [B,768]
        # 第 2 步：最后的 LayerNorm 只作用在 CLS 行上。
        normalized = self.post_norm(cls_token)   # [B,768]
        # 第 3 步：768 -> 512 投影。visual.proj 是 [in,out]，不需要转置。
        output = normalized @ self.projection    # [B,512]

        return unit_vector(output)  # 把每行缩放到长度为 1
