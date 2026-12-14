# ViT-Small → ViT-Tiny 的权重抽样为什么可能有效？

本项目用 ImageNet-21K 预训练的 ViT-Small 初始化 ViT-Tiny，在 CIFAR-100 上训练后者。核心假设是，保留下来的特征及其连接仍含有对分类有用的信息。下文区分可以直接验证的等式、依赖假设的直觉，以及可用实验检验的预测。

## 1. 一个线性层保留了什么？

令教师层为 $y=Wx+b$，保留输出下标 $I$ 和输入下标 $J$，用 $J^c$ 表示被舍弃的输入下标。学生层初始化为 $W_{I,J}$ 和 $b_I$。如果学生输入恰好为 $x_J$，则

$$
\underbrace{y_I}_{\text{teacher}}
=\underbrace{W_{I,J}x_J+b_I}_{\text{student}}
+\underbrace{W_{I,J^c}x_{J^c}}_{\text{omitted contribution}}.
$$

Patch embedding 保留全部 RGB 像素输入，只抽输出通道，所以被选中的滤波器在同一张图上给出与教师相同的响应。进入深层以后，学生的实际输入 $z$ 通常已经偏离 $x_J$。此时误差可以精确拆开：

$$
y_I-(W_{I,J}z+b_I)
=W_{I,J^c}x_{J^c}+W_{I,J}(x_J-z).
$$

第一项来自本层删掉的连接，第二项来自上游特征的变化。单层等式不能直接推广成整个网络的等价性。

## 2. 为什么有些信息损失可能可以接受？

考虑一个忽略偏置的输出 $y=\sum_{j=1}^4 w_j x_j$。如果两对贡献分别近似重复，即 $w_1x_1\approx w_2x_2$ 且 $w_3x_3\approx w_4x_4$，那么

$$
y_{\mathrm{selected}}=w_1x_1+w_3x_3\approx\tfrac12 y.
$$

对一组保留通道，可以把这个直觉写成下面的近似式。它要求各通道的缩放相近，且误差相对特征变化足够小。

$$
h_{\mathrm{selected}}\approx \alpha h_{\mathrm{teacher},I}+\delta,\qquad
\alpha>0
\quad\Longrightarrow\quad
\mathrm{LN}(h_{\mathrm{selected}})\approx\mathrm{LN}(h_{\mathrm{teacher},I}).
$$

这里两边都在同一组保留通道上做 LayerNorm，使用相同的仿射参数，并假设方差远大于归一化常数。完整教师使用全部 384 个通道计算均值和方差，结果可能不同。残差相加和注意力 softmax 也会改变缩放的影响。相邻通道没有天然的配对关系，隔一个取一个能否保留有用信息需要实验验证。

## 3. 为什么可能更快学会分类？

设 $h(x)$ 为最后一层归一化后的 CLS 向量，$w_c$ 为类别 $c$ 的分类权重。对于交叉熵损失和带偏置的线性分类头，单个样本的梯度为

$$
\nabla_{w_c}\ell=(p_c-\mathbf{1}_{y=c})h(x).
$$

当初始预测近似均匀，类别近似均衡时，令 $C=100$，则有

$$
-\mathbb E[\nabla_{w_c}\ell]\approx
\frac{1}{C}\left(\mathbb E[h(x)\mid y=c]-\mathbb E[h(x)]\right).
$$

如果抽样后同类图像的特征仍然聚集、不同类别的均值仍有明显差异，新的分类头从最初几步就能收到有区分度的学习信号。可以在训练前冻结两种初始化的主干，用相同设置只训练线性分类头，比较验证准确率来检验这个解释。

## 4. 用一个简化模型解释收敛速度

设 $S$ 表示抽样，两个学生共享同一份新分类头参数 $\phi_0$。记 $\theta_0^{\mathrm{sel}}=(S(\theta_{\mathrm{Small,backbone}}),\phi_0)$，随机初始化的学生为 $\theta_0^{\mathrm{rand}}$。假设抽样让学生更接近某个适合目标任务的解 $\theta^*$：

$$
\|\theta_0^{\mathrm{sel}}-\theta^*\|<\|\theta_0^{\mathrm{rand}}-\theta^*\|.
$$

对于二次损失 $\mathcal L(\theta)=\frac{\lambda}{2}\|\theta-\theta^*\|^2$ 和普通梯度下降，在 $0<\eta\lambda<1$ 时，

$$
\|\theta_t-\theta^*\|=(1-\eta\lambda)^t\|\theta_0-\theta^*\|.
$$

在这个模型里，初始误差较小可以减少达到给定误差所需的步数。实际项目使用 AdamW，ViT 的损失非凸，参数还存在排列对称性。这个推导只说明假设成立时的直觉，不能用早期准确率差距反推参数距离，也不能保证最终准确率更高。

## 5. 如何改进抽样？

固定希望保留的输出 $I$，可以用少量训练样本估计下式，寻找使单层输出重建误差较小的输入通道集合 $J$：

$$
\min_{J:\,|J|=n/2}\ \mathbb E_x
\left[\left\|(Wx)_I-W_{I,J}x_J\right\|_2^2\right].
$$

其中 $n$ 是原输入宽度。相邻层的输出和输入下标需要一致。当前实现把每个注意力头的 64 个坐标抽成 32 个，再将相邻两个头的坐标合成一个 64 维头。可以对照测试保留三个完整头的方案，保证 Q、K、V 的输出和输出投影的输入选择相同的头，并比较达到同一验证准确率的训练时间。
