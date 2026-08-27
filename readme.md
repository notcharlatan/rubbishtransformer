我打算手搓一个transformer（不调用pytorch等库），我要看看LLM究竟在做什么。


**先从encoder开始，训练一个极简单的LCQMC的模型看看。**
```plain
从宏观角度来看，Transformner的编码器是由多个相同的层否加而成的，每个层都有两个子层(子层表示为sublayer)。第一个子层是多头自注意力(multi-head selfattention) 汇聚;第二个子层是基于位置的前馈网络(positionwise feed-forwardnetwork)。具体来说，在计算编码器的自注意力时，查询、键和值都来自前一个编码器层的输出。每个子层都采用了残差连接(residual connection)。在Transformer中，对于序列中任何位置的任何输入x∈R^d，都要求满足sublayer(x)∈R^d,以便残差连接满足x+sublayer(x)∈R^d。在残差连接的加法计算之后，紧接着应用层规范化(layer normalization)(Ba etal,2016)。因此，输入序列对应的每个位置，Transformer编码器都将输出一个d维表示向量。
```



- 先写出CPU普通方案再研究GPU改写？





**接下来是decoder,等最后把他俩合起来？**
