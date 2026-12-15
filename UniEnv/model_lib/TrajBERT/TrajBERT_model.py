import torch
import torch.nn as nn
from einops import repeat, rearrange
from transformers import BertModel, BertConfig

class TrajBERT(nn.Module):
    def __init__(self, config, max_len=200):
        super(TrajBERT, self).__init__()

        hidden_size = config['hidden_size']
        num_attention_heads = config['num_attention_heads']
        num_hidden_layers = config['num_hidden_layers']
        dropout = config.get('dropout', 0.1)

        # 配置 BERT 模型
        config = BertConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_hidden_layers=num_hidden_layers,
            intermediate_size=hidden_size * 4,
            max_position_embeddings=max_len,
            type_vocab_size=3,  # segment_labels 的值为0, 1, 2
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )

        # 初始化 BERT 模型
        self.bert = BertModel(config)

        # 用于将轨迹数据映射到隐藏层维度
        self.input_projection = nn.Linear(2, hidden_size)

        # 掩码语言模型（MLM）任务的输出层
        self.mlm_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 2)  # 输出为 2 维 (经度, 纬度)
        )

        # Next Sentence Prediction (NSP) 任务的输出层
        self.nsp_head = nn.Linear(hidden_size, 2)

    def forward(self, input_trajectory, segment_labels, attention_mask):
        # 轨迹输入的嵌入
        input_trajectory = rearrange(input_trajectory, 'b c l -> b l c')
        embedded_trajectory = self.input_projection(input_trajectory)

        # 使用 BERT 处理嵌入后的轨迹数据
        bert_outputs = self.bert(
            inputs_embeds=embedded_trajectory,
            token_type_ids=segment_labels,
            attention_mask=attention_mask
        )

        # 取出最后一个隐藏层的输出
        sequence_output = bert_outputs.last_hidden_state
        pooled_output = bert_outputs.pooler_output

        # 掩码语言模型任务的预测
        mlm_logits = self.mlm_head(sequence_output)

        # Next Sentence Prediction 任务的预测
        # nsp_logits = self.nsp_head(pooled_output)
        mlm_logits = rearrange(mlm_logits, 'b l c -> b c l')
        return mlm_logits


