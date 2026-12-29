import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out,dropout=0.1):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
        # Dropout 정의 (추가)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        attn_scores = queries @ keys.T
        #기존의 softmax 제거, scaling만
        attn_scores = attn_scores / keys.shape[-1]**0.5
        #Mask 행렬 생성
        mask = torch.triu(torch.ones_like(attn_scores),diagonal=1)
        #-torch.inf = 음의 무한대
        attn_scores = attn_scores.masked_fill(mask.bool(), -torch.inf)
        attn_weights = torch.softmax(attn_scores, dim=-1)

        attn_weights = self.dropout(attn_weights)
        context_vec = attn_weights @ values
        return context_vec

class MultiHeadAttention(nn.Module):
    def __init__(self,d_in,d_out,num_heads,dropout=0.1):
        super().__init__()
        assert d_out % num_heads == 0
        self.head_dim = d_out // num_heads
        self.heads = nn.ModuleList(
            [SelfAttention(d_in,self.head_dim,dropout=dropout)
            for _ in range(num_heads)]
        )
        #마지막 선형함수
        self.out_proj = nn.Linear(d_out,d_out,bias=False)

    def forward(self, x):
        #각 Attention 문맥벡터 z를 context_vecs에 추가
        context_vecs = []
        for head in self.heads:
            context_vecs.append(head(x))
        #concatenate
        context_vec = torch.cat(context_vecs, dim=-1)
        #Linear
        context_vec = self.out_proj(context_vec)
        return context_vec

inputs = torch.tensor(
    [[0.43, 0.15, 0.89], #your
    [0.55, 0.87, 0.66],  #journey
    [0.57, 0.85, 0.64],  #starts
    [0.22, 0.58, 0.33],  #with
    [0.77, 0.25, 0.10],  #one
    [0.05, 0.80, 0.55]]  #step
)

d_in = inputs.shape[1]
d_out = 8
torch.manual_seed(123)

sa_v1 = MultiHeadAttention(d_in,d_out,num_heads=4,dropout=0.1)
print(sa_v1(inputs))