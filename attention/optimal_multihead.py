import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self,d_in,d_out,num_heads,context_length,dropout=0.1):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        #SelfAttention에 있는 가중치 초기화 코드

        self.W_qkv = nn.Linear(d_in,d_out*3, bias=False)
        self.dropout = nn.Dropout(dropout)
        #마지막 선형함수
        self.out_proj = nn.Linear(d_out,d_out,bias=False)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length,context_length),diagonal=1)
        )
    def forward(self, x):
        b, num_tokens, d_in = x.shape
        #각 Attention 문맥벡터 z를 context_vecs에 추가
        qkv = self.W_qkv(x)
        queries, keys, values = qkv.chunk(3, dim=-1)

        keys = keys.view(b,num_tokens, self.num_heads, self.head_dim)
        values = values.view(b,num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b,num_tokens, self.num_heads, self.head_dim)
        #전치 연산
        keys = keys.transpose(1,2)
        values = values.transpose(1,2)
        queries = queries.transpose(1,2)

        attn_scores = queries @ keys.transpose(2,3)     #QK^T
        attn_scores = attn_scores / keys.shape[-1]**0.5 #Scaling
        #masking
        mask = self.mask[:num_tokens, :num_tokens]
        attn_scores = attn_scores.masked_fill(mask.bool(), -torch.inf)
        attn_weights = torch.softmax(attn_scores, dim=-1) #softmax
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1,2)
        context_vec = context_vec.contiguous().view(b,num_tokens,self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # your
     [0.55, 0.87, 0.66],  # journey
     [0.57, 0.85, 0.64],  # starts
     [0.22, 0.58, 0.33],  # with
     [0.77, 0.25, 0.10],  # one
     [0.05, 0.80, 0.55]]  # step
)

# Batch 차원 추가
inputs = inputs.unsqueeze(0)
d_in = inputs.shape[-1]
d_out = 8
torch.manual_seed(123)
sa_v1 = MultiHeadAttention(d_in, d_out,context_length=6,num_heads=4, dropout=0.1)
output = sa_v1(inputs)
print(output)