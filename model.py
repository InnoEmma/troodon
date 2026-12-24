import torch
import torch.nn as nn
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def rope(x, base=100000):
    *lead_dim, S, D = x.shape
    P = D//2
    unrotated_pairs = x.reshape(*lead_dim, S, P, 2)
        
    p_axis = torch.arange(P, device=device, dtype=x.dtype)
    m_axis = torch.arange(S, device=device,  dtype=x.dtype)
    theta_i = base ** (-2* p_axis / D)
    alpha = m_axis.unsqueeze(1) * theta_i.unsqueeze(0)
                    
    c = torch.cos(alpha)
    s = torch.sin(alpha)
                    
    a = unrotated_pairs[...,0]  
    b_ = unrotated_pairs[...,1]
                    
    # rotated_pairs[...,0] =  a * c - b_ * s 
    # rotated_pairs[...,1] =  a * s + b_ * c
    # return rotated_pairs.reshape(B,S,E)
    first = a * c - b_ * s
    second = a * s + b_ * c
    return torch.stack([first, second], dim=-1).reshape(*lead_dim,S,D)



class GQA(nn.Module):
    def __init__(self, embedding_dim, num_heads, head_dims, num_kv_head, max_seq_len, base=100000):
        super().__init__()
        
        assert num_heads > 0 and num_kv_head > 0, (
        f"num_heads ({num_heads}) and num_kv_head ({num_kv_head}) must be positive"
        )
        assert embedding_dim % num_heads == 0, (
        f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
        )
        assert head_dims == embedding_dim // num_heads, (
        f"head_dims ({head_dims}) must equal embedding_dim // num_heads "
        f"({embedding_dim // num_heads})"
        )
        assert num_heads % num_kv_head == 0, (
        f"num_heads ({num_heads}) must be divisible by num_kv_head ({num_kv_head})")
        
        
        self.repeat = num_heads // num_kv_head
        self.num_kv_head = num_heads // self.repeat
        self.head_dims = head_dims
        self.num_heads = num_heads
        self.base = base
        
        kv_embedding_dim = num_kv_head * head_dims
        
        self.key = nn.Linear(embedding_dim, kv_embedding_dim, bias=False)
        self.query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value = nn.Linear(embedding_dim, kv_embedding_dim, bias=False)
        self.w0 = nn.Linear(embedding_dim, embedding_dim, bias=False)
        
        causal_mask = torch.triu(
            torch.ones(max_seq_len, max_seq_len, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask)
        
        
    def forward(self, x):
    
        K = self.key(x)
        Q = self.query(x)
        V = self.value(x)
        
        B , S , E = x.shape
        
        K = K.view(B, S, self.num_kv_head, self.head_dims).transpose(1, 2)
        Q = Q.view(B, S, self.num_heads, self.head_dims).transpose(1, 2)
        V = V.view(B, S, self.num_kv_head, self.head_dims).transpose(1, 2)
                
        K = rope(K,self.base) 
        Q = rope(Q, self.base)
                
        numerator  = Q @ torch.repeat_interleave(K, self.repeat, dim=1).transpose(2,3)
        denominator = torch.sqrt(torch.tensor(self.head_dims)).to(device)   

        scores  = numerator / denominator
        scores.masked_fill_(self.causal_mask[:S, :S], float('-inf'))
        
        atten = F.softmax(scores, dim=-1) @ torch.repeat_interleave(V, self.repeat, dim=1)
        
        output = self.w0(atten.transpose(1,2).reshape(B, S, E))
        
        return output
    
        
        
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.gain
    

class SwiGLU(nn.Module):
    def __init__(self, dim , dff):
        super().__init__()
        
        self.W = nn.Linear(dim, dff, bias=False)
        self.silu = nn.SiLU()
        self.V = nn.Linear(dim, dff, bias=False)
        self.W2 = nn.Linear(dff, dim, bias=False)
        
        
    def forward(self, x):
        gate = self.silu(self.W(x))
        x = gate * self.V(x)
        x = self.W2(x)
        return x
    

class Block(nn.Module):
    def __init__(self, embedding_dim=1024, num_heads=16, head_dims=64, num_kv_head=8, max_seq_len=512, dim=1024 , dff=2816 , base=100000 , eps=1e-6):
        super().__init__()
        
        self.MyRSMnorm1 = RMSNorm(dim=dim)
        self.GQA = GQA(embedding_dim, num_heads, head_dims, num_kv_head, max_seq_len, base=base)
        self.swiglu = SwiGLU(dim=dim , dff=dff)
        self.MyRSMnorm2 = RMSNorm(dim=dim)
        
    def forward(self, x):
        first_copy_of_x = x
        y = self.MyRSMnorm1(x)
        y = self.GQA(y)
        
        z = y + first_copy_of_x
        second_copy_of_x = z
        
        z = self.MyRSMnorm2(z)
        z = self.swiglu(z)
        out =  z + second_copy_of_x
        return out
    
class BlockStack(nn.Module):
    def __init__(self, numLayer):
        super().__init__()
        self.transformerblock = nn.Sequential(*[Block() for _ in range(numLayer)])
        
        
    def forward(self, x):
        return self.transformerblock(x)
    