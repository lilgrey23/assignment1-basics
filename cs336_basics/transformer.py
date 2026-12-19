import typing
import os
import torch
from torch import nn
import math
from collections.abc import Iterable,Callable
from typing import Optional
import numpy as np


class Linear(nn.Module):
    def __init__(self, in_features,out_features,device=None,dtype=None):
        super(Linear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        sigma = (2 / (self.in_features + self.out_features)) ** 0.5
        linear_weights = torch.empty(self.out_features, self.in_features, device=device, dtype=dtype)
        torch.nn.init.trunc_normal_(linear_weights, std=sigma, a=-3 * sigma, b=3 * sigma)
        self.weight = nn.Parameter(linear_weights, requires_grad=True)
    def forward(self,x: torch.Tensor)->torch.Tensor:
        return torch.matmul(x,self.weight.transpose(-2,-1))

class Embedding(nn.Module):
    def __init__(self,num_embeddings,embedding_dim,device=None,dtype=None):
        super(Embedding, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        embeddings = torch.empty(self.num_embeddings, self.embedding_dim, device=device, dtype=dtype)
        torch.nn.init.trunc_normal_(embeddings, std=1, a=-3, b=3)
        self.weight = nn.Parameter(embeddings, requires_grad=True)
    def forward(self,token_ids: torch.Tensor)->torch.Tensor:
        return self.weight[token_ids]

class RMSNorm(nn.Module):
    def __init__(self,d_model:int,eps:float=1e-5,device=None,dtype=None):
        super(RMSNorm, self).__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.weight = nn.Parameter(torch.ones(d_model,device=device,dtype=dtype))
    def forward(self,x:torch.Tensor)->torch.Tensor:
        in_dtype=x.dtype
        x=x.to(torch.float32)
        x=x*torch.rsqrt(x.pow(2).mean(-1, keepdim=True)+self.eps)
        result=x*self.weight
        return result.to(in_dtype)

class SwiGLU(nn.Module):
    def __init__(self,d_model:int,d_ff:int=None,device=None,dtype=None):
        super(SwiGLU, self).__init__()
        self.d_model = d_model
        if d_ff is None:
            d_ff=int(math.ceil(d_model*8/3/64)*64)
        self.d_ff=d_ff
        self.w1=Linear(d_model,d_ff,device=device,dtype=dtype)
        self.w2=Linear(d_ff,d_model,device=device,dtype=dtype)
        self.w3=Linear(d_model,d_ff,device=device,dtype=dtype)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        gate = self.w1(x)
        up = self.w3(x)
        return self.w2(silu(gate) * up)

def silu(z:torch.Tensor)->torch.Tensor:
    return z*torch.sigmoid(z)

class RoPE(nn.Module):
    def __init__(self,theta:float,d_k:int,max_seq_len:int,device=None):
        super(RoPE, self).__init__()
        self.d_k = d_k
        freqs=1.0/(theta**(torch.arange(0,d_k,2,device=device)/d_k))
        t=torch.arange(max_seq_len,device=device)
        self.register_buffer('theta_',torch.einsum('n,d->nd',t,freqs),persistent=False)
    def forward(self,x:torch.Tensor,token_positions:torch.Tensor=None)->torch.Tensor:
        if token_positions is None:
            token_positions=torch.arange(x.shape[-2],device=x.device)
        freqs=self.theta_[token_positions]
        emd=freqs.repeat_interleave(2,dim=-1)
        cos_cached,sin_cached=emd.cos().to(x.dtype),emd.sin().to(x.dtype)
        x1=x[...,::2]
        x2=x[...,1::2]
        x_r=torch.stack((-x2,x1),dim=-1).flatten(-2)
        return x*cos_cached+x_r*sin_cached

def softmax(x:torch.Tensor,i)->torch.Tensor:
    x_i_max=x.max(dim=i,keepdim=True)[0]
    x=x-x_i_max
    x=torch.exp(x)
    return x/x.sum(dim=i,keepdim=True)

def scaled_dot_product(key:torch.Tensor,query:torch.Tensor,value:torch.Tensor,attn_mask=None,is_causal=False)->torch.Tensor:
    d_k=key.shape[-1]
    q_len=query.shape[-2]
    seq_len=key.shape[-2]
    scale_factor=1/math.sqrt(d_k)
    attn_bias=torch.zeros(q_len,seq_len,dtype=query.dtype,device=query.device)

    if is_causal:
        assert attn_mask is None
        temp_mask = torch.ones(q_len, seq_len, dtype=torch.bool, device=query.device).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype==torch.bool:
            attn_bias=attn_bias.masked_fill(attn_mask.logical_not(),float('-inf'))
        else:
            attn_bias=attn_mask+attn_bias
    attn_weight=query@key.transpose(-2,-1)*scale_factor
    attn_weight+=attn_bias
    attn_weight=softmax(attn_weight,-1)
    return attn_weight@value

class MultiHeadSelfAttention(nn.Module):
    def __init__(self,num_heads:int,d_model:int,theta:float=None,max_seq_len:int=None,device=None,dtype=None,attn_mask=None,is_causal=True):
        super(MultiHeadSelfAttention, self).__init__()
        self.d_k=self.d_v=d_model//num_heads
        self.h = num_heads
        self.attn_mask=attn_mask
        self.is_causal=is_causal
        self.q_proj=Linear(d_model,d_model,device=device,dtype=dtype)
        self.k_proj=Linear(d_model,d_model,device=device,dtype=dtype)
        self.v_proj=Linear(d_model,d_model,device=device,dtype=dtype)
        self.output_proj=Linear(d_model,d_model,device=device,dtype=dtype)
        self.rope=RoPE(theta,self.d_k,max_seq_len,device) if theta is not None else None

    def forward(self,x:torch.Tensor,token_positions:torch.Tensor=None)->torch.Tensor:
        heads=[]
        for i in range(self.h):
            rows=slice(i*self.d_k,(i+1)*self.d_k)
            query=torch.matmul(x,self.q_proj.weight[rows].transpose(-2,-1))
            key=torch.matmul(x,self.k_proj.weight[rows].transpose(-2,-1))
            value=torch.matmul(x,self.v_proj.weight[rows].transpose(-2,-1))
            if self.rope is not None:
                query=self.rope(query,token_positions)
                key=self.rope(key,token_positions)
            heads.append(scaled_dot_product(key,query,value,self.attn_mask,is_causal=self.is_causal))
        return self.output_proj(torch.cat(heads,dim=-1))

class TransformerBlock(nn.Module):
    def __init__(self,d_model:int,num_heads:int,theta:float,max_seq_len:int,d_ff:int=None,device=None,dtype=None):
        super(TransformerBlock, self).__init__()
        self.attn=MultiHeadSelfAttention(num_heads,d_model,theta,max_seq_len,device=device,dtype=dtype)
        self.ln1=RMSNorm(d_model,device=device,dtype=dtype)
        self.ffn=SwiGLU(d_model,d_ff,device=device,dtype=dtype)
        self.ln2=RMSNorm(d_model,device=device,dtype=dtype)

    def forward(self,x:torch.Tensor,token_positions:torch.Tensor=None)->torch.Tensor:
        x=x+self.attn(self.ln1(x),token_positions)
        x=x+self.ffn(self.ln2(x))
        return x

class TransformerLM(nn.Module):
    def __init__(self,vocab_size:int,context_length:int,num_layers:int,d_model:int,num_heads:int,theta:float,d_ff:int=None,device=None,dtype=None):
        super(TransformerLM, self).__init__()
        self.num_layers=num_layers
        self.context_length=context_length
        self.token_embeddings=Embedding(vocab_size,d_model,device=device,dtype=dtype)
        self.layers=nn.ModuleList([TransformerBlock(d_model,num_heads,theta,context_length,d_ff,device,dtype) for _ in range(num_layers)])
        self.ln_final=RMSNorm(d_model,device=device,dtype=dtype)
        self.lm_head=Linear(d_model,vocab_size,device=device,dtype=dtype)
    def forward(self,x:torch.Tensor,token_positions:torch.Tensor=None)->torch.Tensor:
        x=self.token_embeddings(x)
        for layer in self.layers:
            x=layer(x,token_positions)
        x=self.ln_final(x)
        return self.lm_head(x)

def cross_entropy_loss(logits:torch.Tensor,targets:torch.Tensor)->torch.Tensor:
    logits_max=torch.max(logits,dim=-1,keepdim=True)[0]
    logits=logits-logits_max
    picked=torch.gather(logits,-1,targets.unsqueeze(-1)).squeeze(-1)
    loss=torch.log(torch.sum(torch.exp(logits),dim=-1))-picked
    return loss.mean()

class AdamW(torch.optim.Optimizer):
    def __init__(self,params,lr:float,weight_decay:float=0.0,betas:tuple[float,float]=(0.9,0.999),eps:float=1e-8):
        if lr<0:
            raise ValueError("Invalid learning rate: {}".format(lr))
        defaults={'lr':lr,'betas':tuple(betas),'eps':eps,'weight_decay':weight_decay}
        super(AdamW,self).__init__(params,defaults)

    def step(self,closure:Optional[Callable]=None):
        loss=None if closure is None else closure()
        for group in self.param_groups:
            lr=group['lr']
            beta1,beta2=group['betas']
            eps=group['eps']
            weight_decay=group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                state=self.state[p]
                if len(state)==0:
                    state['step']=0
                    state['exp_avg']=torch.zeros_like(p.data)
                    state['exp_avg_sq']=torch.zeros_like(p.data)
                t=state['step']+1
                g=p.grad.data
                state['exp_avg']=m=beta1*state['exp_avg']+(1-beta1)*g
                state['exp_avg_sq']=v=beta2*state['exp_avg_sq']+(1-beta2)*g*g
                alpha=lr*(math.sqrt(1-beta2**t)/(1-beta1**t))
                p.data-=lr*weight_decay*p.data
                p.data-=alpha*m/(torch.sqrt(v)+eps)
                state['step']=t
        return loss

def lr_schedule(t,alpha_max,alpha_min,T_w,T_c):
    if t<T_w:
        return t*alpha_max/T_w
    elif t<=T_c:
        return alpha_min+0.5*(1+math.cos(math.pi*(t-T_w)/(T_c-T_w)))*(alpha_max-alpha_min)
    else:
        return alpha_min

def gradient_clipping(parameters,M:float,eps:float=1e-6):
    grads=[p.grad for p in parameters if p.grad is not None]
    if not grads:
        return
    g_norm=torch.sqrt(sum((g**2).sum() for g in grads))
    if g_norm>=M:
        for g in grads:
            g.mul_(M/(g_norm+eps))
    return g_norm

def data_loading(x:np.ndarray,batch_size:int,context_length:int,device)->tuple[torch.Tensor,torch.Tensor]:
    starts=np.random.randint(0,len(x)-context_length,batch_size)
    idx=starts[:,None]+np.arange(context_length+1)
    seqs=torch.from_numpy(np.asarray(x[idx],dtype=np.int64)).to(device)
    return seqs[:,:-1],seqs[:,1:]

def save_checkpoint(model:torch.nn.Module,optimizer:torch.optim.Optimizer,iteration:int,out:str|os.PathLike|typing.BinaryIO|typing.IO[bytes]):
    obj={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"iteration":iteration}
    torch.save(obj,out)

def load_checkpoint(src:str|os.PathLike|typing.BinaryIO|typing.IO[bytes],model:torch.nn.Module,optimizer:torch.optim.Optimizer)->int:
    obj=torch.load(src,map_location="cpu")
    model.load_state_dict(obj["model"])
    optimizer.load_state_dict(obj["optimizer"])
    return obj["iteration"]

def decode(model,input_ids,max_new_tokens,temperature=1.0,top_p=None,end_token_id=None):
    was_training=model.training
    model.eval()
    device=next(model.parameters()).device
    ids=list(input_ids)
    x=torch.tensor(ids,dtype=torch.long,device=device).unsqueeze(0)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits=model(x[:,-model.context_length:])[:,-1,:].squeeze(0)
            if temperature<=0:
                next_id=int(torch.argmax(logits))
            else:
                probs=softmax(logits/temperature,-1)
                if top_p is not None:
                    # 在按概率降序排好的分布上把尾部概率清零再采样，最后用 idx 映射回原来的 token
                    probs,idx=torch.sort(probs,descending=True)
                    probs=probs*(torch.cumsum(probs,-1)-probs<top_p)
                    probs=probs/probs.sum()
                    next_id=int(idx[torch.multinomial(probs,1)])
                else:
                    next_id=int(torch.multinomial(probs,1))
            ids.append(next_id)
            if end_token_id is not None and next_id==end_token_id:
                break
            x=torch.cat([x,torch.tensor([[next_id]],device=device)],dim=1)
    if was_training:
        model.train()
    return ids

def training_loop():



