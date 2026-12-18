import sys, types, importlib.util, json
from types import SimpleNamespace as NS
import torch, torch.nn as nn
from safetensors.torch import load_file

SRC = sys.argv[0] and __import__('os').environ['ACT_SRC']
def _stub():
    for n in ["lerobot","lerobot.policies","lerobot.policies.act","lerobot.policies.pretrained","lerobot.utils","lerobot.utils.constants"]:
        sys.modules[n]=types.ModuleType(n)
    sys.modules["lerobot.policies.act.configuration_act"]=types.ModuleType("c"); sys.modules["lerobot.policies.act.configuration_act"].ACTConfig=object
    sys.modules["lerobot.policies.pretrained"].PreTrainedPolicy=nn.Module
    c=sys.modules["lerobot.utils.constants"]; c.ACTION="action"; c.OBS_ENV_STATE="observation.environment_state"; c.OBS_IMAGES="observation.images"; c.OBS_STATE="observation.state"
_stub()
spec=importlib.util.spec_from_file_location("modeling_act",SRC+"/modeling_act.py"); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

def build(wdir):
    c=json.load(open(wdir+"/config.json"))
    cfg=NS(**{k:v for k,v in c.items() if k not in("input_features","output_features")})
    cfg.pretrained_backbone_weights=None
    cfg.robot_state_feature=NS(shape=[14]); cfg.env_state_feature=None; cfg.action_feature=NS(shape=[14])
    cfg.image_features=["observation.images.top"]
    m=M.ACT(cfg)
    sd={k[6:]:v for k,v in load_file(wdir+"/model.safetensors").items()}
    print(m.load_state_dict(sd,strict=True))
    return m.eval()

class ActInfer(nn.Module):
    """image (normalized, 1x3x480x640), state (normalized, 1x14) -> action chunk (normalized, 1x100x14); latent z = 0."""
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,image,state):
        a,_=s.m({"observation.state":state,"observation.images":[image]})
        return a


# ---- batch-first rewrite (exactly equivalent; avoids Transpose on dim 0 / batch-dim shape changes) ----
import torch.nn.functional as F
def _mha(m, q, k, v):
    # q:[1,Sq,C] k,v:[1,Sk,C]; same math as nn.MultiheadAttention (eval, no mask)
    C = m.embed_dim; H = m.num_heads; D = C // H
    W, b = m.in_proj_weight, m.in_proj_bias
    q = F.linear(q, W[:C], b[:C]); k = F.linear(k, W[C:2*C], b[C:2*C]); v = F.linear(v, W[2*C:], b[2*C:])
    sp = lambda t: t.reshape(1, -1, H, D).transpose(1, 2)          # [1,H,S,D]
    q, k, v = sp(q), sp(k), sp(v)
    a = torch.softmax((q * D ** -0.5) @ k.transpose(-1, -2), dim=-1) @ v   # [1,H,Sq,D]
    a = a.transpose(1, 2).reshape(1, -1, C)
    return m.out_proj(a)

class ActInferBF(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m
    def forward(s, image, state):
        m = s.m
        cf = m.backbone(image)["feature_map"]                         # [1,512,15,20]
        pos = m.encoder_cam_feat_pos_embed(cf).to(cf.dtype)           # [1,512,15,20]
        cf = m.encoder_img_feat_input_proj(cf)
        img_tok = cf.flatten(2).transpose(1, 2)                       # [1,300,512]
        img_pos = pos.flatten(2).transpose(1, 2)
        z = torch.zeros(1, m.config.latent_dim)
        tok = torch.cat([m.encoder_latent_input_proj(z)[:, None], m.encoder_robot_state_input_proj(state)[:, None], img_tok], 1)
        pe = torch.cat([m.encoder_1d_feature_pos_embed.weight[None], img_pos], 1)   # [1,302,512]
        x = tok
        for l in m.encoder.layers:
            qk = x + pe
            x = l.norm1(x + _mha(l.self_attn, qk, qk, x))
            x = l.norm2(x + l.linear2(F.relu(l.linear1(x))))
        enc = x
        dpe = m.decoder_pos_embed.weight[None]                        # [1,100,512]
        y = torch.zeros(1, m.config.chunk_size, m.config.dim_model)
        for l in m.decoder.layers:
            qd = y + dpe
            y = l.norm1(y + _mha(l.self_attn, qd, qd, y))
            y = l.norm2(y + _mha(l.multihead_attn, y + dpe, enc + pe, enc))
            y = l.norm3(y + l.linear2(F.relu(l.linear1(y))))
        if m.decoder.norm is not None: y = m.decoder.norm(y)
        return m.action_head(y)
