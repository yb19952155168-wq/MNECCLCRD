import torch as th
import torch.nn as nn
import random
import numpy as np
from torch_geometric.nn import GCNConv
import torch
import torch.nn.functional as F
from parms_setting import settings
from torch_geometric.nn import GATConv
from torch_geometric.nn import GCNConv


args = settings()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def edge_dropout(edge_index, edge_weight=None, p=0.2):
    if p <= 0.0:
        return edge_index, edge_weight

    num_edges = edge_index.size(1)
    mask = torch.rand(num_edges, device=edge_index.device) > p

    masked_edge_index = edge_index[:, mask]
    if edge_weight is not None:
        masked_edge_weight = edge_weight[mask]
    else:
        masked_edge_weight = None

    return masked_edge_index, masked_edge_weight
class SGCL(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim, num_layers, lambda_, beta, p ,temperature=0.2):
        super(SGCL, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.lambda_ = lambda_
        self.beta = beta
        self.p = p
        self.temperature = temperature

        self.user_embeddings = nn.Embedding(num_users, embedding_dim)
        self.item_embeddings = nn.Embedding(num_items, embedding_dim)

        self.convs = nn.ModuleList([GCNConv(embedding_dim, embedding_dim) for _ in range(num_layers)])

    def generate_perturbed_graph(self, edge_index, edge_weight=None):
        masked_edge_index, masked_edge_weight = edge_dropout(edge_index, edge_weight, p=0.2)
        return masked_edge_index, masked_edge_weight

    def forward(self, edge_index, edge_weight=None):
        edge_index1, edge_weight1 = self.generate_perturbed_graph(edge_index, edge_weight)
        edge_index2, edge_weight2 = self.generate_perturbed_graph(edge_index, edge_weight)

        embeddings1 = self._propagate(edge_index1, edge_weight1)
        embeddings2 = self._propagate(edge_index2, edge_weight2)

        split_size = embeddings1.size(0) // 2
        part1, part2 = torch.split(embeddings1, split_size)
        embeddings1 = part1 + part2
        split_size = embeddings2.size(0) // 2
        part1, part2 = torch.split(embeddings2, split_size)
        embeddings2 = part1 + part2

        return embeddings1, embeddings2

    def _propagate(self, edge_index, edge_weight):
        embeddings = torch.cat([self.user_embeddings.weight, self.item_embeddings.weight], dim=0)
        for conv in self.convs:
            embeddings = conv(embeddings, edge_index, edge_weight)
        return embeddings
class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, seq, msk=None):
        if msk is None:
            return torch.mean(seq, 0)
        else:
            msk = torch.unsqueeze(msk, -1)
            return torch.sum(seq * msk, 0) / torch.sum(msk)

def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class TKSA(nn.Module):
    def __init__(self, dim=128, num_heads=8, k_ratio=0.9):
        super().__init__()
        assert dim % num_heads == 0
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.k_ratio = k_ratio
        self.seq_ctx = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=1),
            nn.Conv1d(dim, dim, kernel_size=3,
                      padding=1, groups=dim)
        )
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        has_batch = (x.dim() == 3)
        if not has_batch:
            x = x.unsqueeze(0)
        B, L, D = x.shape
        x_ctx = x.permute(0, 2, 1)
        x_ctx = self.seq_ctx(x_ctx)
        x_ctx = x_ctx.permute(0, 2, 1)
        qkv = self.qkv(x_ctx).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.reshape(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3), qkv)
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        k_val = max(1, int(self.k_ratio * L))
        topk_attn, indices = torch.topk(attn, k=k_val, dim=-1)
        sparse_attn = torch.zeros_like(attn)
        sparse_attn.scatter_(-1, indices, topk_attn)
        sparse_attn = F.softmax(sparse_attn, dim=-1)
        out = (sparse_attn @ v)
        out = out.permute(0, 2, 1, 3).reshape(B, L, D)
        out = self.proj(out) + x
        if not has_batch:
            out = out[0]
            
        return out

class GCN(nn.Module):
    def __init__(self, nfeat, nhid, out, dropout=0.5):
        super(GCN, self).__init__()
        self.gc1 = GCNConv(nfeat, nhid)
        self.prelu1 = nn.PReLU(nhid)
        self.gc2 = GCNConv(nhid, out)
        self.prelu2 = nn.PReLU(out)
        self.dropout = dropout

    def forward(self, x, adj):
        x = self.prelu1(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.prelu2(self.gc2(x, adj))
        return x


class Discriminator(nn.Module):
    def __init__(self, dim):
        super(Discriminator, self).__init__()
        self.fn = nn.Bilinear(dim, dim, 1)

    def forward(self, h1, h2, h3, h4, c1, c2):
        c_x1 = c1.expand_as(h1).contiguous()
        c_x2 = c2.expand_as(h2).contiguous()

        # positive
        sc_1 = self.fn(h1, c_x1).squeeze(1)
        sc_2 = self.fn(h2, c_x2).squeeze(1)

        # negative
        sc_3 = self.fn(h3, c_x1).squeeze(1)
        sc_4 = self.fn(h4, c_x2).squeeze(1)

        logits = th.cat((sc_1, sc_2, sc_3, sc_4))

        return logits
class LightGCN(nn.Module):
    def __init__(self, emb_dim=128, num_layers=3):
        super(LightGCN, self).__init__()
        self.emb_dim = emb_dim
        self.num_layers = num_layers
        self.alpha = 1 / (num_layers + 1)
        self.embedding = None

    def forward(self, norm_adj):
        norm_adj = torch.tensor(norm_adj, dtype=torch.float32).to(device)
        num_entities = norm_adj.shape[0]

        if self.embedding is None:
            self.embedding = nn.Embedding(num_entities, self.emb_dim)
            nn.init.xavier_uniform_(self.embedding.weight)
            self.embedding = self.embedding.to(norm_adj.device)

        initial_emb = self.embedding(torch.arange(num_entities).to(norm_adj.device))
        embeddings = [initial_emb]

        for _ in range(self.num_layers):
            emb = torch.sparse.mm(norm_adj, embeddings[-1])
            embeddings.append(emb)

        final_emb = sum([emb * self.alpha for emb in embeddings])
        return final_emb


class MVECCLCDD(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, decoder1):
        super(MVECCLCDD, self).__init__()
        set_global_seed(args.seed)
        self.SGCL = SGCL(1531, 1531, out_dim, 3, 0.01, 0.1, 0.01 ,0.2)
        self.encoder1 = GCN(in_dim, hid_dim, out_dim)
        self.encoder2 = GCN(in_dim, hid_dim, out_dim)

        self.encoder3 = GCN(in_dim, hid_dim, out_dim)
        self.encoder4 = GCN(in_dim, hid_dim, out_dim)

        self.LightGCN = LightGCN()

        self.pooling = AvgReadout()
        self.TKSA = TKSA()

        self.disc = Discriminator(out_dim)
        self.act_fn = nn.Sigmoid()

        self.local_mlp = nn.Linear(out_dim, out_dim)
        self.global_mlp = nn.Linear(out_dim, out_dim)
        self.mlp = nn.Linear(out_dim*3, out_dim)

        self.decoder1 = nn.Linear(out_dim * 4, decoder1)
        self.decoder2 = nn.Linear(decoder1, 1)
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, data_s, data_f, idx, association,s_adj,f_adj):
        feat, s_graph = data_s.x, data_s.edge_index
        shuff_feat, f_graph = data_f.x, data_f.edge_index
        h1 = self.encoder1(feat, s_graph)
        h2 = self.encoder2(feat, f_graph)

        h1 = self.local_mlp(h1)
        h2 = self.local_mlp(h2)

        v1, v2 = self.SGCL(s_graph)
        h3 = (v1 + v2)/2
        v3, v4 = self.SGCL(f_graph)
        h4 = (v3 + v4) / 2

        h3 = self.local_mlp(h3)
        h4 = self.local_mlp(h4)

        h7 = self.LightGCN(association)

        c1 = self.act_fn(self.global_mlp(self.pooling(h1)))
        c2 = self.act_fn(self.global_mlp(self.pooling(h2)))

        out = self.disc(h1, h2, h3, h4, c1, c2)
        h_com = (h1 + h2 +h7 ) /3

        result_horizontal = torch.cat((h1, h2 , h_com), dim=1)
        emb = self.mlp(result_horizontal)

        emb = self.TKSA(emb)

        if args.task_type == 'DDA':
            entity1 = emb[idx[0] + 1313]
            entity2 = emb[idx[1] + 271]


        if args.task_type == 'CDRA':
            entity1 = emb[idx[0]]
            entity2 = emb[idx[1] + 1313]

        add = entity1 + entity2
        product = entity1 * entity2
        concatenate = torch.cat((entity1, entity2), dim=1)

        feature = torch.cat((add, product, concatenate), dim=1)

        log1 = F.relu(self.decoder1(feature))
        log = self.decoder2(log1)
        return out, log , v1 , v2 , v3 , v4, emb

