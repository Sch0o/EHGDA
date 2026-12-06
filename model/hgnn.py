import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffPool(nn.Module):
    def __init__(self, input_dim, out_dim):
        super(DiffPool, self).__init__()
        self.op_dim = input_dim
        self.out_dim = out_dim
        self.max_distance = 5

        self.combo_W_k = nn.Linear(out_dim, out_dim, bias=False)
        self.combo_W_v = nn.Linear(out_dim, out_dim, bias=False)
        self.combo_pooling_query = nn.Parameter(torch.randn(1, out_dim))

        self.job_W_k = nn.Linear(out_dim, out_dim, bias=False)
        self.job_W_v = nn.Linear(out_dim, out_dim, bias=False)
        self.job_pooling_query = nn.Parameter(torch.randn(1, out_dim))
        self.position_bias = nn.Embedding(2 * self.max_distance + 1, 1)

        self.graph_W_k = nn.Linear(out_dim, out_dim, bias=False)
        self.graph_W_v = nn.Linear(out_dim, out_dim, bias=False)
        self.graph_pooling_query = nn.Parameter(torch.randn(1, out_dim))

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, out_dim * 2),
            nn.ReLU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def reset_parameters(self):
        gain = 1.414
        nn.init.xavier_normal_(self.combo_W_k.weight, gain=gain)
        nn.init.xavier_normal_(self.combo_W_v.weight, gain=gain)
        nn.init.xavier_normal_(self.job_W_k.weight, gain=gain)
        nn.init.xavier_normal_(self.job_W_v.weight, gain=gain)
        nn.init.xavier_normal_(self.graph_W_k.weight, gain=gain)
        nn.init.xavier_normal_(self.graph_W_k.weight, gain=gain)
        nn.init.xavier_normal_(self.graph_W_v.weight, gain=gain)
        nn.init.xavier_normal_(self.job_pooling_query, gain=gain)
        nn.init.xavier_normal_(self.combo_pooling_query, gain=gain)

    def combo_pool(self, x, adj):
        batch_size, op_num, machine_num, feat_dim = x.shape

        K = self.combo_W_k(x)
        V = self.combo_W_v(x)

        Q = self.combo_pooling_query.expand(batch_size, op_num, -1).unsqueeze(2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.out_dim ** 0.5)

        adj_mask = adj.unsqueeze(2).float()
        scores = scores.masked_fill(adj_mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)

        pooled = torch.matmul(attention_weights, V)
        pooled = pooled.squeeze(2)

        return pooled

    def job_pool(self, x, job_assignment, op_pos):
        batch_size, op_num, feat_dim = x.shape
        job_num = job_assignment.max().item() + 1

        K = self.job_W_k(x)
        V = self.job_W_v(x)

        job_masks = F.one_hot(job_assignment, num_classes=job_num).transpose(-1, -2).bool()

        query = self.job_pooling_query.view(1, 1, -1).expand(batch_size, job_num, -1)

        scores = torch.einsum('bjd,bod->bjo', query, K)

        scores = scores / (feat_dim ** 0.5)

        pos_indices = op_pos + self.max_distance
        pos_indices = torch.clamp(pos_indices, 0, 2 * self.max_distance)
        pos_bias = self.position_bias(pos_indices).squeeze(-1)
        pos_bias_expanded = pos_bias.unsqueeze(1).expand(-1, job_num, -1)
        scores = scores + pos_bias_expanded

        scores.masked_fill_(~job_masks, -1e9)

        attention_weights = F.softmax(scores, dim=-1)

        pooled = torch.einsum('bjo,bod->bjd', attention_weights, V)

        return pooled

    def graph_pool(self, x):
        batch_size, job_num, feat_dim = x.shape

        K = self.graph_W_k(x)
        V = self.graph_W_v(x)

        query = self.graph_pooling_query.unsqueeze(0)
        query = query.expand(batch_size, 1, -1)

        scores = torch.matmul(query, K.transpose(-2, -1)) / (self.out_dim ** 0.5)
        attention_weights = F.softmax(scores, dim=-1)

        graph_repr = torch.matmul(attention_weights, V)
        graph_repr = graph_repr.squeeze(1)

        return graph_repr

    def forward(self, combo_feat, op_m_adj, job_assignment, op_pos):
        combo_feat = self.mlp(combo_feat)
        op_embedding = self.combo_pool(combo_feat, op_m_adj)
        job_embedding = self.job_pool(op_embedding, job_assignment, op_pos)
        graph_embedding = self.graph_pool(job_embedding)
        return graph_embedding


class ComboEmbedding(nn.Module):
    def __init__(self, combo_dim, hidden_dim, out_dim):
        super(ComboEmbedding, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(combo_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, combo_feat):
        return self.mlp(combo_feat)


class CrossComboAttention(nn.Module):
    def __init__(self, input_dim, out_dim):
        super(CrossComboAttention, self).__init__()
        self.input_dim = input_dim
        self.out_dim = out_dim

        self.op_W_q = nn.Linear(input_dim, out_dim, bias=False)
        self.op_W_k = nn.Linear(input_dim, out_dim, bias=False)
        self.op_W_v = nn.Linear(input_dim, out_dim, bias=False)

        self.m_W_q = nn.Linear(input_dim, out_dim, bias=False)
        self.m_W_k = nn.Linear(input_dim, out_dim, bias=False)
        self.m_W_v = nn.Linear(input_dim, out_dim, bias=False)

        self.reset_parameters()
        self.leaky_relu = nn.LeakyReLU(0.2)

    def reset_parameters(self):
        gain = 1.414
        nn.init.xavier_normal_(self.op_W_q.weight, gain=gain)
        nn.init.xavier_normal_(self.op_W_k.weight, gain=gain)
        nn.init.xavier_normal_(self.op_W_v.weight, gain=gain)

        nn.init.xavier_normal_(self.m_W_q.weight, gain=gain)
        nn.init.xavier_normal_(self.m_W_k.weight, gain=gain)
        nn.init.xavier_normal_(self.m_W_v.weight, gain=gain)

    def attn_across_machines(self, combo_feat, op_m_adj):
        batch_size, op_num, machine_num, feat_dim = combo_feat.shape

        mask = op_m_adj.unsqueeze(-1) * op_m_adj.unsqueeze(-2)

        eye_mask = ~torch.eye(machine_num, dtype=torch.bool, device=combo_feat.device)
        eye_mask = eye_mask.unsqueeze(0).unsqueeze(0)
        mask = mask * eye_mask

        Q = self.op_W_q(combo_feat)
        K = self.op_W_k(combo_feat)
        V = self.op_W_v(combo_feat)

        hidden_dim = Q.shape[-1]

        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (hidden_dim ** 0.5)

        attention_scores = attention_scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(attention_scores, dim=-1)

        combo_to_combo_feat = torch.matmul(attention_weights, V)

        valid_mask = mask.sum(dim=-1) > 0
        valid_mask = valid_mask.unsqueeze(-1)

        combo_to_combo_feat = combo_to_combo_feat * valid_mask

        return combo_to_combo_feat

    def attn_across_ops(self, combo_feat, op_m_adj):
        batch_size, op_num, machine_num, feat_dim = combo_feat.shape

        combo_feat_transposed = combo_feat.transpose(1, 2)
        op_m_adj_transposed = op_m_adj.transpose(1, 2)

        mask = op_m_adj_transposed.unsqueeze(-1) * op_m_adj_transposed.unsqueeze(-2)

        eye_mask = ~torch.eye(op_num, dtype=torch.bool, device=combo_feat.device)
        mask = mask * eye_mask.unsqueeze(0).unsqueeze(0)

        Q = self.m_W_q(combo_feat_transposed)
        K = self.m_W_k(combo_feat_transposed)
        V = self.m_W_v(combo_feat_transposed)

        hidden_dim = Q.shape[-1]
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (hidden_dim ** 0.5)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1)

        output = torch.matmul(weights, V)

        valid_mask = (mask.sum(dim=-1) > 0).unsqueeze(-1)
        output = output * valid_mask

        output = output.transpose(1, 2)

        return output

    def forward(self, combo_feat, op_m_adj):
        attn_across_machines = self.attn_across_machines(combo_feat, op_m_adj)
        attn_across_ops = self.attn_across_ops(combo_feat, op_m_adj)

        return combo_feat + 0.5 * attn_across_machines + 0.5 * attn_across_ops


class HierarchicalLayer(nn.Module):

    def __init__(self, op_dim, machine_dim, edge_dim, out_dim, use_edge_enhancement=True):
        super(HierarchicalLayer, self).__init__()
        self.out_dim = out_dim
        self.use_edge_enhancement = use_edge_enhancement

        self.op_mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim * 4),
            nn.ReLU(),
            nn.Linear(out_dim * 4, out_dim),
        )
        self.machine_mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim * 4),
            nn.ReLU(),
            nn.Linear(out_dim * 4, out_dim),
        )
        if self.use_edge_enhancement:
            self.edge_mlp = nn.Sequential(
                nn.Linear(out_dim * 3, out_dim * 4),
                nn.ReLU(),
                nn.Linear(out_dim * 4, out_dim),
            )

        self.fc_op_sum = nn.Linear(op_dim, out_dim)

        self.fc_op = nn.Linear(op_dim, out_dim, bias=False)
        self.fc_machine = nn.Linear(machine_dim, out_dim, bias=False)
        if self.use_edge_enhancement:
            self.fc_edge1 = nn.Linear(edge_dim, out_dim, bias=False)

        self.fc_op1 = nn.Linear(op_dim, out_dim, bias=False)
        self.fc_machine1 = nn.Linear(machine_dim, out_dim, bias=False)

        self.fc_op2 = nn.Linear(op_dim, out_dim, bias=False)
        self.fc_machine2 = nn.Linear(machine_dim, out_dim, bias=False)
        if self.use_edge_enhancement:
            self.fc_edge2 = nn.Linear(edge_dim, out_dim, bias=False)

        if self.use_edge_enhancement:
            self.fc_op3 = nn.Linear(op_dim, out_dim, bias=False)
            self.fc_machine3 = nn.Linear(machine_dim, out_dim, bias=False)
            self.fc_edge = nn.Linear(edge_dim, out_dim, bias=False)

        self.attn_op_to_op = nn.Parameter(torch.empty(size=(2 * out_dim, 1)))
        self.attn_op_machine = nn.Linear(2 * out_dim, 1, bias=False)
        self.attn_machine_op = nn.Linear(2 * out_dim, 1, bias=False)
        self.attn_m_to_m = nn.Linear(2 * out_dim, 1, bias=False)

        self.reset_parameters()
        self.leaky_relu = nn.LeakyReLU(0.2)

    def reset_parameters(self):
        gain = 1.414

        nn.init.xavier_normal_(self.fc_op_sum.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_machine.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_op.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_op1.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_machine1.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_op2.weight, gain=gain)
        nn.init.xavier_normal_(self.fc_machine2.weight, gain=gain)
        if self.use_edge_enhancement:
            nn.init.xavier_normal_(self.fc_op3.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_machine3.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_edge.weight, gain=gain)

        nn.init.xavier_normal_(self.attn_op_machine.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_machine_op.weight, gain=gain)
        nn.init.xavier_normal_(self.attn_op_to_op, gain=gain)
        nn.init.xavier_normal_(self.attn_m_to_m.weight, gain=gain)

    def op_to_op_attention(self, op_feat, op_mask):
        Wh = self.fc_op(op_feat)
        sz_b, N, _ = Wh.size()

        Wh_concat = torch.stack([Wh.roll(1, dims=1), Wh, Wh.roll(-1, dims=1)], dim=-2)

        Wh1 = torch.matmul(Wh, self.attn_op_to_op[:self.out_dim, :])
        Wh2 = torch.matmul(Wh, self.attn_op_to_op[self.out_dim:, :])

        Wh2_concat = torch.stack([Wh2.roll(1, dims=1), Wh2, Wh2.roll(-1, dims=1)], dim=-1)

        e = Wh1.unsqueeze(-1) + Wh2_concat
        e = self.leaky_relu(e)

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(op_mask.unsqueeze(-2) > 0, zero_vec, e)

        attention = F.softmax(attention, dim=-1)
        h_new = torch.matmul(attention, Wh_concat).squeeze(-2)

        return h_new

    def m_to_m_attention(self, m_feat, m_m_adj):
        batch_size, m, d_m = m_feat.shape
        m_feat = self.fc_machine(m_feat)
        h_mk = m_feat.unsqueeze(2).expand(-1, -1, m, -1)
        h_mq = m_feat.unsqueeze(1).expand(-1, m, -1, -1)
        concat_features = torch.cat([
            h_mk,
            h_mq
        ], dim=-1)
        e = self.attn_m_to_m(concat_features).squeeze(-1)
        e = self.leaky_relu(e)
        zero_vec = -9e15 * torch.ones_like(e)
        e = torch.where(m_m_adj > 0, e, zero_vec)
        e = F.softmax(e, dim=-1)
        m_feat = torch.matmul(e, m_feat)
        return m_feat

    def op_to_machine_attention(self, op_feat, machine_feat, op_m_adj):
        B, num_ops, num_machines = op_m_adj.shape

        op_feat = self.fc_op2(op_feat)
        machine_feat = self.fc_machine2(machine_feat)

        op_feat_exp = op_feat.unsqueeze(2).expand(-1, -1, num_machines, -1)
        feat_m_exp = machine_feat.unsqueeze(1).expand(-1, num_ops, -1, -1)

        cat_feat = torch.cat([op_feat_exp, feat_m_exp], dim=-1)

        e = self.attn_op_machine(cat_feat).squeeze(-1)
        e = self.leaky_relu(e)
        zero_vec = -9e15 * torch.ones_like(e)
        e = torch.where(op_m_adj > 0, e, zero_vec)
        e = F.softmax(e, dim=1)
        has_connection = (op_m_adj > 0).any(dim=1, keepdim=True).float()
        e = e * has_connection

        e_transposed = e.transpose(1, 2)
        op_to_m_feat = torch.matmul(e_transposed, op_feat)
        return op_to_m_feat

    def machine_to_op_attention(self, op_feat, machine_feat, op_m_adj):
        B, num_ops, num_machines = op_m_adj.shape
        op_feat = self.fc_op1(op_feat)
        machine_feat = self.fc_machine1(machine_feat)
        op_feat_exp = op_feat.unsqueeze(2).expand(-1, -1, num_machines, -1)
        feat_m_exp = machine_feat.unsqueeze(1).expand(-1, num_ops, -1, -1)
        cat_feat = torch.cat([op_feat_exp, feat_m_exp], dim=-1)
        e = self.attn_machine_op(cat_feat).squeeze(-1)
        e = self.leaky_relu(e)
        zero_vec = -9e15 * torch.ones_like(e)
        e = torch.where(op_m_adj > 0, e, zero_vec)
        e = F.softmax(e, dim=-1)
        has_connection = (op_m_adj > 0).any(dim=-1, keepdim=True).float()
        e = e * has_connection
        m_to_op_feat = torch.matmul(e, machine_feat)
        return m_to_op_feat

    def op_m_to_edge(self, op_feat, machine_feat, edge_feat, op_m_adj):
        B, num_ops, num_machines = op_m_adj.shape
        op_feat = self.fc_op3(op_feat)
        machine_feat = self.fc_machine3(machine_feat)
        edge_feat = self.fc_edge(edge_feat)
        op_feat_exp = op_feat.unsqueeze(2).expand(-1, -1, num_machines, -1)
        m_feat_exp = machine_feat.unsqueeze(1).expand(-1, num_ops, -1, -1)
        cat_feat = torch.cat([op_feat_exp, m_feat_exp, edge_feat], dim=-1)
        edge_feat = self.edge_mlp(cat_feat)
        return edge_feat

    def forward(self, op_feat, machine_feat, op_mask, m_m_adj, candidate, op_m_adj, edge_feat):
        candidate_expanded = candidate.unsqueeze(-1)
        feat_op = torch.gather(op_feat, 1, candidate_expanded.expand(-1, -1, op_feat.size(-1)))
        c_op_m_adj = torch.gather(op_m_adj, 1, candidate_expanded.expand(-1, -1, op_m_adj.size(-1)))

        op_to_m_feat = self.op_to_machine_attention(op_feat, machine_feat, op_m_adj)
        m_to_op_feat = self.machine_to_op_attention(op_feat, machine_feat, op_m_adj)
        updated_op_feat = self.op_to_op_attention(op_feat, op_mask)
        updated_m_feat = self.m_to_m_attention(machine_feat, m_m_adj)

        if self.use_edge_enhancement:
            edge_feat = self.op_m_to_edge(feat_op, machine_feat, edge_feat, c_op_m_adj)
        op_feat = self.op_mlp(updated_op_feat + m_to_op_feat)
        machine_feat = self.machine_mlp(updated_m_feat + op_to_m_feat)

        return op_feat, machine_feat, edge_feat


class MultiLayerGNN(nn.Module):
    def __init__(self, cfg):
        super(MultiLayerGNN, self).__init__()
        self.op_dim = cfg.op_features_dim
        self.m_dim = cfg.machine_features_dim
        self.edge_dim = cfg.edge_features_dim
        self.num_layers = 3
        self.output_dim = cfg.gnn_output_dim
        self.hidden_dim = cfg.gnn_hidden_dim
        self.edge_mode = getattr(cfg, 'edge_mode', 'enhanced')
        self.om_mode = getattr(cfg, 'om_mode', 'attention')
        self.op_pooling = 'legacy_nonzero'
        self.deleted_op_features = getattr(cfg, 'deleted_op_features', 'zero')
        self.use_edge_enhancement = self.edge_mode == 'enhanced'
        self.use_om_da = self.om_mode == 'attention'
        self.layers = nn.ModuleList()
        self.layers.append(HierarchicalLayer(self.op_dim, self.m_dim, self.edge_dim, self.hidden_dim,
                                             self.use_edge_enhancement))
        self.layers.append(HierarchicalLayer(self.hidden_dim, self.hidden_dim, self.hidden_dim, self.hidden_dim,
                                             self.use_edge_enhancement))
        self.layers.append(HierarchicalLayer(self.hidden_dim, self.hidden_dim, self.hidden_dim, self.output_dim,
                                             self.use_edge_enhancement))

        edge_representation_dim = self.output_dim if self.use_edge_enhancement else self.edge_dim
        combo_input_dim = self.output_dim * 2 + edge_representation_dim
        self.combo_input_dim = combo_input_dim
        if self.use_om_da:
            self.combo_embedding = ComboEmbedding(combo_input_dim, 64, self.output_dim * 3)
            self.diffAttn = CrossComboAttention(self.output_dim * 3, self.output_dim * 3)
            local_actor_dim = self.output_dim * 3
        else:
            local_actor_dim = combo_input_dim
        self.actor_input_dim = local_actor_dim + self.output_dim * 2

    def forward(self, op_m_adj, op_feat, machine_feat, edge_feat, op_mask, candidate):
        h_op = op_feat
        h_machine = machine_feat
        h_edge = edge_feat

        indices = candidate.unsqueeze(-1).expand(-1, -1, op_m_adj.size(-1))
        job_m_adj = torch.gather(op_m_adj, 1, indices)
        m_op_adj = job_m_adj.transpose(1, 2)
        m_m_intersection = torch.bmm(m_op_adj, m_op_adj.transpose(1, 2))
        m_m_adj = (m_m_intersection > 0)
        self_mask = torch.eye(
            m_m_adj.size(-1), dtype=torch.bool, device=m_m_adj.device
        ).unsqueeze(0)
        m_m_adj = m_m_adj | self_mask

        for i in range(self.num_layers):
            h_op, h_machine, h_edge = self.layers[i](h_op, h_machine, op_mask, m_m_adj,
                                                     candidate, op_m_adj, h_edge)

        op_pooled = self.nonzero_averaging(h_op)
        machine_pooled = self.nonzero_averaging(h_machine)
        global_features = torch.cat((op_pooled, machine_pooled), dim=1)

        batch_size, num_candidate = candidate.shape
        num_machines = h_machine.size(1)
        global_repeated = global_features.unsqueeze(1).unsqueeze(1).expand(-1, num_candidate, num_machines, -1)
        m_repeated = h_machine.unsqueeze(1).expand(-1, num_candidate, -1, -1)

        indices = candidate.unsqueeze(-1).expand(-1, -1, h_op.size(-1))
        candidate_features = torch.gather(h_op, 1, indices)
        op_repeated = candidate_features.unsqueeze(2).expand(-1, -1, num_machines, -1)
        concat_fea = torch.cat((op_repeated, m_repeated, h_edge), dim=-1)

        if self.use_om_da:
            combo_embedding = self.combo_embedding(concat_fea)
            x = self.diffAttn(combo_embedding, job_m_adj)
        else:
            x = concat_fea
        x = torch.cat((x, global_repeated), dim=-1)

        return x, global_features

    def nonzero_averaging(self, x):
        b = x.sum(dim=-2)
        y = torch.count_nonzero(x, dim=-1)
        z = (y != 0).sum(dim=-1, keepdim=True)
        p = 1 / z
        p[z == 0] = 0
        return torch.mul(p, b)
