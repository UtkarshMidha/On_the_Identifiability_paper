import torch
import utils
from mlp import MLP
from torch import nn
from torchdiffeq import odeint

omega_feasible_range = [0.0, 20.0]


class FeatureExtractor(nn.Module):
    def __init__(self, config):
        super(FeatureExtractor, self).__init__()
        dim_t = config['dim_t']
        activation = config['activation']
        arch_feat = config['arch_feat']
        num_units_feat = config['num_units_feat']
        self.dim_t = dim_t
        self.arch_feat = arch_feat
        self.num_units_feat = num_units_feat
        if arch_feat == 'mlp':
            hidlayers_feat = config['hidlayers_feat']
            self.func = MLP([dim_t * 2,]+hidlayers_feat+[num_units_feat,], activation, actfun_output=True)
        elif arch_feat == 'rnn':
            num_rnns_feat = config['num_rnns_feat']
            self.num_rnns_feat = num_rnns_feat
            self.func = nn.GRU(2, num_units_feat, num_layers=num_rnns_feat, bidirectional=False)
        else:
            raise ValueError('unknown feature type')

    def forward(self, x):
        n = x.shape[0]
        device = x.device
        if self.arch_feat == 'mlp':
            feat = self.func(x.reshape(n, -1))
        elif self.arch_feat == 'rnn':
            h_0 = torch.zeros(self.num_rnns_feat, n, self.num_units_feat, device=device)
            out, h_n = self.func(x.permute(1,0,2), h_0)
            feat = out[-1]
        return feat


class Decoders(nn.Module):
    def __init__(self, config):
        super(Decoders, self).__init__()
        dim_t = config['dim_t']
        dim_z_aux1 = config['dim_z_aux1']
        dim_z_aux2 = config['dim_z_aux2']
        activation = config['activation']
        no_phy = config['no_phy']
        x_lnvar = config['x_lnvar']
        self.register_buffer('param_x_lnvar', torch.ones(1)*x_lnvar)
        if dim_z_aux1 >= 0:
            hidlayers_aux1 = config['hidlayers_aux1_dec']
            self.func_aux1 = MLP([dim_z_aux1+4+1,]+hidlayers_aux1+[2,], activation)
        if dim_z_aux2 >= 0:
            hidlayers_aux2 = config['hidlayers_aux2_dec']
            dim_z_phy = 0 if no_phy else 1
            self.func_aux2_res = MLP([dim_z_phy+max(0, dim_z_aux1)+dim_z_aux2,]+hidlayers_aux2+[dim_t*2,], activation)


class Encoders(nn.Module):
    def __init__(self, config):
        super(Encoders, self).__init__()
        dim_t = config['dim_t']
        dim_z_aux1 = config['dim_z_aux1']
        dim_z_aux2 = config['dim_z_aux2']
        activation = config['activation']
        no_phy = config['no_phy']
        num_units_feat = config['num_units_feat']
        if dim_z_aux1 > 0:
            hidlayers_aux1_enc = config['hidlayers_aux1_enc']
            self.func_feat_aux1 = FeatureExtractor(config)
            self.func_z_aux1_mean = MLP([num_units_feat,]+hidlayers_aux1_enc+[dim_z_aux1,], activation)
            self.func_z_aux1_lnvar = MLP([num_units_feat,]+hidlayers_aux1_enc+[dim_z_aux1,], activation)
        if dim_z_aux2 > 0:
            hidlayers_aux2_enc = config['hidlayers_aux2_enc']
            self.func_feat_aux2 = FeatureExtractor(config)
            self.func_z_aux2_mean = MLP([num_units_feat,]+hidlayers_aux2_enc+[dim_z_aux2,], activation)
            self.func_z_aux2_lnvar = MLP([num_units_feat,]+hidlayers_aux2_enc+[dim_z_aux2,], activation)
        if not no_phy:
            hidlayers_unmixer = config['hidlayers_unmixer']
            hidlayers_omega = config['hidlayers_omega']
            input_dim = dim_t * (2 + max(dim_z_aux1, 0) + max(dim_z_aux2, 0))
            output_dim = dim_t * 2
            self.func_unmixer_res = MLP([input_dim,] + hidlayers_unmixer + [output_dim,], activation)
            self.func_feat_phy = FeatureExtractor(config)
            self.func_omega_mean = nn.Sequential(MLP([num_units_feat,]+hidlayers_omega+[1,], activation), nn.Softplus())
            self.func_omega_lnvar = MLP([num_units_feat,]+hidlayers_omega+[1,], activation)


class Physics(nn.Module):
    def __init__(self):
        super(Physics, self).__init__()

    def forward(self, G, yy, m_ratio=1.0):
        G = G.view(-1)
        if isinstance(m_ratio, torch.Tensor):
            m_ratio = m_ratio.view(-1)

        L1, L2 = 1.0, 1.0
        theta1, z1, theta2, z2 = yy[:, 0], yy[:, 1], yy[:, 2], yy[:, 3]
        
        c, s = torch.cos(theta1 - theta2), torch.sin(theta1 - theta2)
        
        theta1_dot = z1
        z1_dot = (m_ratio * G * torch.sin(theta2) * c - m_ratio * s * (L1 * z1**2 * c + L2 * z2**2) - (1 + m_ratio) * G * torch.sin(theta1)) / (L1 * (1 + m_ratio * s**2))
        theta2_dot = z2
        z2_dot = ((1 + m_ratio) * (L1 * z1**2 * s - G * torch.sin(theta2) + G * torch.sin(theta1) * c) + m_ratio * L2 * z2**2 * s * c) / (L2 * (1 + m_ratio * s**2))

        return torch.stack([theta1_dot, z1_dot, theta2_dot, z2_dot], dim=1)


class VAE(nn.Module):
    def __init__(self, config):
        super(VAE, self).__init__()
        self.dim_t = config['dim_t']
        self.dim_z_aux1 = config['dim_z_aux1']
        self.dim_z_aux2 = config['dim_z_aux2']
        self.range_omega = config['range_omega']
        self.activation = config['activation']
        self.dt = config['dt']
        self.intg_lev = config['intg_lev']
        self.ode_solver = config['ode_solver']
        self.no_phy = config['no_phy']
        self.dec = Decoders(config)
        self.enc = Encoders(config)
        self.physics_model = Physics()
        self.dt_intg = self.dt / float(self.intg_lev)
        self.len_intg = (self.dim_t - 1) * self.intg_lev + 1
        self.register_buffer('t_intg', torch.linspace(0.0, self.dt_intg * (self.len_intg - 1), self.len_intg))

    def priors(self, n, device, context):
        prior_omega_stat = {
            'mean': torch.ones(n, 1, device=device) * 0.5 * (self.range_omega[0] + self.range_omega[1]),
            'lnvar': 2.0 * torch.log(torch.ones(n, 1, device=device) * max(1e-3, 0.866 * (self.range_omega[1] - self.range_omega[0])))}
        K = context.shape[1]
        if self.dim_z_aux1 > 0:
            if K > 0:
                D_feature_aux1 = [self.enc.func_feat_aux1(context[:, k]) for k in range(K)]
                feature_aux1 = sum(D_feature_aux1) / len(D_feature_aux1)
                prior_z_aux1_stat = {
                    'mean': self.enc.func_z_aux1_mean(feature_aux1),
                    'lnvar': self.enc.func_z_aux1_lnvar(feature_aux1)}
            else:
                prior_z_aux1_stat = {
                    'mean': torch.zeros(n, self.dim_z_aux1, device=device),
                    'lnvar': torch.zeros(n, self.dim_z_aux1, device=device)}
        else:
            prior_z_aux1_stat = {
                'mean': torch.zeros(n, max(0, self.dim_z_aux1), device=device),
                'lnvar': torch.zeros(n, max(0, self.dim_z_aux1), device=device)}
        if self.dim_z_aux2 > 0:
            if K > 0:
                D_feature_aux2 = [self.enc.func_feat_aux2(context[:, k]) for k in range(K)]
                feature_aux2 = sum(D_feature_aux2) / len(D_feature_aux2)
                prior_z_aux2_stat = {
                    'mean': self.enc.func_z_aux2_mean(feature_aux2),
                    'lnvar': self.enc.func_z_aux2_lnvar(feature_aux2)}
            else:
                prior_z_aux2_stat = {
                    'mean': torch.zeros(n, self.dim_z_aux2, device=device),
                    'lnvar': torch.zeros(n, self.dim_z_aux2, device=device)}
        else:
            prior_z_aux2_stat = {
                'mean': torch.zeros(n, max(0, self.dim_z_aux2), device=device),
                'lnvar': torch.zeros(n, max(0, self.dim_z_aux2), device=device)}
        return prior_omega_stat, prior_z_aux1_stat, prior_z_aux2_stat

    def generate_physonly(self, omega, init_y):
        n = omega.shape[0]
        device = omega.device
        def ODEfunc(t, yy):
            return self.physics_model(omega, yy)
        initcond = torch.cat([init_y, torch.zeros(n, 2, device=device)], dim=1)
        # CORRECTED: Relaxed solver tolerances
        yy_seq = odeint(ODEfunc, initcond, self.t_intg, method=self.ode_solver, rtol=1e-4, atol=1e-4)
        y_seq = yy_seq[::self.intg_lev, :, [0, 2]].permute(1, 0, 2)
        return y_seq

    def decode(self, omega, z_aux1, z_aux2, init_y, full=False):
        n = omega.shape[0]
        device = omega.device
        
        def ODEfunc(t, _yy):
            yy_PA = _yy[:, :4]
            if full:
                yy_P = _yy[:, 4:]
            
            yy_dot_phy_PA = self.physics_model(omega, yy_PA) if not self.no_phy else torch.zeros(n, 4, device=device)
            if full:
                yy_dot_phy_P = self.physics_model(omega, yy_P, m_ratio=z_aux1) if not self.no_phy else torch.zeros(n, 4, device=device)
            
            if self.dim_z_aux1 >= 0:
                 d_vel = self.dec.func_aux1(torch.cat([z_aux1, yy_PA, t.expand(n, 1)], dim=1))
                 yy_dot_aux_PA = torch.cat([torch.zeros(n, 1, device=device), d_vel[:,0:1], torch.zeros(n, 1, device=device), d_vel[:,1:2]], dim=1)
            else:
                yy_dot_aux_PA = torch.zeros(n, 4, device=device)
            
            if full:
                return torch.cat([yy_dot_phy_PA + yy_dot_aux_PA, yy_dot_phy_P], dim=1)
            else:
                return yy_dot_phy_PA + yy_dot_aux_PA
                
        tmp = torch.zeros(n, 2, device=device)
        if full:
            initcond = torch.cat([init_y, tmp, init_y, tmp.clone()], dim=1)
        else:
            initcond = torch.cat([init_y, tmp], dim=1)
        
        # CORRECTED: Relaxed solver tolerances
        yy_seq = odeint(ODEfunc, initcond, self.t_intg, method=self.ode_solver, rtol=1e-4, atol=1e-4)
        yy_seq = yy_seq[::self.intg_lev].permute(1, 0, 2)
        
        y_seq_PA = yy_seq[:, :, [0,2]]
        if full:
            y_seq_P = yy_seq[:, :, [4,6]]
            
        x_PA = y_seq_PA
        x_PAB = x_PA.clone()
        if full:
            x_P = y_seq_P
            x_PB = x_P.clone()
            
        if self.dim_z_aux2 >= 0:
            res_shape = x_PAB.shape
            res = self.dec.func_aux2_res(torch.cat((omega, z_aux1, z_aux2), dim=1)).view(res_shape)
            x_PAB += res
            if full:
                x_PB += res
        
        if full:
            return x_PAB, x_PA, x_PB, x_P, self.dec.param_x_lnvar
        else:
            return x_PAB, self.dec.param_x_lnvar

    def encode(self, x, x_context):
        n = x.shape[0]
        device = x.device
        K = x_context.shape[1]
        data = torch.cat((x.unsqueeze(1), x_context), dim=1)

        if self.dim_z_aux1 > 0:
            D_feature_aux1 = [self.enc.func_feat_aux1(data[:, k]) for k in range(K + 1)]
            feature_aux1 = sum(D_feature_aux1) / len(D_feature_aux1)
            z_aux1_stat = {'mean': self.enc.func_z_aux1_mean(feature_aux1),
                           'lnvar': self.enc.func_z_aux1_lnvar(feature_aux1)}
        else:
            z_aux1_stat = {'mean': torch.empty(n, 0, device=device),
                           'lnvar': torch.empty(n, 0, device=device)}
        if self.dim_z_aux2 > 0:
            D_feature_aux2 = [self.enc.func_feat_aux2(data[:, k]) for k in range(K + 1)]
            feature_aux2 = sum(D_feature_aux2) / len(D_feature_aux2)
            z_aux2_stat = {'mean': self.enc.func_z_aux2_mean(feature_aux2),
                           'lnvar': self.enc.func_z_aux2_lnvar(feature_aux2)}
        else:
            z_aux2_stat = {'mean': torch.empty(n, 0, device=device),
                           'lnvar': torch.empty(n, 0, device=device)}

        if not self.no_phy:
            z1_mean_expanded = z_aux1_stat['mean'].unsqueeze(1).repeat(1, x.shape[1], 1)
            z2_mean_expanded = z_aux2_stat['mean'].unsqueeze(1).repeat(1, x.shape[1], 1)
            mlp_input = torch.cat((x, z1_mean_expanded, z2_mean_expanded), dim=2).view(x.shape[0], -1)
            unmixed_res = self.enc.func_unmixer_res(mlp_input).view(x.shape[0], x.shape[1], 2)
            unmixed = x + unmixed_res

            feature_phy = self.enc.func_feat_phy(unmixed)
            omega_stat = {'mean': self.enc.func_omega_mean(feature_phy),
                          'lnvar': self.enc.func_omega_lnvar(feature_phy)}
        else:
            unmixed = torch.zeros(n, self.dim_t, 2, device=device)
            omega_stat = {'mean': torch.empty(n, 0, device=device),
                          'lnvar': torch.empty(n, 0, device=device)}
        return omega_stat, z_aux1_stat, z_aux2_stat, unmixed

    def draw(self, omega_stat, z_aux1_stat, z_aux2_stat, hard_z=False):
        if not hard_z:
            omega = utils.draw_normal(omega_stat['mean'], omega_stat['lnvar'])
            z_aux1 = utils.draw_normal(z_aux1_stat['mean'], z_aux1_stat['lnvar'])
            z_aux2 = utils.draw_normal(z_aux2_stat['mean'], z_aux2_stat['lnvar'])
        else:
            omega = omega_stat['mean'].clone()
            z_aux1 = z_aux1_stat['mean'].clone()
            z_aux2 = z_aux2_stat['mean'].clone()
        omega = torch.max(torch.ones_like(omega) * omega_feasible_range[0], omega)
        omega = torch.min(torch.ones_like(omega) * omega_feasible_range[1], omega)
        return omega, z_aux1, z_aux2

    def forward(self, x, x_context, init_y, reconstruct=True, hard_z=False):
        omega_stat, z_aux1_stat, z_aux2_stat, _ = self.encode(x, x_context)
        if not reconstruct:
            return omega_stat, z_aux1_stat, z_aux2_stat
        
        x_mean, x_lnvar = self.decode(*self.draw(omega_stat, z_aux1_stat, z_aux2_stat, hard_z=hard_z),
                                      init_y, full=False)
        return omega_stat, z_aux1_stat, z_aux2_stat, x_mean, x_lnvar