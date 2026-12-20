"""D21. Double precision computation of the two integrated gradients in (10).
The check in (11) uses only the MF scores and these gradients. The endpoint
scores after rounding enter the identity tests only. No trained code runs
at import time. All tensor operations use FP64 and time is zero based.
"""
from pathlib import Path
import hashlib
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
PROTO = HERE.parent / "PROTOKOL.md"
CHECKPOINT = SOURCE / "Terra_Takip" / "D07_61f2114d520d71f8" / "common_model_calibrated.pt"
CHECKSUM = "271a7bd1d58afe80c75e5f5de1bbc5a46f9b35c237785864c47adc675a0a8097"
PROTOCOL_HASH = "4123da0a6c188221921bc8bf4dd807e9191c30447fcec57c90fc95c0bcaf05ab"
T, H, C, R = 100, 256, 20, 19
F64 = torch.float64
BETA, EPS = 5., 1e-5

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load():
    if digest(PROTO) != PROTOCOL_HASH or digest(CHECKPOINT) != CHECKSUM:
        raise ValueError("Protocol or checkpoint mismatch")
    o = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    required = dict(dataset="shd_T100_700", n_in=700, n_classes=C, n_hidden=H,
                    n_layers=2, k_modes=8, ct_exact=True, complex_poles=False,
                    norm_type="batchnorm", readout_pool="mean", seeds=[71001],
                    beta_end=BETA, dt_factor=1)
    if not all(o["cfg"][k] == v for k, v in required.items()):
        raise ValueError("Model mismatch")
    return o["state"]

def impulse(w, prefix):
    # The input is constant over each unit interval. The first impulse
    # coefficient includes that interval's integrated input contribution.
    lam = -w[prefix+"raw_lam"].exp()
    lag = torch.arange(T, device=lam.device, dtype=F64)
    channel = w[prefix+"mix"] * torch.expm1(lam) / lam
    return (channel[..., None] * torch.exp(lam[..., None] * lag)).sum(1)

def spikes(p, audit=False):
    # Form exactly the half-up rule used in the reference network.
    s = torch.cumsum(p, dim=1)
    c = torch.floor(s + .5)
    z = torch.diff(c, dim=1, prepend=torch.zeros_like(c[:, :1]))
    if not audit:
        return z
    gap = ((s - s.floor()) - .5).abs().amin((1,2))
    return z, gap, ((z != 0) & (z != 1)).any((1,2))

def integrated_slope(a, b):
    """Stable integral of sigmoid' from a to b along a straight segment.

    With h=max(a,b), l=min(a,b), D=h-l, the secant is
    sigmoid(h)*sigmoid(-l)*(1-exp(-D))/D. At D=0 the last factor
    has limit one. This avoids subtracting two saturated sigmoid values.
    """
    hi, lo = torch.maximum(a,b), torch.minimum(a,b)
    delta = hi - lo
    nz = delta > 0
    factor = torch.where(nz, -torch.expm1(-delta)/torch.where(nz,delta,1.), 1.)
    return torch.sigmoid(hi)*torch.sigmoid(-lo)*factor

def half_variation(g):
    # g dimensions (..., T, neuron). Include the terminal jump to zero.
    return .5*(torch.diff(g, dim=-2).abs().sum((-1,-2)) + g[..., -1,:].abs().sum(-1))

class Hidden:
    def __init__(self, w, n):
        p = f"layers.{n}."
        self.W = w[p+"proj.weight"]
        self.bias = w[p+"proj.bias"]
        i = torch.arange(T, device=self.W.device)
        tms = i[:,None]-i[None,:]
        self.impulse = impulse(w, p+"dend.")
        self.K = (self.impulse[:,tms.clamp_min(0)]*(tms >= 0)).contiguous()
        self.Kt = self.K.transpose(1,2).contiguous()
        self.mu = w[p+"norm.running_mean"]
        self.scale = (BETA*w[p+"norm.weight"]) / (w[p+"norm.running_var"]+EPS).sqrt()
        self.offset = BETA*(w[p+"norm.bias"] - w[p+"theta"])

    def preactivation(self, x):
        proj = F.linear(x, self.W, self.bias)
        filtered = torch.bmm(self.K, proj.permute(2,1,0).contiguous())
        return (filtered.permute(2,1,0).contiguous()-self.mu)*self.scale + self.offset

    def adjoint(self, g, slope):
        # g[b,j,t,i] is the margin gradient at second-layer output.
        # The only nonlinearity below layer one is one sigmoid. Its
        # preactivation is affine on the path. Propagate the integrated
        # slope through frozen BN, the causal filter and the projection.
        B = len(g)
        dz = g * (slope*self.scale)[:,None,:,:]
        dz = dz.permute(3,2,0,1).reshape(H,T,-1).contiguous()
        dproj = torch.bmm(self.Kt,dz).reshape(H,T,B,R)
        return dproj.permute(2,3,1,0).contiguous() @ self.W

class Network:
    def __init__(self, parameters, device):
        w = {k: v.to(device=device, dtype=F64) for k,v in parameters.items()}
        self.first, self.second = Hidden(w,0), Hidden(w,1)
        self.W = w["readout.weight"]
        self.bias = w["readout.bias"]
        self.G = impulse(w,"ro.")
        # q[t,c] = mean readout response to a unit input to class c at t.
        self.q = self.G.cumsum(1).flip(1).T.contiguous()/T

    def setup_checker(self):
        # Precompute one fixed readout margin row per ordered class pair.
        j = torch.arange(C,device=self.W.device)
        self.rivals = j.expand(C,C)[j[:,None] != j[None,:]].reshape(C,R)
        self.g2 = self.q.T[:,:,None]*self.W[:,None,:]
        self.g2 = (self.g2[:,None,:,:] - self.g2[self.rivals]).contiguous()
        self.b2 = half_variation(self.g2)

    def scores(self, x):
        return (F.linear(x,self.W,self.bias)*self.q).sum(1)

    def base(self, x):
        p1 = self.first.preactivation(x).sigmoid()
        l2 = self.second.preactivation(p1)
        p2 = l2.sigmoid()
        mf = self.scores(p2)
        winner = mf.argmax(1)
        return p1,l2,p2,mf,winner

    def rounded(self, x):
        z1 = spikes(self.first.preactivation(x).sigmoid())
        z2 = spikes(self.second.preactivation(z1).sigmoid())
        return self.scores(z2).argmax(1)

    def check(self, x, early=False, audit=False):
        p1,l2,p2,mf,winner = self.base(x)
        rivals = self.rivals[winner]
        margin = mf.gather(1,winner[:,None])-mf.gather(1,rivals)
        b2 = self.b2[winner]
        if early:
            # Every discarded record has one M <= B2. All B1 terms are
            # nonnegative. No final rounded score is used for screening.
            keep = (margin>b2).all(1)
            ind = torch.nonzero(keep,as_tuple=True)[0]
            if not len(ind):
                return winner,keep
            p1,l2,margin,b2 = p1[ind],l2[ind],margin[ind],b2[ind]
            c = winner[ind]
        else:
            c = winner
        if audit:
            if early:
                raise ValueError("Diagnostic pass must compute all rivals")
            z1,gap1,bad1 = spikes(p1, True)
        else:
            z1 = spikes(p1)
        l2z = self.second.preactivation(z1)
        slope = integrated_slope(l2,l2z)
        g2 = self.g2[c]
        g1 = self.second.adjoint(g2,slope)
        b1 = half_variation(g1)
        slack = margin-(b1+b2)
        passed = (slack>0).all(1)
        if early:
            keep[ind] = passed
            return winner,keep
        if not audit:
            return winner,passed
        # Only now compute the mixed and fully rounded scores for audit.
        p2z = l2z.sigmoid()
        z2,gap2,bad2 = spikes(p2z,True)
        mixed,rounded = self.scores(p2z), self.scores(z2)
        def fixed_margin(v):
            return v.gather(1,c[:,None])-v.gather(1,rivals)
        d1 = fixed_margin(mixed)-margin
        d2 = fixed_margin(rounded)-fixed_margin(mixed)
        r1 = ((g1*(z1-p1)[:,None,:,:]).sum((-1,-2))-d1).abs()
        r2 = ((g2*(z2-p2z)[:,None,:,:]).sum((-1,-2))-d2).abs()
        return dict(mf=mf,mixed=mixed,rounded=rounded,winner=winner,rivals=rivals,
                    margin=margin,b1=b1,b2=b2,slack=slack,passed=passed,
                    gap1=gap1,gap2=gap2,bad=bad1|bad2,residual1=r1,residual2=r2,
                    secant_error=(p2z-p2-slope*(l2z-l2)).abs().amax((1,2)),
                    delta1=d1,delta2=d2,
                    end1=.5*g1[:,:,-1,:].abs().sum(-1),
                    end2=.5*g2[:,:,-1,:].abs().sum(-1))

    def run(self, x, mode):
        if mode=="mf":
            return (self.base(x)[-1],)
        if mode=="rounded":
            return (self.rounded(x),)
        if mode in ("full","early"):
            return self.check(x, early=mode=="early")
        raise ValueError(mode)
