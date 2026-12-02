"""
1-D U-Net over the RHM leaf sequence, as a drop-in alternative to the
transformer encoder. Same call contract as the transformer:

    logits = model(xt, t)        xt: (B, L, q) float,  t: (B,) long
                                 returns (B, L, q) logits

WHY THIS SHAPE. The sequence is L = s**l leaves. Every downsample uses
kernel = stride = s, so it is non-overlapping and merges exactly one sibling
tuple into its parent: resolution d of the encoder corresponds exactly to
level d of the generative tree, and the bottleneck at length 1 is the root.
The encoder is therefore the shape of BP's upward pass, the decoder of its
downward pass, and the skip connections are the direct leaf-to-leaf path that
bypasses the root.

That last point is the interesting one: the skips are a literal implementation
of the local-only solution -- every leaf can be reconstructed from its own
neighbourhood without routing anything through the bottleneck, so n_global ~ 1
is reachable with the global pathway unused. `skip_gate="zero"` puts a learned
scalar on every skip, initialised to 0, so the ablation "force information
through the root" is a flag rather than a rewrite.

Depth is NOT a free parameter: n_stages = log_s(L) + 1, so a depth-l tree gets
exactly l downsamples. Only the widths are tunable.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period)
                      * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _groups(c, target=32):
    g = math.gcd(c, target)
    return max(1, g)


class ResBlock1d(nn.Module):
    """GroupNorm-SiLU-Conv x2 with an adaptive scale/shift from the time embedding."""

    def __init__(self, c_in, c_out, emb_dim, k=3):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(c_in), c_in)
        self.conv1 = nn.Conv1d(c_in, c_out, k, padding=k // 2)
        self.emb = nn.Linear(emb_dim, 2 * c_out)
        self.norm2 = nn.GroupNorm(_groups(c_out), c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, padding=k // 2)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        nn.init.zeros_(self.conv2.weight)          # block starts as its skip path
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None].chunk(2, dim=1)
        h = F.silu(self.norm2(h) * (1 + scale) + shift)
        return self.skip(x) + self.conv2(h)


class SelfAttention1d(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = max(1, min(heads, c // 16))
        self.norm = nn.GroupNorm(_groups(c), c)
        self.qkv = nn.Conv1d(c, 3 * c, 1)
        self.proj = nn.Conv1d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, L = x.shape
        q, k, v = self.qkv(self.norm(x)).view(B, 3, self.heads, C // self.heads, L).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2),
                                           v.transpose(-1, -2))        # (B,heads,L,d)
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, L))


class UNet1d(nn.Module):
    def __init__(self, vocab_size, seq_len, base=128, mult=(1, 1, 2, 2, 4),
                 n_res=1, branching=2, kernel=3, time_dim=32, attn_min_len=2,
                 attn_stages=None, heads=4, skip_gate="one"):
        super().__init__()
        s = int(branching)
        n_stages = int(round(math.log(seq_len, s))) + 1
        if s ** (n_stages - 1) != seq_len:
            raise ValueError(f"seq_len={seq_len} is not a power of branching={s}")
        if len(mult) != n_stages:
            raise ValueError(f"seq_len={seq_len}, branching={s} needs {n_stages} stage "
                             f"multipliers (lengths "
                             f"{[seq_len // s ** i for i in range(n_stages)]}), got {len(mult)}")
        self.q, self.seq_len, self.s = int(vocab_size), int(seq_len), s
        self.lengths = [seq_len // s ** i for i in range(n_stages)]
        chs = [base * m for m in mult]
        E = 4 * base
        if attn_stages is None:
            attn_stages = {i for i, L in enumerate(self.lengths) if L >= attn_min_len
                           and i >= n_stages - 3}
        self.attn_stages = set(attn_stages)

        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, E), nn.SiLU(), nn.Linear(E, E))
        self.stem = nn.Conv1d(self.q, base, kernel, padding=kernel // 2)

        self.down_res, self.down_attn, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        skip_ch = [base]
        cur = base
        for i, c in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(n_res):
                blocks.append(ResBlock1d(cur, c, E, kernel)); cur = c; skip_ch.append(c)
            self.down_res.append(blocks)
            self.down_attn.append(SelfAttention1d(cur, heads) if i in self.attn_stages
                                  else nn.Identity())
            if i < n_stages - 1:
                self.downs.append(nn.Conv1d(cur, chs[i + 1], s, stride=s))
                cur = chs[i + 1]; skip_ch.append(cur)
            else:
                self.downs.append(nn.Identity())

        self.mid1 = ResBlock1d(cur, cur, E, kernel)
        self.mid_attn = SelfAttention1d(cur, heads)
        self.mid2 = ResBlock1d(cur, cur, E, kernel)

        self.up_res, self.up_attn, self.ups = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(n_stages)):
            c = chs[i]
            blocks = nn.ModuleList()
            for _ in range(n_res + 1):
                blocks.append(ResBlock1d(cur + skip_ch.pop(), c, E, kernel)); cur = c
            self.up_res.append(blocks)
            self.up_attn.append(SelfAttention1d(cur, heads) if i in self.attn_stages
                                else nn.Identity())
            if i > 0:
                self.ups.append(nn.ConvTranspose1d(cur, chs[i - 1], s, stride=s))
                cur = chs[i - 1]
            else:
                self.ups.append(nn.Identity())
        if skip_ch:
            raise RuntimeError(f"skip bookkeeping off by {len(skip_ch)}")

        self.out_norm = nn.GroupNorm(_groups(cur), cur)
        self.out = nn.Conv1d(cur, self.q, kernel, padding=kernel // 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        # One learned scalar per skip. "one" = ordinary U-Net. "zero" starts every
        # skip closed, so information must initially pass through the root -- the
        # ablation for whether the lag is a routing problem.
        n_skips = sum(len(b) for b in self.up_res)
        init = 1.0 if skip_gate == "one" else 0.0
        self.skip_gate = nn.Parameter(torch.full((n_skips,), init))

    def forward(self, x, t):
        # (B, L, q) -> (B, q, L); accept channels-first too, for safety.
        transposed = x.shape[-1] == self.q and x.shape[1] != self.q
        h = x.transpose(1, 2).contiguous() if transposed else x
        emb = self.time_mlp(timestep_embedding(t, self.time_dim))

        h = self.stem(h)
        skips = [h]
        for blocks, attn, down in zip(self.down_res, self.down_attn, self.downs):
            for b in blocks:
                h = b(h, emb); skips.append(h)
            h = attn(h)
            if not isinstance(down, nn.Identity):
                h = down(h); skips.append(h)

        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)

        g = 0
        for blocks, attn, up in zip(self.up_res, self.up_attn, self.ups):
            for b in blocks:
                h = b(torch.cat([h, self.skip_gate[g] * skips.pop()], dim=1), emb); g += 1
            h = attn(h)
            if not isinstance(up, nn.Identity):
                h = up(h)

        out = self.out(F.silu(self.out_norm(h)))                      # (B, q, L)
        return out.transpose(1, 2).contiguous() if transposed else out


# Multiplier defaults. The L=16 (s=2, l=4) case is tuned so that base=128 lands
# on the transformer's parameter count: 25.447M against 25.51M for
# 8 x (d=512, ff=2048, 4 heads). Every channel is a multiple of 32, so
# GroupNorm gets 32 groups everywhere, including on the decoder's concatenations.
DEFAULT_MULT = {5: (1, 2, 2, 2, 4), 4: (1, 2, 2, 4), 3: (1, 2, 4), 2: (1, 4)}
DEFAULT_BASE = 128
DEFAULT_NRES = 1


def build_unet1d(model_args, vocab_size, seq_len, device, branching=2):
    """
    Mirrors create_model's contract: returns (model, None, actual_hidden).

    The U-Net takes its OWN hyperparameters (unet_base / unet_nres / unet_mult)
    rather than reusing --hidden-size-encoder and --num-layers: those are 512
    and 8 for the transformer, which here would mean a 512-channel stem with 8
    ResBlocks per stage -- a few hundred million parameters. Only the timestep
    width and head count are shared, since they mean the same thing in both.

    Depth is derived from seq_len and branching, never from a flag: a depth-l
    tree gets exactly l downsamples.
    """
    base = int(model_args.get("unet_base") or DEFAULT_BASE)
    n_res = max(1, int(model_args.get("unet_nres") or DEFAULT_NRES))
    time_dim = int(model_args.get("model_channels", 32))
    heads = int(model_args.get("nhead", 4))
    mult = model_args.get("unet_mult")
    if mult is None:
        n_stages = int(round(math.log(seq_len, branching))) + 1
        mult = DEFAULT_MULT.get(n_stages) or tuple(min(8, 2 ** (i // 2))
                                                   for i in range(n_stages))
    elif isinstance(mult, str):
        mult = tuple(int(x) for x in mult.split(","))
    model = UNet1d(vocab_size, seq_len, base=base, mult=tuple(mult), n_res=n_res,
                   branching=branching, time_dim=time_dim, heads=heads,
                   skip_gate=model_args.get("unet_skip_gate") or "one").to(device)
    return model, None, base