"""Minimal Niantic SPZ (v2/v3) decoder -> numpy arrays (native SPZ frame, no axis conversion; for the
office reconstruction the SPZ frame equals the glTF frame of office_mesh.glb, Y up).

Returns dict: means (N,3), scales (N,3) linear, quats (N,4) wxyz, opacities (N,) in [0,1],
sh (N,K,3) with K=(deg+1)^2 (DC included), flags.
"""
import gzip, struct
import numpy as np

SH_C0 = 0.28209479177387814


def load_spz(path):
    d = gzip.open(path).read()
    magic, ver, n, deg, fb, flags, _ = struct.unpack('<IIIBBBB', d[:16])
    assert magic == 0x5053474E, hex(magic)
    assert ver in (2, 3), ver
    o = 16
    def take(nb):
        nonlocal o
        a = np.frombuffer(d, np.uint8, nb, o); o += nb; return a
    # positions: 24-bit signed fixed point
    p = take(n * 9).reshape(n, 3, 3).astype(np.int32)
    v = p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)
    v = np.where(v & 0x800000, v - (1 << 24), v)
    means = v.astype(np.float32) / (1 << fb)
    alpha = take(n).astype(np.float32) / 255.0
    col = take(n * 3).reshape(n, 3).astype(np.float32)
    dc = (col / 255.0 - 0.5) / 0.15            # SH DC coefficient
    scales = np.exp(take(n * 3).reshape(n, 3).astype(np.float32) / 16.0 - 10.0)
    if ver == 2:
        r = take(n * 3).reshape(n, 3).astype(np.float32) / 127.5 - 1.0  # xyz
        w = np.sqrt(np.clip(1.0 - (r * r).sum(1), 0, None))
        xyzw = np.concatenate([r, w[:, None]], 1)
    else:
        b = take(n * 4).reshape(n, 4).astype(np.uint32)
        comp = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
        il = (comp >> 30).astype(np.int64)
        xyzw = np.zeros((n, 4), np.float32); ss = np.zeros(n, np.float32)
        mask9 = (1 << 9) - 1
        c = comp.copy()
        for i in (3, 2, 1, 0):
            m = il != i
            mag = (c & mask9).astype(np.float32); neg = (c >> 9) & 1
            val = np.sqrt(0.5) * mag / mask9 * np.where(neg == 1, -1.0, 1.0)
            xyzw[m, i] = val[m]; ss[m] += val[m] ** 2
            c = np.where(m, c >> 10, c)
        xyzw[np.arange(n), il] = np.sqrt(np.clip(1 - ss, 0, None))
    quats = xyzw[:, [3, 0, 1, 2]]
    shdim = {0: 0, 1: 3, 2: 8, 3: 15}[deg]
    sh = np.zeros((n, 1 + shdim, 3), np.float32)
    sh[:, 0] = dc
    if shdim:
        s = take(n * shdim * 3).reshape(n, shdim, 3).astype(np.float32)
        sh[:, 1:] = (s - 128.0) / 128.0
    assert o == len(d) or flags & 0x2, (o, len(d))
    return dict(means=means, scales=scales, quats=quats, opacities=alpha, sh=sh,
                sh_degree=deg, flags=flags, version=ver)


if __name__ == '__main__':
    import sys
    g = load_spz(sys.argv[1])
    m = g['means']
    print('version', g['version'], 'flags', g['flags'], 'deg', g['sh_degree'], 'N', len(m))
    print('bbox min', m.min(0), 'max', m.max(0))
    print('p1/p99', np.percentile(m, 1, 0), np.percentile(m, 99, 0))
    print('scale med', np.median(g['scales'], 0), 'opacity mean', g['opacities'].mean())
    print('color(rgb) mean', (g['sh'][:, 0] * SH_C0 + 0.5).mean(0))
