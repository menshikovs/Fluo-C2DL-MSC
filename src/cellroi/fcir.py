"""v40 autonomous candidates. Only numpy/scipy; inputs are probability maps / masks / frozen labels. NO Gold, Silver, TRA or persistent-error access."""
import numpy as np
from scipy import ndimage as ndi
THR = 0.5
def hthr(P): return P > THR                         # historical_threshold (Q.BASE thr=0.5, strict >)
def f1_prob(pu, pg): assert pu.shape == pg.shape; return (0.5 * pu + 0.5 * pg).astype(np.float32)
def f2_prob(pu, pg):
    assert pu.shape == pg.shape; p = np.maximum(pu, pg); assert np.array_equal(hthr(p), hthr(pu) | hthr(pg)); return p
X4 = ndi.generate_binary_structure(2, 1); X8 = ndi.generate_binary_structure(2, 2)
def components_adjacent(Lu, A, struct_contact=X4):
    """label A (4-conn); for each component the set of non-zero base labels touching it (4-neighbour contact). returns (cc, list of (id, slice, adj_labels))"""
    cc, n = ndi.label(A, structure=X4); out = []
    for i, sl in enumerate(ndi.find_objects(cc), 1):
        sl2 = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl); comp = cc[sl2] == i; ring = ndi.binary_dilation(comp, structure=struct_contact) & ~comp
        adj = np.unique(Lu[sl2][ring]); out.append((i, sl2, [int(a) for a in adj if a > 0]))
    return cc, out
def f4_expand(Lu, pg):
    """F4 conservative expansion. returns (L_f4, audit dict with per-component info)"""
    Mg = hthr(pg); A = Mg & (Lu == 0); cc, comps = components_adjacent(Lu, A); Lf = Lu.copy(); info = []
    for i, sl, adj in comps:
        comp = cc[sl] == i
        if len(adj) == 1: Lf[sl][comp] = adj[0]; case = "A_one"
        elif len(adj) >= 2: case = "B_multi"
        else: case = "C_zero"
        info.append(dict(case=case, n_adj=len(adj), area=int(comp.sum()), cid=i, adj=adj))
    return Lf, cc, info
