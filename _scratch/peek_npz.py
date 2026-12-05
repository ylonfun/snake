import numpy as np, sys
p=sys.argv[1]
g=np.load(p, allow_pickle=False)
print({k:(g[k].tolist() if g[k].ndim==0 else g[k].shape) for k in g.files if k not in ("weights","bias")})
