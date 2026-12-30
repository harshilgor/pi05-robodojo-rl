from mrbc_data import *
from mrbc_train import fit,load
import torch
sys.path.insert(0,str(ROOT))
out=ROOT/('results/mrbc_interim' if '--interim' in sys.argv else 'results/mrbc_preview')
prepare(out/'cache',out/'dataset',preview=True)
dev=torch.device('cuda')
torch.set_num_threads(2)
train,val=[load(out/'dataset'/f'{k}.npz',dev) for k in ('train','validation')]
for d in (train,val):
    d.update(lo=torch.tensor(LO,device=dev),hi=torch.tensor(HI,device=dev))
fit(train,val,torch.tensor(np.load(out/'dataset/limits.npy'),device=dev),out,8,42,['v1','v2','v3'])
