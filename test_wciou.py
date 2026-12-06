import torch, math, csv
from torch import nn
import numpy as np
from pathlib import Path
torch.set_num_threads(2)
OUT=Path(__file__).parent

def dataset(n,seed):
 r=np.random.default_rng(seed); X=[]; Y=[]
 for _ in range(n):
  w,h=r.integers(5,19,size=2); x=r.integers(0,33-w); y=r.integers(0,33-h)
  a=r.normal(.72,.07,(32,32)); a[y:y+h,x:x+w]*=r.uniform(.25,.65)
  X.append(a.clip(0,1)); Y.append([(x+w/2)/32,(y+h/2)/32,w/32,h/32])
 return torch.tensor(np.array(X),dtype=torch.float32)[:,None],torch.tensor(Y,dtype=torch.float32)

def terms(p,t):
 a,b=p[:,:2],t[:,:2]; s,u=p[:,2:],t[:,2:]; lo,hi=a-s/2,a+s/2; tl,th=b-u/2,b+u/2
 inter=(torch.minimum(hi,th)-torch.maximum(lo,tl)).clamp(min=0).prod(1)
 i=inter/(s.prod(1)+u.prod(1)-inter+1e-7)
 d=((a-b)**2).sum(1)/(((torch.maximum(hi,th)-torch.minimum(lo,tl))**2).sum(1)+1e-7)
 v=4/math.pi**2*(torch.atan(s[:,0]/s[:,1])-torch.atan(u[:,0]/u[:,1]))**2
 q=v*v/(1-i+v+1e-7)
 return i,d,v,q

def loss(p,t,weighted):
 i,d,v,q=terms(p,t); e=1-i
 return ((1+e)*e+(1+d)*d+(1+v)*q if weighted else e+d+q).mean()

def model():
 return nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,16,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(1024,64),nn.ReLU(),nn.Linear(64,4),nn.Sigmoid())

def metrics(p,y):
 i,d,v,q=terms(p,y); return [i.mean().item(),(i>=.5).float().mean().item(),(i>=.75).float().mean().item(),((p[:,:2]-y[:,:2]).norm(dim=1)*32).mean().item()]

def main():
 x,y=dataset(600,123); z,t=dataset(200,456); rows=[]; curves=[]
 for seed in [1,2,3]:
  for weighted in [False,True]:
   torch.manual_seed(seed); m=model(); opt=torch.optim.Adam(m.parameters(),lr=.002); g=torch.Generator().manual_seed(seed+100)
   for epoch in range(1,21):
    for ix in torch.randperm(len(x),generator=g).split(32):
     opt.zero_grad(); l=loss(m(x[ix]),y[ix],weighted); l.backward(); opt.step()
    with torch.no_grad():
     train_i=metrics(m(x),y)[0]; curves.append([seed,weighted,epoch,train_i])
   with torch.no_grad():
    p=m(z); row=[seed,weighted,*metrics(p,t)]; rows.append(row); print(row,flush=True)
   if seed==1: torch.save(m.state_dict(),OUT/('weighted.pt' if weighted else 'ciou.pt'))
 for name,header,data in [('wciou_results.csv',['seed','weighted','mean_iou','iou50','iou75','center_error_px'],rows),('wciou_curves.csv',['seed','weighted','epoch','train_iou'],curves)]:
  with open(OUT/name,'w') as f: w=csv.writer(f); w.writerow(header); w.writerows(data)
if __name__=='__main__': main()
