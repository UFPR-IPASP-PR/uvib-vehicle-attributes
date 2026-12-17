"""UVIBv2 baseline: deterministic letterbox, no random augmentation."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class UVIBDataset(Dataset):
    def __init__(self, root, split='train', size=640):
        self.root=Path(root); self.split=split; self.size=size
        if size<=0 or size%32: raise ValueError('size must be a positive multiple of 32')
        self.paths=sorted(p for p in (self.root/'images'/split).iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'})
        if not self.paths: raise ValueError('No images found')
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        p=self.paths[i]; s=self.size
        im=cv2.imread(str(p),cv2.IMREAD_COLOR)
        if im is None: raise ValueError(f'Unreadable image: {p}')
        h,w=im.shape[:2]; r=min(s/h,s/w); nw,nh=round(w*r),round(h*r)
        nw,nh=max(1,nw),max(1,nh)
        left,top=(s-nw)//2,(s-nh)//2
        canvas=np.full((s,s,3),114,np.uint8)
        canvas[top:top+nh,left:left+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)
        rows=[]
        for line in (self.root/'labels'/self.split/(p.stem+'.txt')).read_text().splitlines():
            if not line.strip(): continue
            c,x,y,bw,bh=map(float,line.split())
            if c!=int(c) or not 0<=c<=8 or not np.isfinite([x,y,bw,bh]).all() or min(bw,bh)<=0: raise ValueError(f'Invalid label: {p}: {line}')
            rows.append([c,(x*nw+left)/s,(y*nh+top)/s,bw*nw/s,bh*nh/s])
        labels=torch.tensor(rows,dtype=torch.float32).reshape(-1,5)
        return dict(img=torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1), labels=labels,path=str(p),orig_shape=(h,w),ratio_pad=((nw/w,nh/h),(left,top)))

def collate_uvib(samples):
    labels=torch.cat([s['labels'] for s in samples]); code=labels[:,0].long(); plate=code==8
    attrs=torch.stack((code//4,(code//2)%2,code%2),dim=1).float(); attrs[plate]=-1
    return dict(img=torch.stack([s['img'] for s in samples]),cls=plate.float().view(-1,1),supercls=code.float().view(-1,1),attrs=attrs,bboxes=labels[:,1:],batch_idx=torch.cat([torch.full((len(s['labels']),),i,dtype=torch.long) for i,s in enumerate(samples)]),paths=[s['path'] for s in samples],orig_shape=[s['orig_shape'] for s in samples],ratio_pad=[s['ratio_pad'] for s in samples])

def make_loader(root,split='train',size=640,batch_size=8,workers=4,seed=42):
    return DataLoader(UVIBDataset(root,split,size),batch_size=batch_size,shuffle=split=='train',num_workers=workers,collate_fn=collate_uvib,pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(seed))

def to_device(batch,device):
    out={k:v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}; out['img']=out['img'].float()/255; return out
