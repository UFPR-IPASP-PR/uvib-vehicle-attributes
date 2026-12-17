"""UVIBv2 B/C core for Ultralytics 8.4.202. No ROI Align."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.loss import E2ELoss

class AttributeScale(nn.Module):
    def __init__(self, channels, strategy):
        super().__init__()
        widths = [128] if strategy == 'B' else [43,43,42]
        self.heads = nn.ModuleList(nn.Sequential(nn.Conv2d(channels,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,3 if strategy=='B' else 1,1)) for w in widths)
    def forward(self,x):
        return torch.cat([h(x) for h in self.heads],1)

class UVIBMultiTask(nn.Module):
    def __init__(self, weights='yolo26s.pt', strategy='B', device='cuda', attr_weight=1.0, epochs=100):
        super().__init__()
        if strategy not in ('B','C'): raise ValueError(strategy)
        self.strategy=strategy
        self.attr_weight=attr_weight
        self.detector=YOLO(weights).model.to(device).float()
        h=self.head
        assert h.cv2 is not None and h.cv3 is not None and h.one2one_cv2 is not None and h.one2one_cv3 is not None
        h.end2end=True
        for towers in (h.cv3,h.one2one_cv3):
            for tower,stride in zip(towers,h.stride):
                new=nn.Conv2d(tower[-1].in_channels,2,1).to(device)
                nn.init.constant_(new.bias,math.log(5/2/(640/float(stride))**2))
                tower[-1]=new
        h.nc=2; h.no=2+4*h.reg_max
        self.detector.names={0:'Vehicle',1:'Plate'}
        self.detector.args=get_cfg(overrides={'box':7.5,'cls':0.5,'dfl':1.5,'epochs':epochs})
        h.attr_many=nn.ModuleList(AttributeScale(c,strategy) for c in (128,256,512)).to(device)
        h.attr_one=nn.ModuleList(AttributeScale(c,strategy) for c in (128,256,512)).to(device)
        self.requires_grad_(True)
        self.criterion=E2ELoss(self.detector)
    @property
    def head(self): return self.detector.model[-1]
    def dense(self,raw,branch):
        modules=self.head.attr_many if branch=='one2many' else self.head.attr_one
        assert len(modules)==len(raw['feats'])
        z=torch.cat([m(x).flatten(2) for m,x in zip(modules,raw['feats'])],2)
        assert z.shape[2]==raw['scores'].shape[2]
        return z
    def forward(self,images):
        output=self.detector(images)
        if self.training:
            return {k:{**raw,'attrs':self.dense(raw,k)} for k,raw in output.items()}
        _,raw=output
        raw=raw['one2one']
        return self.head.postprocess(torch.cat([self.head._inference(raw),self.dense(raw,'one2one').sigmoid()],1).transpose(1,2))
    def loss(self,preds,batch):
        bs=batch['img'].shape[0]
        bi=batch['batch_idx'].flatten().long()
        cls=batch['cls'].flatten()
        attrs=batch['attrs']
        assert len(bi)==len(cls)==len(attrs)==len(batch['bboxes'])
        assert attrs.shape==(len(cls),3)
        assert ((cls==0)|(cls==1)).all()
        assert ((attrs[cls==0]==0)|(attrs[cls==0]==1)).all()
        assert (attrs[cls==1]==-1).all()
        assert ((bi>=0)&(bi<bs)).all() and (bi[1:]>=bi[:-1]).all()
        counts=torch.bincount(bi,minlength=bs)
        offsets=counts.cumsum(0)-counts
        total=preds['one2many']['attrs'].sum()*0
        stats={}
        for branch,weight in [('one2many',self.criterion.o2m),('one2one',self.criterion.o2o)]:
            raw=preds[branch]; crit=getattr(self.criterion,branch)
            (fg,idx,*_),det,_=crit.get_assigned_targets_and_loss(raw,batch)
            image,anchor=fg.nonzero(as_tuple=True)
            local=idx[image,anchor].long()
            assert ((local>=0)&(local<counts[image])).all()
            row=offsets[image]+local
            vehicle=cls[row]==0
            z=raw['attrs'].transpose(1,2)[image[vehicle],anchor[vehicle]]
            y=attrs[row[vehicle]]
            # Empty positive sets yield zero while retaining a graph connection.
            attr=F.binary_cross_entropy_with_logits(z,y,reduction='sum')/max(y.numel(),1)
            total=total+weight*bs*(det.sum()+self.attr_weight*attr)
            stats[branch]={'det':det.sum().detach(),'attr':attr.detach(),'vehicles':vehicle.sum().detach(),'plates':(~vehicle).sum().detach()}
        return total,stats
    def update_branch_weights(self): self.criterion.update()
