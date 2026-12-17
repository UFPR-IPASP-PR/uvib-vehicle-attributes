"""UVIBv2 shared baseline trainer. Ultralytics 8.4.202; no augmentation."""
import argparse, csv, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.loss import E2ELoss
from uvib_multitask import UVIBMultiTask
from uvib_data import UVIBDataset, collate_uvib, to_device

class StrategyA(nn.Module):
    def __init__(self, weights, device, epochs):
        super().__init__()
        self.detector=YOLO(weights).model.to(device).float()
        h=self.detector.model[-1]
        assert h.one2one_cv2 is not None and h.one2one_cv3 is not None
        h.end2end=True
        for towers in (h.cv3,h.one2one_cv3):
            for tower,stride in zip(towers,h.stride):
                new=nn.Conv2d(tower[-1].in_channels,9,1).to(device)
                nn.init.constant_(new.bias,math.log(5/9/(640/float(stride))**2))
                tower[-1]=new
        h.nc=9; h.no=9+4*h.reg_max
        self.detector.names={i:str(i) for i in range(9)}
        self.detector.args=get_cfg(overrides={'box':7.5,'cls':0.5,'dfl':1.5,'epochs':epochs})
        self.requires_grad_(True)
        self.criterion=E2ELoss(self.detector)
    def forward(self,x): return self.detector(x)
    def loss(self,preds,batch):
        loss,stats=self.criterion(preds,{**batch,'cls':batch['supercls']})
        return loss.sum(),stats

def raw_eval(model,x,strategy):
    out,raw=model.detector(x)
    if strategy!='A':
        raw={k:{**v,'attrs':model.dense(v,k)} for k,v in raw.items()}
        h=model.head; one=raw['one2one']
        out=h.postprocess(torch.cat([h._inference(one),one['attrs'].sigmoid()],1).transpose(1,2))
    return out,raw

def metrics(out,batch,strategy,counts,conf):
    # Diagnostic greedy class-aware IoU>=.5 matching, not AP.
    s=batch['img'].shape[-1]
    bi=batch['batch_idx'].numpy(); boxes=batch['bboxes'].numpy()*s
    classes=batch['cls'].numpy().reshape(-1).astype(int); attrs=batch['attrs'].numpy()
    for i,p in enumerate(out.float().cpu().numpy()):
        p=p[p[:,4]>=conf]; p=p[np.argsort(-p[:,4],kind='stable')]
        b=boxes[bi==i]; gt=np.concatenate([b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2],1)
        cls=classes[bi==i]; ga=attrs[bi==i]
        code=p[:,5].astype(int); pc=(code==8).astype(int) if strategy=='A' else code
        pa=np.stack([code//4,code//2%2,code%2],1) if strategy=='A' else (p[:,6:9]>=.5).astype(int)
        counts[:2,1]+=np.bincount(pc,minlength=2); counts[:2,2]+=np.bincount(cls,minlength=2)
        inter=np.maximum(np.minimum(p[:,None,2:4],gt[None,:,2:])-np.maximum(p[:,None,:2],gt[None,:,:2]),0).prod(2)
        union=np.maximum(p[:,2:4]-p[:,:2],0).prod(1)[:,None]+(gt[:,2:]-gt[:,:2]).prod(1)[None,:]-inter
        iou=inter/np.maximum(union,1e-9)
        eligible=(pc[:,None]==cls[None,:])&(iou>=.5); used=np.zeros(len(gt),bool)
        for j in np.flatnonzero(eligible.any(1)):
            ids=np.flatnonzero(eligible[j]&~used)
            if len(ids):
                k=ids[np.argmax(iou[j,ids])]; used[k]=True; c=pc[j]; counts[c,0]+=1
                if c==0: counts[2,:3]+=pa[j]==ga[k]

def evaluate(model,loader,device,strategy,conf):
    model.eval(); counts=np.zeros((3,3),dtype=np.int64); total=n=0
    crit=model.criterion; old=(crit.o2m,crit.o2o); crit.o2m,crit.o2o=.5,.5
    try:
        with torch.no_grad():
            for batch in loader:
                cpu_batch=batch; batch=to_device(batch,device); out,raw=raw_eval(model,batch['img'],strategy)
                loss,_=model.loss(raw,batch); total+=float(loss); n+=len(batch['img'])
                metrics(out,cpu_batch,strategy,counts,conf)
    finally: crit.o2m,crit.o2o=old
    result={'val_loss':total/n}
    for c,name in enumerate(('vehicle','plate')):
        tp,pred,gt=counts[c]; result.update({name+'_precision':float(tp/max(pred,1)),name+'_recall':float(tp/max(gt,1)),name+'_f1':float(2*tp/max(pred+gt,1))})
    result['matched_vehicles']=int(counts[0,0])
    for j,name in enumerate(('orientation','suitability','color')):
        result[name+'_matched_acc']=float(counts[2,j]/counts[0,0]) if counts[0,0] else None
    return result

def save_atomic(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--strategy',choices=['A','B','C'],required=True); p.add_argument('--protocol',choices=['all','s2g','g2s','cds'],default='all'); p.add_argument('--data-root',type=Path,default=Path.home()/'codes/uvibv2/datasets'); p.add_argument('--output',type=Path,required=True); p.add_argument('--weights',default='yolo26s.pt'); p.add_argument('--device',default='cuda'); p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch',type=int,default=8); p.add_argument('--size',type=int,default=640); p.add_argument('--workers',type=int,default=4); p.add_argument('--seed',type=int,default=42); p.add_argument('--lr',type=float,default=.001); p.add_argument('--weight-decay',type=float,default=.0005); p.add_argument('--attr-weight',type=float,default=1.); p.add_argument('--overfit',type=int,default=0); p.add_argument('--patience',type=int,default=0); p.add_argument('--conf',type=float,default=.25); p.add_argument('--amp',action='store_true'); p.add_argument('--resume',action='store_true'); p.add_argument('--stop-after',type=int,default=0); a=p.parse_args()
    if not 0<=a.stop_after<=a.epochs: p.error('Invalid stop-after')
    if min(a.epochs,a.batch)<=0 or a.overfit<0: p.error('Invalid training size')
    device=torch.device(a.device); amp=a.amp and device.type=='cuda'
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if device.type=='cuda': torch.cuda.manual_seed_all(a.seed)
    root=a.data_root/('strategy_a'+('' if a.protocol=='all' else '_'+a.protocol))
    train=UVIBDataset(root,'train',a.size); val=UVIBDataset(root,'val',a.size)
    if a.overfit:
        if a.overfit>len(train): p.error('overfit subset exceeds train size')
        indices=random.Random(a.seed).sample(range(len(train)),a.overfit); train=Subset(train,indices); val=train
    gen=torch.Generator().manual_seed(a.seed)
    def loader(ds,shuffle): return DataLoader(ds,batch_size=a.batch,shuffle=shuffle,num_workers=a.workers,pin_memory=device.type=='cuda',collate_fn=collate_uvib,generator=gen if shuffle else torch.Generator().manual_seed(a.seed))
    tl,vl=loader(train,True),loader(val,False)
    model=StrategyA(a.weights,device,a.epochs) if a.strategy=='A' else UVIBMultiTask(a.weights,a.strategy,device,a.attr_weight,a.epochs)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*.01); scaler=torch.amp.GradScaler('cuda',enabled=amp)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('resume','stop_after')}
    a.output.mkdir(parents=True,exist_ok=True); last=a.output/'last.pt'; best=float('inf'); start=0; stale=0; history=[]
    if a.resume:
        ck=torch.load(last,map_location='cpu',weights_only=False)
        if ck['config']!=config: raise ValueError('Resume requires identical configuration')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler']); start=ck['epoch']; best=ck['best']; stale=ck['stale']; history=ck['history']; gen.set_state(ck['generator']); torch.set_rng_state(ck['torch_rng']); random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state_all(ck['cuda_rng'])
        for k,v in ck['branch'].items(): setattr(model.criterion,k,v)
    elif any(a.output.iterdir()): raise ValueError('Output directory is not empty; use --resume or another directory')
    (a.output/'config.json').write_text(json.dumps(config,indent=2)); print(f'{a.strategy} {a.protocol}: train={len(train)} val={len(val)} AMP={amp} overfit={bool(a.overfit)}',flush=True)
    if a.overfit: (a.output/'subset.json').write_text(json.dumps([str(train.dataset.paths[i]) for i in train.indices],indent=2))
    for epoch in range(start,a.epochs):
        model.train(); total=n=0; t=time.monotonic(); lr=opt.param_groups[0]['lr']
        for step,batch in enumerate(tl):
            batch=to_device(batch,device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=amp): preds=model(batch['img']); loss,_=model.loss(preds,batch)
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss epoch {epoch+1} step {step}')
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),10.); scaler.step(opt); scaler.update()
            total+=float(loss.detach()); n+=len(batch['img'])
            if (step+1)%100==0: print(f'epoch {epoch+1} step {step+1}/{len(tl)} loss={total/n:.5f}',flush=True)
        result=evaluate(model,vl,device,a.strategy,a.conf)
        row={'epoch':epoch+1,'lr':lr,'train_loss':total/n,**result,'seconds':round(time.monotonic()-t,2)}; history.append(row); print(json.dumps(row),flush=True)
        if not math.isfinite(result['val_loss']): raise FloatingPointError('Nonfinite validation loss')
        improved=result['val_loss']<best
        if improved: best=result['val_loss']; stale=0
        else: stale+=1
        sched.step(); model.criterion.update()
        ck=dict(config=config,epoch=epoch+1,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),best=best,stale=stale,history=history,generator=gen.get_state(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],branch={k:getattr(model.criterion,k) for k in ('updates','o2m','o2o')})
        save_atomic(ck,last)
        if improved: save_atomic(ck,a.output/'best.pt')
        with (a.output/'history.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(history)
        if a.stop_after and epoch+1>=a.stop_after and epoch+1<a.epochs:
            print(f'PAUSED SAFELY AFTER EPOCH {epoch+1}',flush=True)
            return
        if a.patience and stale>=a.patience: break
    print('TRAINING COMPLETE',flush=True)

if __name__=='__main__': main()
