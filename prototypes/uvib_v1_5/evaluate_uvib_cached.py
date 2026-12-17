"""UVIBv2 evaluation, native top-k outputs, class-aware greedy matching.
AP uses 101-point interpolated precision, IoU .50:.95, native max_det.
Only load trusted checkpoints. No training or augmentation.
"""
import argparse, csv, hashlib, json, io, zipfile
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from train_uvib import StrategyA
from uvib_multitask import UVIBMultiTask
from uvib_data import UVIBDataset, collate_uvib, to_device

THRESH=np.linspace(.5,.95,10)
NAMES=('orientation','suitability','color')

def ious(p,g):
    inter=np.maximum(np.minimum(p[:,None,2:],g[None,:,2:])-np.maximum(p[:,None,:2],g[None,:,:2]),0).prod(2)
    return inter/np.maximum(np.maximum(p[:,2:]-p[:,:2],0).prod(1)[:,None]+np.maximum(g[:,2:]-g[:,:2],0).prod(1)[None,:]-inter,1e-9)

def match(iou,pc,gc,threshold):
    used=np.zeros(len(gc),bool); result=np.full(len(pc),-1,int)
    compatible=(pc[:,None]==gc[None,:]) & (iou>=threshold)
    for j in np.flatnonzero(compatible.any(1)):
        eligible=np.flatnonzero(compatible[j]&~used)
        if len(eligible):
            k=eligible[np.argmax(iou[j,eligible])]
            result[j]=k; used[k]=True
    return result

def ratio(a,b): return float(a/b) if b else None

def ap101(tp,scores,n):
    if not n: return None
    if not len(scores): return [0.]*len(THRESH)
    order=np.argsort(-scores,kind='stable')
    ranks=np.arange(1,len(tp)+1)
    result=[]
    for k in range(len(THRESH)):
        cum=np.cumsum((tp[order] >> k)&1)
        rec=cum/n; prec=cum/ranks
        envelope=np.maximum.accumulate(prec[::-1])[::-1]
        idx=np.searchsorted(rec,np.linspace(0,1,101),side='left')
        result.append(float(np.mean(np.append(envelope,0.)[idx])))
    return result


class Accumulator:
    def __init__(self):
        self.gt=np.zeros(2,int); self.pred=np.zeros(2,int); self.tp=np.zeros(2,int)
        self.ap=[[],[]]; self.scores=[[],[]]; self.cm=np.zeros((3,2,2),int); self.support=np.zeros((3,2),int); self.joint=0; self.images=0
    @staticmethod
    def prepare(p,pc,pa,g,gc,ga,conf):
        iou=ious(p[:,:4],g)
        packed=np.zeros(len(p),np.uint16)
        for k,t in enumerate(THRESH):
            packed |= (match(iou,pc,gc,t)>=0).astype(np.uint16)<<k
        keep=p[:,4]>=conf
        m=match(iou[keep],pc[keep],gc,.5); valid=m>=0
        v=valid&(pc[keep]==0)
        return (gc,ga,[(packed[pc==c],p[pc==c,4]) for c in range(2)],pc[keep],valid,ga[m[v]],pa[keep][v])
    def add(self,p,pc,pa,g,gc,ga,conf):
        self.add_prepared(self.prepare(p,pc,pa,g,gc,ga,conf))
    def add_prepared(self,data):
        gc,ga,ap,pc,valid,y,z=data
        self.images+=1; self.gt+=np.bincount(gc,minlength=2)
        for j in range(3): self.support[j]+=np.bincount(ga[gc==0,j],minlength=2)
        for c,(bits,scores) in enumerate(ap):
            self.ap[c].append(bits); self.scores[c].append(scores)
        self.pred+=np.bincount(pc,minlength=2); self.tp+=np.bincount(pc[valid],minlength=2)
        for j in range(3): np.add.at(self.cm[j],(y[:,j],z[:,j]),1)
        self.joint+=int((y==z).all(1).sum())
    def result(self):
        out={'images':self.images,'detection':{},'attributes':{},'integrated':{}}
        for c,name in enumerate(('vehicle','plate')):
            n,p,t=map(int,(self.gt[c],self.pred[c],self.tp[c])); ap=ap101(np.concatenate(self.ap[c]),np.concatenate(self.scores[c]),n)
            out['detection'][name]=dict(gt=n,pred=p,tp=t,fp=p-t,fn=n-t,precision=ratio(t,p),recall=ratio(t,n),f1=ratio(2*t,p+n),ap50=ap[0] if ap else None,ap50_95=float(np.mean(ap)) if ap else None)
        for key in ('ap50','ap50_95'):
            vals=[out['detection'][c][key] for c in ('vehicle','plate') if out['detection'][c][key] is not None]; out['detection']['m'+key]=float(np.mean(vals)) if vals else None
        for j,name in enumerate(NAMES):
            cm=self.cm[j]; f=[ratio(2*int(cm[k,k]),int(cm[k,:].sum()+cm[:,k].sum())) for k in range(2)]
            out['attributes'][name]=dict(accuracy=ratio(int(cm.trace()),int(cm.sum())),macro_f1=float(np.mean(f)) if all(x is not None for x in f) else None,per_class_f1=f,confusion_matrix=cm.tolist(),gt_support=self.support[j].tolist(),matched_support=cm.sum(1).tolist(),end_to_end_recall=ratio(int(cm.trace()),int(self.gt[0])))
        out['integrated']=dict(matched_vehicles=int(self.tp[0]),all_attributes_correct=self.joint,joint_recall=ratio(self.joint,int(self.gt[0])),joint_precision=ratio(self.joint,int(self.pred[0])),joint_f1=ratio(2*self.joint,int(self.gt[0]+self.pred[0])))
        return out

_BASE_ADD=Accumulator.add

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--split',choices=['train','val','test','overfit'],default='test'); p.add_argument('--data-root',type=Path); p.add_argument('--weights'); p.add_argument('--device',default='cuda'); p.add_argument('--batch',type=int,default=8); p.add_argument('--workers',type=int,default=4); p.add_argument('--conf',type=float,default=.25); p.add_argument('--output',type=Path,required=True); p.add_argument('--predictions',type=Path,required=True); a=p.parse_args()
    if not 0<=a.conf<=1 or a.batch<1: p.error('Invalid confidence or batch')
    if a.output.resolve()==a.predictions.resolve(): p.error('Output and predictions must differ')
    if a.output.exists() or a.predictions.exists(): p.error('Output already exists; refusing overwrite')
    a.predictions.parent.mkdir(parents=True,exist_ok=True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    cache_tmp=a.predictions.with_name(a.predictions.name+'.tmp')
    output_tmp=a.output.with_name(a.output.name+'.tmp')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False); cfg=ck['config']; strategy=cfg['strategy']; protocol=cfg['protocol']; device=torch.device(a.device)
    root=(a.data_root or Path(cfg['data_root']))/('strategy_a'+('' if protocol=='all' else '_'+protocol))
    ds=UVIBDataset(root,'train' if a.split=='overfit' else a.split,cfg['size'])
    if a.split=='overfit':
        if not cfg['overfit']: p.error('Not an overfit checkpoint')
        paths=json.loads((a.checkpoint.parent/'subset.json').read_text()); lookup={x.name:i for i,x in enumerate(ds.paths)}; indices=[lookup[Path(x).name] for x in paths]
        assert len(indices)==cfg['overfit'] and len(set(indices))==len(indices); ds=Subset(ds,indices)
    meta={}
    with (root/'metadata.csv').open() as f:
        for r in csv.DictReader(f): meta[hashlib.sha256(r['image_path'].encode()).hexdigest()[:24]]=(r['dataset'],r['image_path'])
    weights=a.weights or cfg['weights']; model=StrategyA(weights,device,cfg['epochs']) if strategy=='A' else UVIBMultiTask(weights,strategy,device,cfg['attr_weight'],cfg['epochs'])
    model.load_state_dict(ck['model'],strict=True); epoch=ck['epoch']; del ck; model.eval()
    loader=DataLoader(ds,batch_size=a.batch,num_workers=a.workers,shuffle=False,collate_fn=collate_uvib,pin_memory=device.type=='cuda')
    overall=Accumulator(); groups={}; size=cfg['size']
    with zipfile.ZipFile(cache_tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as cache, torch.inference_mode():
        for step,b in enumerate(loader):
            out=model(to_device(b,device)['img']); out=out[0] if strategy=='A' else out
            out=out.float().cpu().numpy(); bi=b['batch_idx'].numpy(); boxes=b['bboxes'].numpy()*size; cls=b['cls'].numpy().reshape(-1).astype(int); attrs=b['attrs'].numpy().astype(int)
            # Preserve native float32 predictions (including low-confidence candidates),
            # exact letterboxed GT and original path keys for offline audit matching.
            records=[meta[Path(path).stem] for path in b['paths']]
            buf=io.BytesIO()
            np.savez(buf,predictions=out,batch_idx=bi,gt_xywh=boxes,gt_cls=cls,gt_attrs=attrs,
                     image_id=np.asarray([Path(path).stem for path in b['paths']]),
                     dataset=np.asarray([r[0] for r in records]),image_path=np.asarray([r[1] for r in records]),
                     orig_shape=np.asarray(b['orig_shape']),ratio_pad=np.asarray(b['ratio_pad']))
            cache.writestr(f'batches/{step:06d}.npz',buf.getvalue())
            for i,pred in enumerate(out):
                if not np.isfinite(pred).all(): raise ValueError('Nonfinite predictions')
                pred=pred[np.argsort(-pred[:,4],kind='stable')]; code=pred[:,5].astype(int); pc=(code==8).astype(int) if strategy=='A' else code; pa=np.stack([code//4,code//2%2,code%2],1) if strategy=='A' else (pred[:,6:9]>=.5).astype(int)
                sel=bi==i; xywh=boxes[sel]; g=np.concatenate([xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2],1)
                args=(pred,pc,pa,g,cls[sel],attrs[sel],a.conf); name=records[i][0]
                if name not in groups: groups[name]=Accumulator()
                # Preserve compatibility with the COCOeval validation subclass.
                if type(overall).add is _BASE_ADD:
                    prepared=overall.prepare(*args); overall.add_prepared(prepared); groups[name].add_prepared(prepared)
                else:
                    overall.add(*args); groups[name].add(*args)
            if (step+1)%100==0: print(f'{step+1}/{len(loader)}',flush=True)
        result=dict(strategy=strategy,protocol=protocol,seed=cfg['seed'],epoch=epoch,split=a.split,checkpoint=str(a.checkpoint),confidence=a.conf,ap_definition='101-point interpolated precision; native top-k; no confidence filtering for AP',parameters=sum(p.numel() for p in model.parameters()),overall=overall.result(),by_dataset={k:v.result() for k,v in sorted(groups.items())})
        header=dict(format_version=1, strategy=strategy,protocol=protocol,seed=cfg['seed'],epoch=epoch,split=a.split,
                    checkpoint=str(a.checkpoint),data_root=str(root),size=size,confidence=a.conf,
                    images=overall.images,batches=len(loader),coordinate_system='letterbox pixels; predictions xyxy; GT xywh center',
                    prediction_columns=['x1','y1','x2','y2','confidence','class']+([] if strategy=='A' else list(NAMES)),
                    gt_classes=['vehicle','plate'],attribute_threshold=.5)
        cache.writestr('metadata.json',json.dumps(header,indent=2,allow_nan=False))
    output_tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    cache_tmp.replace(a.predictions)
    output_tmp.replace(a.output)
    print(json.dumps(result['overall'],indent=2)); print('Saved',a.output); print('Saved',a.predictions)

if __name__=='__main__': main()
