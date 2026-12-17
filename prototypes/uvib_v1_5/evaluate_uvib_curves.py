"""Offline UVIB1.5 diagnostics from format-1 prediction caches (NumPy only)."""
import argparse, hashlib, io, json, time, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np

VERSION = 1
IOU = np.linspace(.5,.95,10)
CONF = np.linspace(0,1,101)
RECALL = np.linspace(0,1,101)
ASSUMED = {'SSIG-SegPlate':'2','UFOP':'1','UFPR-VeSV':'1'}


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


def prepare(pred,xywh,gc,ga,strategy,conf):
    pred=pred[np.argsort(-pred[:,4],kind='stable')]
    code=pred[:,5].astype(int)
    pc=(code==8).astype(int) if strategy=='A' else code
    pa=np.stack([code//4,code//2%2,code%2],1) if strategy=='A' else (pred[:,6:9]>=.5).astype(int)
    g=np.concatenate([xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2],1)
    iou=ious(pred[:,:4],g)
    bits=np.zeros(len(pred),np.uint16); joint=np.zeros_like(bits)
    matched_ious=[]
    for k,t in enumerate(IOU):
        m=match(iou,pc,gc,t); valid=m>=0
        bits |= valid.astype(np.uint16)<<k
        v=np.flatnonzero(valid & (pc==0))
        joint[v] |= (pa[v]==ga[m[v]]).all(1).astype(np.uint16)<<k
        if k==0:
            for c in (0,1):
                j=np.flatnonzero(valid & (pc==c) & (pred[:,4]>=conf))
                matched_ious.append(iou[j,m[j]])
    return (np.bincount(gc,minlength=2),[(pred[pc==c,4],bits[pc==c],joint[pc==c],matched_ious[c]) for c in (0,1)])


def divide(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan,dtype=float),where=b!=0)


def clean(x):
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,list): return [clean(v) for v in x]
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    return x


def summarize(records,reference_conf):
    gt=np.sum([r[0] for r in records],axis=0)
    out={'images':len(records),'detection':{},'integrated':{}}
    grid=np.unique(np.r_[CONF,reference_conf]); base=int(np.argmin(abs(grid-reference_conf)))
    for c,name in enumerate(('vehicle','plate')):
        scores,bits,joint,mi=[np.concatenate([r[1][c][i] for r in records]) for i in range(4)]
        order=np.argsort(-scores,kind='stable'); scores=scores[order]; bits=bits[order]; joint=joint[order]
        # All confidence subsets are prefixes of the same stable confidence order.
        # Cast thresholds to cache dtype, matching NumPy comparison with Python float.
        counts=np.searchsorted(-scores,-grid.astype(scores.dtype),side='right')
        ranks=np.arange(1,len(scores)+1,dtype=np.int32)
        n=int(gt[c]); ap=[]; pr=[]; tp=[]; jt=[]
        for k in range(len(IOU)):
            cum=np.cumsum((bits>>k)&1,dtype=np.int32)
            tp.append(np.r_[0,cum][counts])
            if n and len(scores):
                rec=cum/n; prec=cum/ranks
                env=np.maximum.accumulate(prec[::-1])[::-1]
                sampled=np.append(env,0.)[np.searchsorted(rec,RECALL,side='left')]
            else: sampled=np.zeros(101) if n else np.full(101,np.nan)
            ap.append(float(np.mean(sampled))); pr.append(sampled)
            if c==0:
                jc=np.cumsum((joint>>k)&1,dtype=np.int32)
                jt.append(np.r_[0,jc][counts])
        tp=np.asarray(tp); ap=np.asarray(ap)
        d=dict(gt=n,ap_by_iou=ap,ap50=ap[0],ap80=ap[6],ap50_95=float(np.mean(ap)),
               pr_interpolated=pr,pred_by_conf=counts,tp_by_iou_conf=tp,
               precision_by_iou_conf=divide(tp,counts),recall_by_iou_conf=divide(tp,n),
               f1_by_iou_conf=divide(2*tp,counts+n),
               matched_iou_at_reference=dict(count=len(mi),mean=float(mi.mean()) if len(mi) else None,
                   quantiles=np.quantile(mi,[0,.1,.25,.5,.75,.9,1]) if len(mi) else None,
                   histogram=np.histogram(mi,bins=np.linspace(.5,1,21))[0]),
               reference=dict(pred=int(counts[base]),tp=int(tp[0,base]),fp=int(counts[base]-tp[0,base]),fn=int(n-tp[0,base])))
        out['detection'][name]=d
        if c==0:
            jt=np.asarray(jt)
            out['integrated']=dict(success_by_iou_conf=jt,joint_precision_by_iou_conf=divide(jt,counts),
                joint_recall_by_iou_conf=divide(jt,n),joint_f1_by_iou_conf=divide(2*jt,counts+n),
                reference_success=int(jt[0,base]))
    aps=np.stack([out['detection'][c]['ap_by_iou'] for c in ('vehicle','plate')])
    valid=~np.isnan(aps); maps=divide(np.nansum(aps,axis=0),valid.sum(axis=0))
    out['detection'].update(map_by_iou=maps,map50=maps[0],map80=maps[6],map50_95=float(np.mean(maps)))
    return clean(out)


def verify(got,ref):
    def eq(a,b,label):
        if a is None or b is None:
            if a is not b: raise ValueError(f'{label}: {a} != {b}')
        elif not np.isclose(a,b,rtol=0,atol=1e-10): raise ValueError(f'{label}: {a} != {b}')
    eq(got['images'],ref['images'],'images')
    for c in ('vehicle','plate'):
        a=got['detection'][c]; b=ref['detection'][c]
        for k in ('gt','ap50','ap50_95'): eq(a[k],b[k],f'{c}/{k}')
        for k,v in a['reference'].items(): eq(v,b[k],f'{c}/{k}')
    for k in ('map50','map50_95'): eq(got['detection'][k],ref['detection'][k],k)
    eq(got['integrated']['reference_success'],ref['integrated']['all_attributes_correct'],'joint successes')


def evaluate(folder,audit,identity,scope):
    ref=json.loads((folder/'evaluation_test_best.json').read_text()); groups=defaultdict(list); seen={}
    with zipfile.ZipFile(folder/'predictions_test_best.zip') as z:
        h=json.loads(z.read('metadata.json'))
        for k,v in {**identity,'split':'test'}.items():
            if h[k]!=v or ref[k]!=v: raise ValueError(f'Identity mismatch {k}')
        for k in ('epoch','confidence','checkpoint'):
            if h[k]!=ref[k]: raise ValueError(f'Reference mismatch {k}')
        if h['format_version']!=1 or h['attribute_threshold']!=.5: raise ValueError('Unsupported cache')
        names=[f'batches/{i:06d}.npz' for i in range(h['batches'])]
        if sorted(z.namelist())!=sorted(names+['metadata.json']): raise ValueError('Cache members mismatch')
        for step,name in enumerate(names):
            with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as f:
                pred=f['predictions']; bi=f['batch_idx']; xy=f['gt_xywh']; gc=f['gt_cls']; ga=f['gt_attrs']; paths=f['image_path']; ds=f['dataset']; ids=f['image_id']
                if pred.ndim!=3 or pred.shape[2]!=(6 if h['strategy']=='A' else 9) or not (len(pred)==len(paths)==len(ds)==len(ids)): raise ValueError('Invalid batch shape')
                if not np.isfinite(pred).all() or not np.isfinite(xy).all() or not np.isin(bi,np.arange(len(pred))).all() or not(len(bi)==len(xy)==len(gc)==len(ga)): raise ValueError('Invalid cache arrays')
                for i,p in enumerate(pred):
                    path=str(paths[i]); d=str(ds[i]); entry=audit[path]
                    if path in seen or entry['dataset']!=d or hashlib.sha256(path.encode()).hexdigest()[:24]!=str(ids[i]): raise ValueError(f'Invalid image identity: {path}')
                    cat=entry['category']; effective=ASSUMED.get(d,cat) if cat=='N/A' else cat
                    sel=bi==i; x=xy[sel]; c=gc[sel]; a=ga[sel]
                    seen[path]=hashlib.sha256(x.tobytes()+c.tobytes()+a.tobytes()).hexdigest()
                    r=prepare(p,x,c,a,h['strategy'],h['confidence'])
                    keys=[('overall',),('by_dataset',d)]
                    if scope=='audit': keys += [('by_original_category',cat),('by_dataset_original_category',d,cat),('by_category',effective),('by_dataset_category',d,effective)]
                    for key in keys: groups[key].append(r)
            if (step+1)%200==0: print(f'  cache {step+1}/{len(names)}',flush=True)
    if len(seen)!=h['images']: raise ValueError('Image count mismatch')
    digest=hashlib.sha256()
    for path,v in sorted(seen.items()): digest.update(json.dumps([path,v]).encode()+b'\n')
    result=dict(version=VERSION,metadata=h,scope=scope,gt_sha256=digest.hexdigest(),axes=dict(iou=IOU,confidence=np.unique(np.r_[CONF,h['confidence']]),recall=RECALL,matched_iou_histogram_edges=np.linspace(.5,1,21),matched_iou_quantile_levels=[0,.1,.25,.5,.75,.9,1]),assumptions_for_na=ASSUMED)
    # Identical original/effective groups share results; avoid sorting twice.
    memo={}
    for key,records in groups.items():
        signature=tuple(map(id,records))
        if signature not in memo: memo[signature]=summarize(records,h['confidence'])
        r=memo[signature]
        target=result
        for k in key[:-1]: target=target.setdefault(k,{})
        target[key[-1]]=r
        if key==('overall',): verify(r,ref['overall'])
        elif key[0]=='by_dataset': verify(r,ref['by_dataset'][key[1]])
        print('  '+ '/'.join(key)+' done',flush=True)
    if set(result['by_dataset'])!=set(ref['by_dataset']): raise ValueError('Dataset coverage mismatch')
    result['definitions']={'ap':'101-point interpolated precision, all cached top-k candidates, no confidence cutoff','pr_interpolated':'precision envelope sampled at recall 0..1; rows are IoU thresholds','confidence_curves':'rows are IoU thresholds; columns are confidence thresholds; inclusive cutoff cast to cache dtype','joint':'vehicle match and all three attributes correct; excludes plates','matched_iou':'IoU of matched TPs at IoU>=0.50 and original confidence; conditional distribution, not all GT','undefined':'null when denominator is zero'}
    result['reference_verified']=True
    return clean(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'experiments/UVIBv2Exp01')
    p.add_argument('--audit',type=Path,default=Path.home()/'codes/auditoria/auditoria_uvibv2/audit_results.json')
    p.add_argument('--output-dir',type=Path,default=Path.home()/'codes/uvibv2/curves_uvib15')
    p.add_argument('--protocols',nargs='+',choices=['all','s2g','g2s','cds'],default=['all','s2g','g2s','cds'])
    p.add_argument('--seeds',nargs='+',type=int,choices=[42,67,69],default=[42,67,69]); p.add_argument('--strategies',nargs='+',choices=list('ABC'),default=list('ABC'))
    p.add_argument('--audit-seeds',nargs='*',type=int,default=[42],help='Seeds with audit strata; others get overall and per dataset')
    args=p.parse_args(); raw=args.audit.read_bytes(); audit=json.loads(raw); ah=hashlib.sha256(raw).hexdigest()
    if any(e['category'] not in ('1','2','3','2+3','N/A') for e in audit.values()): raise ValueError('Invalid audit categories')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for protocol in args.protocols:
        baseline=None
        for seed in args.seeds:
            for s in args.strategies:
                name=f'{s}_{protocol}_seed{seed}'; path=args.output_dir/f'{name}.json'; scope='audit' if seed in args.audit_seeds else 'dataset'; identity=dict(strategy=s,protocol=protocol,seed=seed)
                if path.exists():
                    r=json.loads(path.read_text()); ref=json.loads((args.root/name/'evaluation_test_best.json').read_text())
                    if r['version']!=VERSION or r['scope']!=scope or r['audit_sha256']!=ah or not r['reference_verified'] or any(r['metadata'][k]!=v for k,v in identity.items()) or any(r['metadata'][k]!=ref[k] for k in ('epoch','checkpoint','confidence')): raise ValueError(f'Existing output incompatible: {path}')
                    verify(r['overall'],ref['overall']); print(name,'SKIP verified',flush=True)
                else:
                    t=time.monotonic(); print(name,'START',flush=True)
                    r=evaluate(args.root/name,audit,identity,scope); r['audit_sha256']=ah
                    if baseline is not None and baseline!=r['gt_sha256']: raise ValueError(f'GT differs within protocol: {name}')
                    tmp=path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))); tmp.replace(path)
                    print(name,f'DONE {time.monotonic()-t:.1f}s',flush=True)
                if baseline is None: baseline=r['gt_sha256']
                elif baseline!=r['gt_sha256']: raise ValueError(f'GT differs within protocol: {name}')
                del r
    print('QUEUE COMPLETE',flush=True)

if __name__=='__main__': main()
