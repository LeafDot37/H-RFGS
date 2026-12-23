"""Numerical source maps for figures. Outputs are checked against the archived scores."""
from select_results import *
from PIL import Image
from pathlib import Path
import torch,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from hrfgs import Panel,SpectrumRenderer
from hrfgs.validation import build_model,pilot

def read(path):
    with Image.open(path) as f:
        a=np.array(f.convert('RGB'))
    assert a.shape==(200,300,3)
    return a
def array(x):
    return x.cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
def psnr(a,b):
    return -10*np.log10(np.mean(((array(a).astype(float)-array(b).astype(float))/255)**2))
def check(tag,x,y,score,limit=.04):
    error=abs(float(psnr(x,y)-score))
    errors[tag]=error
    if error>=limit:raise ValueError((tag,psnr(x,y),score,error))

def public_maps():
    d=pd.read_csv(OUTPUT/'public_paired.csv').fillna({'example':''})
    for _,r in d[d.example!=''].iterrows():
        view=int(r['view'])
        for op,k in [('CBF','cb'),('MVDR','mv')]:
            dest=BASE/'RF-3DGS_trained_RRF'/('3dgs_'+op+'_100')/'test/ours_40000'
            name='%05d.png'%int(r[k+'_idx'])
            tag=r.example+'_'+k
            maps[tag+'_gt']=gt=read(BASE/'training-rf-spectrum'/('3dgs_'+op+'_100')/'images'/('%05d.png'%view))
            assert np.array_equal(gt,read(dest/'gt'/name))
            maps[tag+'_rf']=rf=read(dest/'renders'/name)
            maps[tag+'_ours']=ours=read(CHECK/'official640'/op/('%05d.png'%view))
            check(tag+'_rf',rf,gt,r[k+'_rf_rgb'],.001)
            check(tag+'_ours',ours,gt,r[k+'_rgb'])

def truth_mv(db,link):
    lo,hi=link.reference_db
    return render.rgb(((torch.as_tensor(db)-lo)/(hi-lo)).clamp(0,1))

@torch.no_grad()
def paired_maps():
    c=cfg['frozen']
    labels=label_map('axes','frozen')
    table=pd.read_csv(OUTPUT/'heldout.csv').set_index(['tx','view'])
    for i,row in enumerate(c['rows']):
        key=int(row['tx']),int(row['view'])
        reference=table.loc[key]
        with sample(labels[key]) as z:
            for name,model in (('iso',iso),('panel',panel)):
                m=name=='panel'
                suffix='1' if m else ''
                t=Panel(4,4,'tr38901',float(z['yaw'])) if m else Panel()
                beam=pilot(int(z['seed'])) if m else None
                if m:assert np.allclose(array(beam),z['probe'],rtol=1e-6,atol=1e-7)
                link=model.illuminate(z['tx'],t).query(z['xyz'],float(z['angle']))
                y=render.render(link,beam)
                tag=f'f{i}_{name}'
                cb=render.rgb(torch.as_tensor(z['cb'+suffix].astype('float32')/65535))
                mv=truth_mv(z['db'+suffix],link)
                if m:
                    target=z['pd1']
                    maps[tag+'_w']=array(link.optimal())
                    maps[tag+'_beam']=array(beam)
                else:
                    target=np.zeros(256)
                    np.add.at(target,(z['idx'].astype(int)//5).clip(0,255),(np.abs(z['x'])**2).sum(0))
                for op,s,a in [('cb','cbf_rgb',cb),('mv','mvdr_rgb',mv)]:
                    maps[tag+'_'+op+'_ours']=array(y[s])
                    maps[tag+'_'+op+'_gt']=array(a)
                    check(tag+'_'+op,y[s],a,reference[op+'_rgb_'+name])
                maps[tag+'_profile']=np.stack([target,array(y['delay_power'])])
            maps[f'f{i}_tx']=z['tx']
            maps[f'f{i}_rx']=z['xyz']
            maps[f'f{i}_yaw']=z['yaw']
        print('Checked frozen',key,flush=True)

@torch.no_grad()
def excitation_maps():
    c=cfg['crossed']
    key=int(c['tx']),int(c['view'])
    record=label_map('beam','sealed')[key]
    table=pd.read_csv(OUTPUT/'crossed.csv').set_index(['tx','view','yaw','beam'])
    with sample(record) as z:
        maps['weights']=z['probes']
        maps['cross_tx']=z['tx']
        maps['cross_rx']=z['rx']
        maps['cross_yaw']=np.array([z['yaw1'],z['yaw2']])
        for j in (1,2):
            t=Panel(4,4,'tr38901',float(z[f'yaw{j}']))
            rx=z['rx'].astype('float32')
            l=panel.illuminate(z['tx'],t).query(rx,float(z['rx_yaw']))
            for b,n in enumerate(z['names']):
                r=table.loc[(*key,(j-1)*60,str(n))]
                beam=torch.as_tensor(z['probes'][b]).cfloat()
                y=render.render(l,beam)
                tag=f'c{j}_{b}'
                cb=(torch.as_tensor(z[f'coherent{j}'][b]).cfloat().conj()@render.cbf).abs().view(200,300)
                cb=render.rgb((cb-cb.min())/(cb.max()-cb.min()).clamp_min(1.e-12))
                mv=truth_mv(z[f'db{j}'][b],l)
                for op,s,a in [('cb','cbf_rgb',cb),('mv','mvdr_rgb',mv)]:
                    maps[tag+'_'+op+'_ours']=array(y[s])
                    maps[tag+'_'+op+'_gt']=array(a)
                    check(tag+'_'+op,y[s],a,r[op+'_rgb'])
                maps[tag+'_profile']=np.stack([z[f'pd{j}'][b],array(y['delay_power'])])
            print('Checked crossed',key,j,flush=True)

if __name__=='__main__':
    torch.set_num_threads(5)
    maps={};errors={}
    cfg=json.loads((OUTPUT/'selection.json').read_text())
    public_maps()
    render=SpectrumRenderer()
    iso=build_model(DATA,'iso')
    panel=build_model(DATA,'panel')
    paired_maps()
    excitation_maps()
    np.savez_compressed(OUTPUT/'comparison_maps.npz',**maps)
    (OUTPUT/'image_replay.json').write_text(json.dumps(errors,indent=2)+'\n')
    print(len(errors),'score checks. Max PSNR disagreement',max(errors.values()))

