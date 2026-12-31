"""Use supplied COCO boxes and generate mask proposals from original pills; deterministic split-first composite scenes."""
from pathlib import Path
import zipfile,io,json,random,hashlib
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scipy import ndimage as ndi

def read_sources(root):
    out=[]
    for src, filename in [('PV','PharmaVision_COCO.zip'),('DC','Defective Pill Classifier.v1i.coco.zip')]:
        with zipfile.ZipFile(root/filename) as z:
            for split in ['train','valid','test']:
                paths=[n for n in z.namelist() if n.endswith(f'{split}/_annotations.coco.json')]
                assert len(paths)==1, (filename,split,paths)
                path=paths[0];d=json.loads(z.read(path));prefix=path.rsplit('/',1)[0]+'/'
                by={}
                for a in d['annotations']:
                    assert a['image_id'] not in by, 'Expected one box per original image'
                    by[a['image_id']]=a
                assert len(by)==len(d['images'])
                for im in d['images']:
                    a=by[im['id']];x,y,w,h=map(float,a['bbox'])
                    assert a['category_id'] in (1,2)
                    # PV IDs: 1 normal and 2 damaged; DC IDs: 1 Edge Defect and 2 Normal.
                    label=a['category_id'] if src=='PV' else 3-a['category_id']
                    assert 0<=x<x+w<=im['width']+.11 and 0<=y<y+h<=im['height']+.11
                    box=[x,y,min(x+w,im['width']),min(y+h,im['height'])]
                    stem=Path(im['file_name']).stem if src=='PV' else str(im['id'])
                    out.append(dict(id=f'{src}_{split}_{stem}',source=src,split=split,label=label,
                                    raw=z.read(prefix+im['file_name']),box=box,filename=im['file_name'],
                                    size=(im['width'],im['height'])))
    assert len(out)==831 and len({r['id'] for r in out})==831
    return out

def segment(im,box=None,source="PV"):
    # Estimate foreground from color contrast to the image border, not from class.
    w,h=im.size; scale=min(1,256/max(w,h)); sw,sh=max(1,round(w*scale)),max(1,round(h*scale))
    rgb=np.asarray(im.resize((sw,sh),Image.Resampling.LANCZOS)).astype(float)
    yy,xx=np.indices((sh,sw)); pad=max(2,round(min(sw,sh)*.035))
    border=(yy<pad)|(xx<pad)|(yy>=sh-pad)|(xx>=sw-pad)
    # robust distance to multiple background colors
    bg=rgb[border]; centers=np.percentile(bg,[15,50,85],axis=0)
    dist=np.min(np.linalg.norm(rgb[:,:,None,:]-centers[None,None,:,:],axis=3),axis=2)
    thresh=max(12,float(np.percentile(dist[border],90))+6)
    roi=np.ones((sh,sw),bool)
    if box is not None:
        x1,y1,x2,y2=np.array(box)*scale; roi=(xx>=x1-2)&(xx<=x2+2)&(yy>=y1-2)&(yy<=y2+2)
    candidates=[]
    for mult in [1,.7,1.4,2.0,.45]:
        m=(dist>thresh*mult)&roi
        m=ndi.binary_opening(m,iterations=1);m=ndi.binary_closing(m,iterations=2);m=ndi.binary_fill_holes(m)
        lab,n=ndi.label(m)
        if n==0:continue
        sizes=np.bincount(lab.ravel());sizes[0]=0
        # choose component with substantial area and near center
        ids=np.argsort(sizes)[-3:]
        for i in ids:
            if not sizes[i]:continue
            a=lab==i; ys,xs=np.where(a); area=a.mean()
            if area<.06 or area>.94:continue
            x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1
            fill=area*sw*sh/((x1-x0)*(y1-y0)); center=(xs.mean()/sw-.5)**2+(ys.mean()/sh-.5)**2
            touch=(a[0].mean()+a[-1].mean()+a[:,0].mean()+a[:,-1].mean())
            score=fill*1.1 + min(area,.65)*.65 - 3*center - 2*touch
            if box is not None:
                b=np.array(box)*scale; inter=max(0,min(x1,b[2])-max(x0,b[0]))*max(0,min(y1,b[3])-max(y0,b[1])); union=(x1-x0)*(y1-y0)+(b[2]-b[0])*(b[3]-b[1])-inter
                score+=2*inter/max(1,union)
            candidates.append((score,a,fill,touch))
    if not candidates:return None,False
    _,m,fill,touch=max(candidates,key=lambda t:t[0])
    # Reject background fringe using a conservative center-color refinement.
    # For the DC source the pink tablet contrasts with the teal/gray background.
    if source=="DC":
        good=(rgb[:,:,0]-rgb[:,:,1]>12)&(rgb[:,:,0]-rgb[:,:,2]>7)&roi
    else:
        cx,cy=(x1+x2)/2,(y1+y2)/2
        center=rgb[(abs(xx-cx)<max(2,(x2-x1)*.12))&(abs(yy-cy)<max(2,(y2-y1)*.12))]
        fg=np.median(center,axis=0)
        fd=np.linalg.norm(rgb-fg,axis=2)
        good=fd<max(35,float(np.percentile(np.linalg.norm(center-fg,axis=1),95))*2+15)
    ref=ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_opening(m&good,iterations=1),iterations=2))
    ids,n=ndi.label(ref);vol=np.bincount(ids.ravel());vol[0]=0
    if n:
        ref=ids==vol.argmax()
        if .60*m.sum()<=ref.sum()<=m.sum()*1.05:
            m=ref
    ys,xs=np.where(m)
    if not len(xs):return None,False
    fill=m.sum()/((xs.max()-xs.min()+1)*(ys.max()-ys.min()+1))
    touch=m[0].mean()+m[-1].mean()+m[:,0].mean()+m[:,-1].mean()
    mask=Image.fromarray((m*255).astype('uint8')).resize((w,h),Image.Resampling.NEAREST)
    if box is not None:
        # Keep the annotated box unchanged; trim only the synthetic foreground.
        restrict=Image.new('L',(w,h),0)
        ImageDraw.Draw(restrict).rectangle((int(box[0]),int(box[1]),min(w-1,int(np.ceil(box[2])-1)),min(h-1,int(np.ceil(box[3])-1))),fill=255)
        mask=Image.fromarray(np.minimum(np.asarray(mask),np.asarray(restrict)))
        mb=mask.getbbox()
        if not mb:return None,False
        bw,bh=box[2]-box[0],box[3]-box[1]
        # Require substantial spatial agreement with supplied box; no guessed full-rectangle masks.
        agreement=(mb[2]-mb[0])*(mb[3]-mb[1])/max(1,bw*bh)
        occupancy=np.count_nonzero(np.asarray(mask))/max(1,bw*bh)
        ok=agreement>=.72 and occupancy>=.38 and fill>.40
        return mask,bool(ok)
    return mask, bool(fill>.40 and touch<.20)

def prepare(root,output):
    output.mkdir(exist_ok=True,parents=True); crops=output/'crops';crops.mkdir(exist_ok=True)
    records=[]; seen=set()
    for r in read_sources(root):
        im=Image.open(io.BytesIO(r['raw'])).convert('RGB'); key=hashlib.sha256(im.tobytes()).hexdigest()
        if key in seen:raise ValueError('Duplicate pixel data found; review split before proceeding.')
        seen.add(key)
        assert im.size==r['size'], r['id']
        mask,ok=segment(im,r['box'],r['source'])
        bbox=mask.getbbox() if mask is not None else None
        box=r['box']  # ALWAYS use supplied COCO annotation, regardless of mask quality.
        name=r['id']+Path(r['filename']).suffix.lower()
        (output/name).write_bytes(r['raw'])
        cropfile=None
        if ok and bbox:
            crop=im.crop(bbox).convert('RGBA');crop.putalpha(mask.crop(bbox))
            cropfile=r['id']+'.png';crop.save(crops/cropfile)
        records.append({k:r[k] for k in ('id','source','split','label')}|dict(image=name,box=[float(v) for v in box],crop=cropfile,
                    weak_box=r['source']=='PV',box_source='AI-generated COCO' if r['source']=='PV' else 'Roboflow COCO'))
    (output/'records.json').write_text(json.dumps(records,indent=1))
    return records

def scene(records,output,index,split,seed=42,size=960,sides=(150,300)):
    rng=random.Random(seed+index+{'train':0,'valid':100000,'test':200000}[split])
    np_rng=np.random.default_rng(seed+index+{'train':0,'valid':100000,'test':200000}[split])
    # low-contrast procedural belt texture; not claimed real factory data
    base=rng.choice([(40,55,65),(47,53,54),(76,85,92),(32,50,75)])
    noise=np_rng.normal(0,2.5,(size,size,1)); arr=np.clip(np.array(base)[None,None,:]+noise,0,255).astype('uint8')
    canvas=Image.fromarray(arr).convert('RGBA'); boxes=[];labels=[];donors=[]
    by={l:[r for r in records if r['split']==split and r['label']==l and r['crop']] for l in (1,2)}
    count=rng.randint(4,9); cells=rng.sample(list(range(9)),count)
    classes=[1,2]+[rng.choice([1,2]) for _ in range(count-2)];rng.shuffle(classes)
    used=set()
    for cell,label in zip(cells,classes):
        eligible=[r for r in by[label] if r['id'] not in used]
        if not eligible:continue
        source=rng.choice(sorted(set(r['source'] for r in eligible)))
        r=rng.choice([r for r in eligible if r['source']==source]);used.add(r['id'])
        pill=Image.open(output/'crops'/r['crop']).convert('RGBA')
        pill=pill.rotate(rng.uniform(-180,180),resample=Image.Resampling.BICUBIC,expand=True)
        pill=pill.crop(pill.getbbox()); side=rng.randint(*sides)  # V3: bigger pills, so small cracks and scratches stay visible
        pill.thumbnail((side,side),Image.Resampling.LANCZOS)
        pw,ph=pill.size; cellsize=size//3
        x=(cell%3)*cellsize+rng.randint(7,cellsize-pw-7); y=(cell//3)*cellsize+rng.randint(7,cellsize-ph-7)
        # mild luminance variation without erasing defects
        rgb=np.array(pill); rgb[:,:,:3]=np.clip(rgb[:,:,:3].astype(float)*rng.uniform(.90,1.10),0,255).astype('uint8')
        pill=Image.fromarray(rgb); alpha=pill.getchannel('A'); ab=alpha.point(lambda v:255 if v>=128 else 0).getbbox()
        if not ab:continue
        canvas.alpha_composite(pill,(x,y));boxes.append([x+ab[0],y+ab[1],x+ab[2],y+ab[3]]);labels.append(label);donors.append(r['id'])
    assert len(set(labels))==2
    return canvas.convert('RGB'),boxes,labels,donors

def generate(records,output,counts,seed=42):
    items=[]
    folder=output/'scenes';folder.mkdir(exist_ok=True)
    for split,n in counts.items():
        if n: print(f'Generating {n} {split} scenes...',flush=True)
        for j in range(n):
            im,b,l,donors=scene(records,output,j,split,seed)
            name=f'{split}_{j:05}.jpg';im.save(folder/name,quality=95)
            items.append(dict(id=f'scene_{split}_{j}',split=split,source='synthetic',image='scenes/'+name,boxes=b,labels=l,donors=donors))
    assert not (set(d for a in items if a['split']=='train' for d in a['donors']) & set(d for a in items if a['split']!='train' for d in a['donors']))
    (output/'scenes.json').write_text(json.dumps(items))
    return items
