"""Show every future step at the same fixed validation window across decoders."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image,ImageDraw


def compare(baseline,projective,hybrid,output,split='val'):
    roots=[Path(baseline),Path(projective),Path(hybrid)]
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    metadata=sorted(roots[-1].glob(f'{split}_*.json'))
    if not metadata:raise ValueError('no fixed-window visualization metadata')
    records=[]
    for marker in metadata:
        stem=marker.stem
        details=[json.loads((root/marker.name).read_text())for root in roots]
        for key in ['scene_id','anchor','window_index','mode']:
            if len({d[key]for d in details})!=1:raise ValueError('comparison windows/modes differ: '+key)
        gifs=[root/(stem+'.gif')for root in roots]
        images=[Image.open(p)for p in gifs]
        count=images[-1].n_frames
        if any(i.n_frames!=count or i.width not in (1280,1600)for i in images):raise ValueError('unsupported frame count/layout')
        sheet=Image.new('RGB',(1320,count*120+38),'white');draw=ImageDraw.Draw(sheet)
        for j,title in enumerate(['True future','V2 anchor warp','Projective color fill','Hybrid textured fill']):
            draw.text((42+320*j,8),title,fill='black')
        for step in range(count):
            for img in images:img.seek(step)
            def crop(img,column):return img.convert('RGB').crop((320*column,52,320*(column+1),159))
            columns=[crop(images[-1],0)]+[crop(img,2 if img.width==1600 else 1)for img in images]
            draw.text((2,40+step*120),str(step+1),fill='black')
            for j,frame in enumerate(columns):sheet.paste(frame,(40+320*j,38+step*120))
        sheet.save(out/(stem+'_all_steps.png'))
        for img in images:img.close()
        records.append(dict(window=details[-1],future_steps=count,selection='All steps of every fixed-middle-window visualization; no ranking or filtering.',
            inputs=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),checkpoint_sha256=d.get('checkpoint_sha256'),checkpoint_provenance='source visualization metadata' if d.get('checkpoint_sha256') else 'legacy visualization did not record checkpoint hash')for p,d in zip(gifs,details)]))
    (out/'comparison_inputs.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['baseline','projective','hybrid','output']:p.add_argument('--'+key,required=True)
    p.add_argument('--split',choices=['val','test'],default='val')
    compare(**vars(p.parse_args()))
