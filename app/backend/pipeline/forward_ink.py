"""Forward screen-change journal. No semantic boxes, ASR, or questions enter the scan."""
from collections import deque
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import base64
import json
import zlib

import cv2
import numpy as np

METHOD = "forward_ink_growth_v1"
WIDTH = 640
PERIOD = .20


def dist(a,b):
    d=cv2.absdiff(a,b)
    return cv2.max(cv2.max(d[:,:,0],d[:,:,1]),d[:,:,2])


def fragments(base,prev,now,nxt):
    diff=dist(prev,now)
    if np.count_nonzero(diff>44)>.035*diff.size:
        return
    # First crop to changed pixels; most frames in a slide lecture are unchanged.
    extent=cv2.boundingRect((diff>44).astype(np.uint8))
    x,y,w,h=extent
    if not w:return
    roi=np.s_[y:y+h,x:x+w]
    cur=now[roi];hsv=cv2.cvtColor(cur,cv2.COLOR_BGR2HSV)
    keep=((diff[roi]>44)&(dist(cur,nxt[roi])<38)&(dist(base[roi],cur)>50)
          &((hsv[:,:,1]>65)|(hsv[:,:,2]<135)))
    n,labels,stats,_=cv2.connectedComponentsWithStats(keep.astype(np.uint8),8)
    for j in range(1,n):
        xx,yy,ww,hh,area=map(int,stats[j])
        if area<3 or area>.008*diff.size:continue
        mask=labels[yy:yy+hh,xx:xx+ww]==j
        col=np.median(cur[yy:yy+hh,xx:xx+ww][mask],axis=0).astype(int)
        yield dict(box=[x+xx,y+yy,ww,hh],area=area,bgr=col.tolist(),
                   mask=base64.b64encode(zlib.compress(np.packbits(mask).tobytes())).decode())


def unpack(f):
    x,y,w,h=f['box']
    bits=np.frombuffer(zlib.decompress(base64.b64decode(f['mask'])),np.uint8)
    yy,xx=np.where(np.unpackbits(bits,count=w*h).reshape(h,w))
    return y+yy,x+xx


def same_ink(pixels,color):
    # Thin strokes blend with their background. Compare hue, not absolute opacity.
    p=cv2.cvtColor(np.ascontiguousarray(pixels.reshape(-1,1,3)),cv2.COLOR_BGR2HSV).reshape(-1,3).astype(int)
    h,s,v=map(int,cv2.cvtColor(np.uint8([[color]]),cv2.COLOR_BGR2HSV)[0,0])
    if s<55:return (p[:,1]<70)&(p[:,2]<150)
    delta=np.abs(p[:,0]-h)
    return (p[:,1]>40)&(np.minimum(delta,180-delta)<14)


def scan(video, metadata, dest):
    path=Path(video);dest=Path(dest)
    visits=sorted((float(e['timestamp_sec']),e['scene_index']) for e in metadata if e.get('capture_type')=='base')
    sig=[path.stat().st_size,path.stat().st_mtime_ns,visits,WIDTH,PERIOD,1]
    if dest.exists():
        obj=json.loads(dest.read_text())
        if obj['signature']==json.loads(json.dumps(sig)):return obj
    if not visits:raise ValueError("No slide visit times")
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():raise ValueError("Cannot open source video")
    events=[]; history=deque(maxlen=3); index=-1;last=-1.;frames=sampled=0;track=0;active=[]
    shape=None
    try:
        while cap.grab():
            frames+=1;t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if t<visits[0][0]:continue
            if index+1<len(visits) and t>=visits[index+1][0]:
                while index+1<len(visits) and t>=visits[index+1][0]:index+=1
                history.clear();active=[];last=-1.
            if t-last<PERIOD-.001:continue
            ok,im=cap.retrieve()
            if not ok:raise ValueError(f"Missing frame at {t}")
            sampled+=1;last=t
            im=cv2.resize(im,(WIDTH,round(im.shape[0]*WIDTH/im.shape[1])),interpolation=cv2.INTER_AREA)
            shape=im.shape[:2]
            if not history:base=im
            history.append((t,im))
            if len(history)<3:continue
            (lo,prev),(hi,now),(_,nxt)=history
            active=[a for a in active if hi-a['hi']<=.45]
            for f in fragments(base,prev,now,nxt):
                x,y,w,h=f['box'];color=f['bgr']
                neighbors=set()
                for a in active:
                    u,v,r,b=a['box']
                    if (max(x-u-r,u-x-w,y-v-b,v-y-h)<=4
                            and max(abs(p-q) for p,q in zip(color,a['bgr']))<55):
                        neighbors.add(a['track'])
                if len(neighbors)==1:tid=neighbors.pop()
                else:track+=1;tid=track
                f.update(scene=visits[index][1],lo=lo,hi=hi,track=tid)
                active.append(f);events.append(f)
        if not frames or shape is None or (cap.get(cv2.CAP_PROP_FRAME_COUNT)>0
               and frames+3 < cap.get(cv2.CAP_PROP_FRAME_COUNT)*.99):
            raise ValueError("Incomplete forward video scan")
    finally:cap.release()
    obj=dict(signature=sig,shape=shape,decoded=frames,sampled=sampled,tracks=track,events=events,last_sec=last)
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(obj,separators=(',',':')));tmp.replace(dest)
    return obj


def _exclude_closed_prefix(hits, ink, kind, audit):
    """An arrow's bounding box can include an earlier circle around its tail."""
    if kind not in {"arrow", "underline"}:
        return hits, ink
    tracks = defaultdict(list)
    for event, yy, xx in hits:
        tracks[event["track"]].append((event, yy, xx))
    if len(tracks) < 2:
        return hits, ink
    first, *rest = tracks.values()
    later = [h for group in rest for h in group]
    if first[-1][0]["hi"] > later[0][0]["lo"] + 1e-6:
        return hits, ink
    loop = np.zeros(ink.shape, np.uint8)
    tail = np.zeros_like(loop)
    for group, mask in ((first, loop), (later, tail)):
        for _, yy, xx in group:
            mask[yy, xx] = 1
    _, _, w, h = cv2.boundingRect(loop)
    _, _, tw, th = cv2.boundingRect(tail)
    if min(w, h) < 7 or max(tw, th) < 2 * max(w, h):
        return hits, ink
    # Allow small sampling gaps, but not a short line, pen lift or arrowhead.
    # At the journal's resolution an antialiased curve may lose several pixels.
    gap = 5 if min(w, h) >= 20 else 3
    kernel = np.ones((gap, gap), np.uint8)
    closed = cv2.morphologyEx(np.pad(loop, gap), cv2.MORPH_CLOSE, kernel)
    _, _, stats, _ = cv2.connectedComponentsWithStats(1 - closed, connectivity=4)
    if not any(area >= .2 * w * h for area in stats[2:, cv2.CC_STAT_AREA]):
        return hits, ink
    if audit is not None:
        audit["excluded_closed_track"] = first[0][0]["track"]
    return [hit for hit in hits if hit[0]["track"] != first[0][0]["track"]], (
        ink & ((cv2.dilate(loop, kernel) == 0) | (tail > 0)))


def match_episode(events, rect, blank, final, audit=None, *, kind=None,get_crop=None):
    """Join visible fragments to a completed box, without assuming letters touch."""
    x,y,r,b=rect
    ref=final[y:b,x:r]
    hsv=cv2.cvtColor(ref,cv2.COLOR_BGR2HSV)
    ink=(dist(ref,blank[y:b,x:r])>50)&((hsv[:,:,1]>65)|(hsv[:,:,2]<135))
    size=int(ink.sum())
    def reject(reason):
        if audit is not None:audit['status']=reason
        return None
    if size<15:return reject("insufficient_final_ink")
    hits=[]; first_by_id={}
    for e in events:
        first_by_id.setdefault(e['track'],e['hi'])
        u,v,w,h=e['box']
        if u>=r or v>=b or u+w<=x or v+h<=y:continue
        yy,xx=unpack(e)
        valid=(xx>=x)&(xx<r)&(yy>=y)&(yy<b)
        if valid.sum()<.78*len(xx):continue
        yy,xx=yy[valid]-y,xx[valid]-x
        valid=ink[yy,xx] & same_ink(ref[yy,xx],e['bgr'])
        if valid.sum()>=max(3,.62*e['area']):
            hits.append((e,yy[valid],xx[valid]))
    if not hits:return reject("no_matching_forward_fragments")
    hits, ink = _exclude_closed_prefix(hits, ink, kind, audit)
    size = int(ink.sum())
    if size < 15:return reject("insufficient_independent_stroke")
    groups=[]
    for hit in hits:
        if not groups or hit[0]['lo']-groups[-1][-1][0]['hi']>1:groups.append([])
        groups[-1].append(hit)
    choices=[]
    coverages=[]
    for g in groups:
        mask=np.zeros_like(ink)
        for _,yy,xx in g:mask[yy,xx]=True
        coverage=mask.sum()/size
        coverages.append(coverage)
        if coverage<.72 or g[-1][0]['hi']-g[0][0]['lo']>12:continue
        ids={e['track'] for e,_,_ in g}
        if any(first_by_id[k]<g[0][0]['hi']-.001 for k in ids):continue
        choices.append((g,mask,coverage))
    if audit is not None:audit['max_coverage']=round(float(max(coverages)),3)
    if len(choices)!=1 or sum(c>.12 for c in coverages)!=1:
        if get_crop is not None:
            from .stroke_groups import verified_group
            candidate=verified_group(hits,ink,ref,rect,kind,get_crop,audit)
            if candidate is not None:return candidate
        return reject("no_unique_complete_episode")
    return choices[0]


def refine_forward(video,slides,path,journal=None):
    from .ink_onset import frame_at
    from .ink_before_speech import PRECISE
    from . import stroke_origin as so
    path,slides=Path(path),Path(slides)
    meta=json.loads((slides/'metadata.json').read_text())
    journal=Path(journal) if journal else path.with_suffix('.forward-events.json')
    data=scan(video,meta,journal)
    stamp=path.with_suffix('.forward-v1.json')
    sig=[6,journal.stat().st_mtime_ns,(slides/'metadata.json').stat().st_mtime_ns,path.stat().st_mtime_ns]
    if stamp.exists() and json.loads(stamp.read_text())==sig:return
    records=json.loads(path.read_text())
    entries={e['filename']:e for e in meta if e.get('filename')}
    starts={e['scene_index']:e['timestamp_sec'] for e in meta if e['capture_type']=='base'}
    by_scene=defaultdict(list)
    for e in data['events']:by_scene[e['scene']].append(e)
    cap=cv2.VideoCapture(str(video))
    shape=data['shape'];h,w=shape
    @lru_cache(maxsize=40)
    def at(t):return frame_at(cap,t)
    proposed=[];known=[];audit=[]
    try:
        for event in records:
            src=entries.get(Path(event.get('annot_path') or '').name)
            if not src:continue
            scene=src['scene_index']
            for idx,m in enumerate(event['annotations']):
                note=dict(source=src['filename'],index=idx,status='unverified_source')
                audit.append(note)
                if m.get('ink_onset_method')==METHOD:
                    for k in ('ink_onset_method','ink_onset_lo','ink_onset_hi','ink_origin_x','ink_origin_y','forward_track_ids','forward_group_fragments','group_review_basis'):
                        m.pop(k,None)
                    m.update(m.pop('pre_forward_onset',{}))
                if m.get('ink_onset_method') in PRECISE:
                    note['status']='existing_onset'
                    known.append((scene,m,m));continue
                if m.get('ink_origin_review_exclusion'):
                    note['status']='review_exclusion';continue
                if not m.get('annotation_bbox'):continue
                snap=entries.get(Path(m.get('source_snapshot_path') or '').name)
                if not snap or snap['scene_index']!=scene:continue
                review=m.get('reviewed_ink_group')
                t=snap['timestamp_sec'];base=at(starts[scene]);final=at(t)
                official=cv2.imread(str(slides/snap['filename']))
                if official is None or dist(cv2.resize(official,(final.shape[1],final.shape[0]),interpolation=cv2.INTER_AREA),final).mean()>8:continue
                small=lambda im:cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
                bbox=m['annotation_bbox'];lower=starts[scene]
                if review:
                    lower,end=review['window']
                    if not starts[scene]<=lower<end<=t:continue
                    t=end;bbox=review['box'];base=at(lower);final=at(end)
                rect=so.roi_for(bbox,shape)
                if not rect:continue
                x,y,right,bottom=rect
                def get_crop(tm):return small(at(max(starts[scene],min(tm,t))))[y:bottom,x:right]
                hit=match_episode([e for e in by_scene[scene] if lower<=e['hi']<=t+.001],rect,small(base),small(final),note,
                                  kind=m.get('type'),get_crop=get_crop)
                if not hit:continue
                g,mask,coverage=hit
                first=g[0][0]
                note.update(status='unverified_native_onset',track_ids=sorted({e['track'] for e,_,_ in g}),first_window=[first['lo'],first['hi']])
                # Reject an already drawn mark and verify the new pixels at source frame rate.
                big=so.roi_for(bbox,final.shape)
                u,v,r,b=big
                roi=np.s_[v:b,u:r];ref=final[roi];blank=base[roi]
                pix=(dist(ref,blank)>55)
                scaled=cv2.resize(mask.astype(np.uint8),(r-u,b-v),interpolation=cv2.INTER_NEAREST)>0
                pix &= cv2.dilate(scaled.astype(np.uint8),np.ones((3,3),np.uint8))>0
                def visible(im):return pix & (dist(im,ref)<48) & (dist(im,blank)>45)
                grouped=note.get('grouped_from_frames',False) or bool(review)
                samples=so.read_crop_samples(cap,max(lower,first['lo']-(.8 if grouped else .25)),min(t,first['hi']+.40),big,final.shape)
                if len(samples)<6:continue
                prior = None
                if "excluded_closed_track" in note:
                    # Compare to the stationary, completed loop, not the bare slide.
                    previous = samples[0][1]
                    prior = (dist(previous,blank)>55) & (dist(previous,ref)<48)
                    if not prior.any() or not all(
                        np.mean(dist(im,previous)[prior] < 48) > .95 for _, im in samples[1:3]
                    ):continue
                    pix &= dist(previous,ref)>55
                    if pix.sum()<15:continue
                if grouped:
                    # Reconstruct the added pixels before later writing obscures them.
                    from .stroke_groups import first_group_trace
                    ref=at(min(t,g[-1][0]['hi']+.20))[roi]
                    initial=samples[0][1]
                    if (visible(initial)&(dist(initial,blank)>55)).sum()>max(3,.06*pix.sum()):continue
                    f=first_group_trace(samples,ref,pix,big,final.shape)
                else:
                    if any(visible(im).sum()>2 for _,im in samples[:2]):continue
                    f=so.locate(samples,visible,int(pix.sum()),big,final.shape,previous_ink=prior)
                if not f or not first['lo']-(.4 if grouped else .10)<=f['ink_onset_hi']<=first['hi']+(.4 if grouped else .05):continue
                px,py=f['ink_origin_x'],f['ink_origin_y']
                note['status']='competing_or_preexisting_stroke'
                def conflicts(q):
                    peer=q.get('reviewed_ink_group') or {}
                    window=peer.get('window') or q.get('reviewed_visibility_window')
                    return not(window and (f['ink_onset_hi']<window[0] or f['ink_onset_lo']>window[1]))
                if any(q is not m and box and conflicts(q) and box['x']<=px<=box['x']+box['w'] and box['y']<=py<=box['y']+box['h']
                       for q in event['annotations'] for box in [q.get('annotation_bbox')]):continue
                baseline=base if prior is None else at(samples[0][0])
                if so.enters_from_existing_stroke(at(f['ink_onset_lo']),baseline,final,px*final.shape[1],py*final.shape[0]):continue
                f.update(ink_onset_method=METHOD,forward_track_ids=sorted({e['track'] for e,_,_ in g}))
                if grouped:
                    f['forward_group_fragments']=[f"{e['track']}@{e['hi']:.3f}:{e['box'][0]},{e['box'][1]}" for e,_,_ in g]
                    f['group_review_basis']='source_reviewed_bounds' if review else 'automatic_frame_delta'
                proposed.append((scene,m,f,note))
        for s,m,f,note in proposed:
            def competing(sc,q,g):
                if m is q or sc!=s:return False
                if set(f['forward_track_ids']).intersection(g.get('forward_track_ids',[])):return True
                if abs(g['ink_onset_hi']-f['ink_onset_hi'])>.51:return False
                box=q.get('annotation_bbox')
                return box and box['x']<=f['ink_origin_x']<=box['x']+box['w'] and box['y']<=f['ink_origin_y']<=box['y']+box['h']
            if not any(competing(*other[:3]) for other in known+proposed):
                prev={k:m[k] for k in ('ink_onset_method','ink_onset_lo','ink_onset_hi') if k in m}
                m.update(f,pre_forward_onset=prev)
                note['status']='verified_onset'
    finally:cap.release()
    tmp=path.with_suffix('.forward.tmp');tmp.write_text(json.dumps(records,ensure_ascii=False,indent=2));tmp.replace(path)
    path.with_suffix('.forward-status.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    sig[-1]=path.stat().st_mtime_ns;stamp.write_text(json.dumps(sig))
