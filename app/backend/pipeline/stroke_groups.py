"""Separate old ink from one locally coherent group of newly added strokes."""
import cv2
import numpy as np


def shape_matches(mask, kind):
    ys,xs=np.where(mask)
    if len(xs)<12:return False
    crop=mask[ys.min():ys.max()+1,xs.min():xs.max()+1].astype(np.uint8)
    h,w=crop.shape
    if kind=='underline':
        return w>=max(10,3*h) and (crop.any(axis=0)).mean()>.91
    if kind=='circle':
        closed=cv2.morphologyEx(crop,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours,tree=cv2.findContours(closed,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        return tree is not None and any(tree[0,i,3]>=0 and cv2.contourArea(c)>.27*h*w for i,c in enumerate(contours))
    if kind=='arrow':
        from .reverse_ink import axial_arrow
        return axial_arrow(crop.astype(bool))
    if kind=='handwritten_text':
        return h>=5 and w>=4 and h<=4*w
    if kind in ('bracket','other'):
        return cv2.connectedComponents(cv2.dilate(crop,np.ones((3,3),np.uint8)),8)[0]==2
    return False


def adjacent(a,b,pad):
    yy,xx=a;vv,uu=b
    return max(xx.min()-uu.max(),uu.min()-xx.max(),yy.min()-vv.max(),vv.min()-yy.max())<=pad


def verified_group(hits, ink, ref, rect, kind, get_crop, audit):
    from .forward_ink import dist,same_ink
    # Separate pen lifts from another visit to the same label. A word may have
    # disconnected letters; a line cannot jump across a wide blank space.
    groups=[]
    for hit in hits:
        e,yy,xx=hit
        if groups:
            g=groups[-1]
            nearby=any(adjacent((hy,hx),(yy,xx),min(10,max(3,ink.shape[0]*.5)) if kind=='handwritten_text' else 3)
                       for old,hy,hx in g if e['lo']-old['hi']<=1.5)
            if kind=='handwritten_text' and not nearby:
                # Pen lifts between letters: compare with the most recent glyph
                # envelope, not just the last pixel of its last stroke.
                recent=[(hy,hx) for old,hy,hx in g if e['lo']-old['hi']<=1.5]
                if recent:
                    gy,gx=map(np.concatenate,zip(*recent))
                    height=max(5,gy.max()-gy.min()+1)
                    nearby=(0<=xx.min()-gx.max()<=min(24,.9*height+3)
                            and yy.min()<=gy.max()+3 and yy.max()>=gy.min()-3)
            same=same_ink(np.uint8([g[-1][0]['bgr']]),e['bgr'])[0]
            together=nearby and same and e['lo']-g[-1][0]['hi']<=(1.5 if kind=='handwritten_text' else .7)
        else:together=False
        if together:groups[-1].append(hit)
        else:groups.append([hit])
    choices=[]
    required=.76 if kind in ('other','handwritten_text','bracket') else .52
    ink_size=ink.sum()
    for g in groups:
        first,last=g[0][0],g[-1][0]
        if last['hi']-first['lo']>10:continue
        observed=np.zeros_like(ink)
        for _,yy,xx in g:observed[yy,xx]=True
        if observed.sum()<8:continue
        # The final target is a subset of near & ink. Avoid two video seeks
        # when even perfect growth could not satisfy the existing size tests.
        near=cv2.dilate(observed.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        upper=(near & ink).sum()
        if upper<12 or upper<required*ink_size:continue
        before=get_crop(first['lo']-.25);after=get_crop(last['hi']+.20)
        delta=(dist(before,after)>46)&ink&(dist(after,ref)<50)
        target=delta&near
        if target.sum()<12 or target.sum()<.83*delta.sum():continue
        if (observed & target).sum()<.72*observed.sum():continue
        # Old marks can border a later ring/underline but should not make a
        # small fragment look like the whole target. Unstructured labels and
        # words need most of the semantic box's final ink to be accounted for.
        if target.sum()<required*ink_size or not shape_matches(target,kind):continue
        choices.append((g,target,target.sum()/ink_size))
    if audit is not None:audit['spatial_groups']=len(groups);audit['shape_candidates']=len(choices)
    if len(choices)==1:
        if audit is not None:audit['grouped_from_frames']=True
        return choices[0]
    return None


def first_group_trace(samples, final, mask, rect, shape):
    """Bound onset of growing ink, allowing a cursor to momentarily cover its tip."""
    from .forward_ink import dist
    if len(samples)<8:return None
    baseline=samples[0][1]
    visible=[mask & (dist(im,baseline)>48) & (dist(im,final)<53) for _,im in samples]
    counts=[int(m.sum()) for m in visible]
    # Not a pen origin if ink is already visible or if the first change is
    # an abrupt reveal. Require local growth and support in later frames.
    if max(counts[:3])>1:return None
    hits=[i for i,m in enumerate(visible) if counts[i]>=3]
    if not hits:return None
    i=hits[0]
    if i<3 or i+3>=len(samples) or counts[i]>min(40,.42*mask.sum()):return None
    first=visible[i]
    yy,xx=np.where(first)
    if max(np.ptp(xx),np.ptp(yy))>15 or cv2.connectedComponents(cv2.dilate(first.astype(np.uint8),np.ones((3,3),np.uint8)),8)[0]!=2:return None
    near=cv2.dilate(first.astype(np.uint8),np.ones((11,11),np.uint8))>0
    stable=[(cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&first).sum()>=.65*counts[i] for m in visible[i:]]
    if sum(stable)<.75*len(stable) or not all(stable[-2:]):return None
    # A pen cursor can look like the first dot. The upper bound must show
    # a persistent line, not just the dot moving into the future ink mask.
    extent=lambda m:max((np.ptp(v) for v in np.where(m)),default=0) if m.any() else 0
    grown=next((j for j in range(i+1,len(visible)-1)
                if all((m&near).sum()>=counts[i]+4 and m.sum()>=counts[i]+7
                       and extent(m)>=max(7,extent(first)+3) for m in visible[j:j+2])),None)
    if grown is None:return None
    last_empty=max(j for j in range(i) if counts[j]<=1)
    lo,hi=samples[last_empty][0],samples[grown][0]
    if samples[i][0]-lo>.12 or hi-lo>.5:return None
    yy,xx=np.where(first);p=np.argmin((xx-xx.mean())**2+(yy-yy.mean())**2)
    return dict(ink_onset_lo=lo,ink_onset_hi=hi,ink_origin_x=(rect[0]+xx[p]+.5)/shape[1],
                ink_origin_y=(rect[1]+yy[p]+.5)/shape[0])
