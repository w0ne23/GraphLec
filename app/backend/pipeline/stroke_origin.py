"""Locate the earliest observable persistent ink, not a pen-tip or semantic alignment."""
import math

import cv2
import numpy as np


METHOD = "localized_stroke_growth_v2"
KINDS = {"arrow", "handwritten_text", "underline", "circle"}


def roi_for(box, shape):
    if not box:
        return None
    h,w = shape[:2]
    x,y = math.floor(w*box["x"]), math.floor(h*box["y"])
    r,b = math.ceil(w*(box["x"]+box["w"])), math.ceil(h*(box["y"]+box["h"]))
    return (x,y,r,b) if 0 <= x < r <= w and 0 <= y < b <= h else None


def distance(a,b):
    return cv2.absdiff(a,b).max(axis=2)


def matches_snapshot(base,target,snapshot,rect):
    # The annotation may have been interpreted on a later image: a small
    # earlier stroke inside its box is insufficient evidence for that label.
    x,y,r,b=rect
    roi=np.s_[y:b,x:r]
    blank,early,late=base[roi],target[roi],snapshot[roi]
    hsv=cv2.cvtColor(late,cv2.COLOR_BGR2HSV)
    ink=(distance(late,blank)>55)&((hsv[:,:,1]>65)|(hsv[:,:,2]<125))
    return ink.sum()>=20 and (ink & (distance(early,late)<45)).sum()>=.84*ink.sum()


def enters_from_existing_stroke(before,base,target,u,v):
    """A shaft clipped by the annotation box can extend into the surrounding image."""
    u,v=int(u),int(v)
    if u<14 or v<14 or u+14>=base.shape[1] or v+14>=base.shape[0]:
        return True
    roi=np.s_[v-14:v+15,u-14:u+15]
    old,blank,final=before[roi],base[roi],target[roi]
    mask=((distance(old,blank)>55)&(distance(old,final)<45)).astype(np.uint8)
    _,labels=cv2.connectedComponents(mask,8)
    for k in np.unique(labels[11:18,11:18]):
        if k:
            yy,xx=np.where(labels==k)
            if np.any((xx-14)**2+(yy-14)**2>8**2):
                return True
    return False


def plan(frames, times, rect, base, target):
    """Find the coarse transition, rejecting already-present strokes and unstable views."""
    x,y,r,b = rect
    crop = np.s_[y:b,x:r]
    blank, final = base[crop], target[crop]
    # Keep dark or saturated ink that differs from the printed slide. This also
    # works for a black pen without treating light JPEG halos as strokes.
    hsv=cv2.cvtColor(final,cv2.COLOR_BGR2HSV)
    mask=(distance(blank,final)>55) & ((hsv[:,:,1]>65)|(hsv[:,:,2]<125))
    for f in frames[-2:]:
        mask &= distance(f[crop],final)<45
    if mask.sum()<20:
        return None
    # If the future stroke is already visible, do not date a later addition as its origin.
    def visible(img):
        return mask & (distance(img,final)<45) & (distance(img,blank)>45)
    counts=np.array([visible(f[crop]).sum() for f in frames])
    if max(counts[:2])>2:
        return None
    hits=np.flatnonzero(counts>=4)
    if not len(hits):
        return None
    i=int(hits[0])
    if i<2 or i+2>=len(times) or min(counts[i:])<4:
        return None
    return (float(times[i-2]),float(times[i+2]),visible,int(mask.sum()))


def locate(samples, visible, total, rect, shape, *, previous_ink=None):
    """Require a compact first trace followed by persistent, progressive growth."""
    x,y,r,b=rect
    masks=[visible(img) for t,img in samples]
    counts=[int(m.sum()) for m in masks]
    hits=[i for i,v in enumerate(counts) if v>=3]
    if not hits:
        return None
    i=hits[0]
    if i<2 or i+2>=len(samples) or max(counts[:i])>2:
        return None
    lo,hi=samples[i-1][0],samples[i][0]
    if not 0 < hi-lo <= .10 or counts[i]>min(60,total*.45) or min(counts[i:])<3:
        return None
    n,labels,stats,_=cv2.connectedComponentsWithStats(masks[i].astype(np.uint8),8)
    if n<2:
        return None
    k=1+int(stats[1:,4].argmax())
    if stats[k,4]<3 or counts[i]-stats[k,4]>2 or max(stats[k,2:4])>25:
        return None
    first=labels==k
    if any((m & first).sum()<.65*stats[k,4] for m in masks[i+1:]):
        return None
    near=cv2.dilate(first.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
    if previous_ink is not None:
        # At a crossing, the old pen line hides the middle of the new stroke.
        bridge = (near & previous_ink).astype(np.uint8)
        near |= cv2.dilate(bridge, np.ones((9,9),np.uint8)).astype(bool)
    if not any((m & near).sum()>=stats[k,4]+4 and c>=counts[i]+5 for m,c in zip(masks[i+1:],counts[i+1:])):
        return None
    ys,xs=np.nonzero(first)
    j=np.argmin((ys-ys.mean())**2+(xs-xs.mean())**2)
    h,w=shape[:2]
    return dict(ink_onset_lo=lo,ink_onset_hi=hi,ink_onset_method=METHOD,
                ink_origin_x=(x+xs[j]+.5)/w,ink_origin_y=(y+ys[j]+.5)/h)


def read_crop_samples(cap,low,high,rect,shape):
    cap.set(cv2.CAP_PROP_POS_MSEC,1000*low)
    x,y,r,b=rect
    h,w=shape[:2]
    samples=[]
    while cap.grab():
        t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if t>high+.001:
            break
        if t<low-.001:
            continue
        ok,img=cap.retrieve()
        if not ok or (samples and t<=samples[-1][0]):
            return []
        crop=cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)[y:b,x:r].copy()
        samples.append((t,crop))
    return samples
