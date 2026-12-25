"""Pinch to draw, or type a name. Esc exits, Space clears."""
from math import sin, cos, exp, hypot
import time
from concurrent.futures import ThreadPoolExecutor
import random
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from cats_cradle.jutsu_models.mp_palmdet import MPPalmDet
from cats_cradle.jutsu_models.mp_handpose import MPHandPose

MODELS = Path(__file__).resolve().parent / 'cats_cradle' / 'jutsu_models'
TITLE = 'Firefly Ink'
HOLD, FADE = 4.0, 1.6
AA = cv.LINE_AA


def butterfly(canvas, pos, t, flying, tilt):
    spread = .25 + .75 * (.5 + .5*cos(t*(24 if flying else 6)))
    spread = spread if flying else .55 + .45*spread
    c, s = cos(tilt), sin(tilt)
    def pt(x, y):
        return int(pos[0]+x*c-y*s), int(pos[1]+x*s+y*c)

    for side in (-1, 1):
        def wing(x, y):
            return pt(x*side*spread, y-18-abs(x)*.24*(1-spread))
        for outline, edge, center in [
            ([(0,0),(15,0),(28,4),(30,12),(25,19),(20,22),(19,28),(15,21),(9,19),(4,12)], (244,75,170),(205,151,255)),
            ([(0,0),(5,-12),(17,-22),(32,-29),(41,-30),(40,-20),(34,-6),(26,1),(10,5)], (255,132,55),(242,255,108))]:
            poly = np.int32([wing(x,y) for x,y in outline])
            cv.fillPoly(canvas,[poly],edge,AA)
            inner = np.int32([wing(.80*x,.80*y) for x,y in outline])
            cv.fillPoly(canvas,[inner],center,AA)
            cv.polylines(canvas,[poly],True,(255,222,193),1,AA)
        for x,y in [(34,-21),(31,-13),(27,-6),(22,14),(16,16)]:
            cv.line(canvas,wing(0,0),wing(x,y),(174,91,84),1,AA)
            cv.circle(canvas,wing(x,y),2,(255,253,238),-1,AA)
        cv.line(canvas,pt(0,-26),pt(side*6,-35),(254,212,255),1,AA)
    cv.line(canvas,pt(0,-26),pt(0,-4),(117,67,88),5,AA)
    cv.line(canvas,pt(0,-25),pt(0,-6),(202,248,255),2,AA)


class Reveal:
    def __init__(self, text, w, h, start, now):
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype('segoesc.ttf',100)
        size = int(min(h*.25,100*w*.8/font.getlength(text)))
        font = ImageFont.truetype('segoesc.ttf',max(10,size))
        x = (w-font.getlength(text))*.5
        y = int(h*.56)
        self.mask = np.zeros((h,w), np.uint8)
        self.path = [tuple(start)]
        self.draw = [False]
        for letter in text:
            img = Image.new('L',(w,h))
            ImageDraw.Draw(img).text((x,y),letter,font=font,anchor='ls',fill=255)
            raw = np.asarray(img)
            self.mask = cv.max(self.mask,raw)
            glyph = np.zeros_like(raw)
            left,top,width,height = cv.boundingRect(raw)
            if width and height:
                roi = raw[top:top+height,left:left+width]
                thin = cv.ximgproc.thinning(np.pad(np.uint8(roi>90)*255,1))
                glyph[top:top+height,left:left+width] = thin[1:-1,1:-1]
            pixels = set(map(tuple,cv.findNonZero(glyph).reshape(-1,2).tolist())) if glyph.any() else set()
            px,py = self.path[-1]
            while pixels:
                neighbors = [(px+i,py+j) for i,j in ((1,0),(0,-1),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)) if (px+i,py+j) in pixels]
                if neighbors:
                    q = neighbors[0]
                else:
                    q = min(pixels,key=lambda z:(z[0]-px)**2+(z[1]-py)**2)
                    steps = int(hypot(q[0]-px,q[1]-py)*.45)
                    for i in range(1,steps+1):
                        u = i/(steps+1)
                        self.path.append((px+(q[0]-px)*u,py+(q[1]-py)*u-18*sin(u*3.14159)))
                        self.draw.append(False)
                pixels.remove(q)
                self.path.append(q)
                self.draw.append(True)
                px,py = q
            x += font.getlength(letter)
        self.index = 0
        self.start = now
        self.duration = min(9,max(2.3,len(self.path)/470))
        self.radius = max(1,round(size*.021))
        self.full = self.mask.copy()
        self.mask.fill(0)
        self.sparks = None

    def paint(self,layer,t):
        age = t-self.start
        end = min(len(self.path),1+int(age/self.duration*len(self.path)))
        for i in range(self.index,end):
            if self.draw[i]:
                cv.circle(self.mask,self.path[i],self.radius,255,-1,AA)
        self.index = end
        elapsed = age-self.duration
        if elapsed >= 0:
            self.mask = self.full
        alpha = max(0,min(1,1-(elapsed-5)*1.6))
        if alpha:
            layer[:] = cv.merge([self.mask,cv.convertScaleAbs(self.mask,alpha=.81),self.mask])
            if alpha<1:
                cv.convertScaleAbs(layer,layer,alpha=alpha)
        if elapsed>=5:
            if self.sparks is None:
                rng = np.random.default_rng()
                dots = np.argwhere(self.mask>100)
                if not len(dots):
                    return None
                self.sparks = (dots[rng.integers(len(dots),size=1100)],
                               rng.uniform(-1,1,(1100,3)))
            dots,vel = self.sparks
            a = elapsed-5
            yy = (dots[:,0]-a*(85+65*vel[:,0])).astype(int)
            xx = (dots[:,1]+a*vel[:,1]*95+10*np.sin(a*6)*vel[:,2]).astype(int)
            ok = (xx>=0)&(xx<layer.shape[1])&(yy>=0)&(yy<layer.shape[0])
            brightness = np.clip((2-a)*(.7+.3*np.sin(vel[:,2]*8+a*12)),0,1)
            layer[yy[ok],xx[ok]] = brightness[ok,None]*[255,206,255]
        if elapsed<0:
            return np.array(self.path[end-1],float)
        return None



class Scene:
    def __init__(self, w, h):
        self.w,self.h = w,h
        self.ink = np.zeros((h,w,3),np.uint8)
        self.name = ''
        self.reveal = None
        self.last = self.seen = -100
        self.tip = self.pen = None
        self.cursor = None
        self.first_touch = None
        self.sample_time = -100
        self.wait_open = False
        self.manual = self.mouse_down = False
        self.pinches = 0
        self.pos = np.array([w*.5,h*.3])
        self.dust = []
        self.flight = 0
        self.prev = time.monotonic()

    def clear(self):
        self.last = -100
        self.ink.fill(0)
        self.name = ''
        self.reveal = None
        self.pen = None
        self.manual = False
        self.pinches = 0

    def stroke(self, pos, t, limit):
        q = tuple(np.rint(pos).astype(int))
        start = self.pen
        if start is None or hypot(q[0]-start[0],q[1]-start[1]) > limit:
            start = q
        cv.line(self.ink,start,q,(242,161,255),5,AA)
        cv.line(self.ink,start,q,(255,253,255),2,AA)
        self.pen,self.last = q,t
        self.flight = t+.55

    def mouse(self,event,x,y,flags,param):
        if self.reveal or self.name:
            return
        if event == cv.EVENT_LBUTTONDOWN:
            self.pen = None
            self.manual = False
            self.mouse_down = True
        if self.mouse_down:
            self.stroke((x,y),time.monotonic(),self.w)
            if event == cv.EVENT_LBUTTONUP:
                self.mouse_down = False
                self.pen = None

    def key(self,k,t):
        if k == 9:
            self.manual = not self.manual
            self.wait_open = not self.manual
            self.pen = None
            self.pinches = 0
        elif k in (10,13) and self.name.strip():
            text = self.name.strip()
            self.clear()
            self.reveal = Reveal(text,self.w,self.h,self.pos,t)
        elif k == 32 and not self.name:
            self.clear()
        elif k in (8,127):
            self.name = self.name[:-1]
        elif 32 <= k <= 126:
            if not self.name:
                self.clear()
                self.last = -100
                self.mouse_down = False
            self.name = (self.name+chr(k))[:28]

    def render(self,frame,points,t,sample_time=None):
        dt = max(.001,min(.12,t-self.prev))
        self.prev = t
        if t-self.last >= HOLD+FADE and self.last != -100:
            self.clear()
            self.last = -100
        if self.reveal and t-self.reveal.start >= self.reveal.duration+7:
            self.reveal = None
        if self.name or self.reveal:
            points = None
        sample_time = t if sample_time is None else sample_time
        if points is not None and not self.mouse_down and sample_time > self.sample_time:
            interval = sample_time-self.sample_time
            self.sample_time = sample_time
            p = points[8]
            scale = max(20,np.linalg.norm(points[0]-points[9]),np.linalg.norm(points[5]-points[17]))
            distance = np.linalg.norm(p-points[4])/scale
            if self.tip is None or interval>.14 or t-self.seen>.14:
                self.tip = p.copy()
                self.pen = None
                self.cursor = None
                self.pinches = 0
            jump = np.linalg.norm(p-self.tip)
            self.tip = self.tip*.35+p*.65
            self.seen = t
            if distance > .46:
                self.wait_open = False
            target_tip = p if self.manual else (p+points[4])*.5
            if not self.wait_open and distance < (.42 if self.pinches >= 2 else .30):
                if self.pinches == 0:
                    self.first_touch = target_tip.copy()
                self.pinches += 1
            else:
                self.pinches = 0
            if self.manual or self.pinches >= 2:
                limit = min(scale*.78,self.w*.115)
                if self.pen is None:
                    self.cursor = target_tip.copy() if self.manual else self.first_touch.copy()
                    if np.linalg.norm(target_tip-self.cursor) > limit:
                        self.cursor = target_tip.copy()
                    self.stroke(self.cursor,t,limit)
                delta_tip = target_tip-self.cursor
                travel = np.linalg.norm(delta_tip)
                if travel > limit:
                    self.pen = None
                    self.pinches = 0
                    self.cursor = target_tip.copy()
                elif travel > 1.2:
                    speed = travel/max(.016,interval)
                    gain = 1-exp(-min(interval,.08)*(7+min(85,speed*.14)))
                    self.cursor = self.cursor+gain*delta_tip
                if self.pen is not None:
                    self.stroke(self.cursor,t,limit)
                self.tip = self.cursor.copy()
            else:
                self.pen = None
                if jump > scale*.38:
                    self.flight = t+1.2
        elif not self.mouse_down and t-self.seen > .14:
            self.pen = None
            self.pinches = 0
        flying = t-self.seen>.25 or t<self.flight
        if t-self.seen>.25:
            target = np.array([self.w*(.5+.32*sin(t*.92)),self.h*(.36+.19*sin(t*1.84))])
        elif flying:
            target = self.tip+np.array([88*cos(3*t),-72+32*sin(4*t)])
        else:
            target = self.tip
        if self.reveal:
            target[1] = self.h*(.18+.045*sin(4*t))
        target = np.clip(target,[42,54],[self.w-42,self.h-15])
        delta = target-self.pos
        self.pos += delta*(1-exp(-dt*(6 if flying else 28)))
        layer = cv.convertScaleAbs(self.ink,alpha=np.clip((HOLD+FADE-t+self.last)/FADE,0,1))
        if self.reveal:
            cursor = self.reveal.paint(layer,t)
            if cursor is not None:
                self.pos = cursor
                delta = np.zeros(2)
                flying = True
        if self.name:
            cv.putText(layer,self.name,(18,55),0,min(.85,self.w/620),(255,222,255),2,AA)
        if self.tip is not None and t-self.seen<.2:
            cv.circle(layer,tuple(np.int32(self.tip)),7,(143,255,255) if self.pen else (255,225,154),2,AA)
        for _ in range(3 if flying else 1):
            self.dust.append((*self.pos,random.uniform(-48,48),random.uniform(-15,48),t))
        self.dust = [d for d in self.dust if t-d[4]<1]
        for x,y,vx,vy,born in self.dust:
            a=t-born
            cv.circle(layer,(int(x+vx*a),int(y+vy*a+25*a*a)),2 if a<.3 else 1,
                      (150*(1-a),225*(1-a),255*(1-a)),-1,AA)
        butterfly(layer,self.pos,t,flying,float(np.clip(delta[0]*.004,-.45,.45)))
        glow = cv.GaussianBlur(cv.resize(layer,None,fx=.25,fy=.25,interpolation=cv.INTER_AREA),(7,7),0)
        out = cv.addWeighted(frame,.72,cv.resize(glow,(self.w,self.h)),1.25,0)
        cv.add(out,layer,out)
        if self.pen is not None:
            cv.putText(out,'INK ON',(16,30),0,.65,(125,255,210),2,AA)
        cv.putText(out,'Type name + Enter   |   Tab: pen   |   Space: clear   |   Esc: exit',
                   (15,self.h-17),0,.48,(245,245,245),1,AA)
        return out


def track(frame, palms, pose):
    for palm in palms.infer(frame)[:2]:
        hand = pose.infer(frame,palm)
        if hand is not None:
            return hand[4:67].reshape(21,3)[:,:2].copy()
    return None


def main():
    cv.setNumThreads(3)
    palms = MPPalmDet(str(MODELS/'palm_detection_mediapipe_2023feb.onnx'))
    pose = MPHandPose(str(MODELS/'handpose_estimation_mediapipe_2023feb.onnx'),confThreshold=.55)
    cap = cv.VideoCapture(0,cv.CAP_DSHOW if sys.platform=='win32' else cv.CAP_ANY)
    if not cap.isOpened():
        cap.release()
        cap = cv.VideoCapture(0)
    scene = None
    worker = ThreadPoolExecutor(max_workers=2)
    pending = pts = None
    received = started = time.monotonic()
    count = 0
    fps = None
    try:
        cap.set(cv.CAP_PROP_FOURCC,cv.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv.CAP_PROP_FRAME_WIDTH,960)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT,540)
        cap.set(cv.CAP_PROP_FPS,30)
        read = worker.submit(cap.read)
        deadline = time.monotonic()
        while True:
            fresh = scene is None or read.done()
            if fresh:
                ok, raw = read.result()
                if not ok:
                    raise SystemExit('Camera unavailable')
                frame = cv.flip(raw,1)
                read = worker.submit(cap.read)
            if scene is None:
                started = deadline = time.monotonic()
                scene = Scene(frame.shape[1],frame.shape[0])
                cv.namedWindow(TITLE,cv.WINDOW_AUTOSIZE)
                cv.setMouseCallback(TITLE,scene.mouse)
                print("Preview:",scene.w,scene.h,flush=True)
            now = time.monotonic()
            if pending is not None and pending.done():
                pts = pending.result()
                received = submitted
                pending = None
            if fresh and pending is None and not scene.reveal and not scene.name:
                submitted = now
                pending = worker.submit(track,frame,palms,pose)
            out = scene.render(frame,pts if now-received < .16 else None,now,received)
            count += 1
            if now-started >= 2:
                fps = count/(now-started)
                print(f"{fps:.1f} FPS",flush=True)
                count,started = 0,now
            if fps:
                cv.putText(out,f"{fps:.0f} FPS",(scene.w-90,27),0,.52,(220,225,225),1,AA)
            cv.imshow(TITLE,out)
            k = cv.pollKey() if sys.platform=='win32' else cv.waitKey(1)
            if k==27 or cv.getWindowProperty(TITLE,cv.WND_PROP_VISIBLE)<1:
                break
            scene.key(k,time.monotonic())
            deadline = max(deadline+1/30,time.monotonic())
            time.sleep(max(0,deadline-time.monotonic()))
    finally:
        worker.shutdown()
        cap.release()
        cv.destroyAllWindows()


if __name__=='__main__':
    main()

