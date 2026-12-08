"""AirCanvas desktop whiteboard with optional MediaPipe hand tracking."""
import argparse
import time
import math
from pathlib import Path
import cv2
import numpy as np
from board import Board
from gestures import classify, Stability
from tracking import Tracker

W,H=1280,800
X,Y,BW,BH=202,66,1060,660
WINDOW='AirCanvas | Gesture whiteboard'
SELECT_DWELL = 1.1
BOARD_WIDTH = 1202
HELLO_DWELL = .8
PALETTE={'Black':(24,24,24),'White':(250,250,250),'Red':(65,65,230),'Blue':(235,110,45),'Green':(75,175,35),'Yellow':(35,200,245)}
SHAPES={'Line','Rectangle','Circle'}
LINKS=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]

class App:
    def __init__(self,tracker=None,welcome=False):
        self.board=Board(BOARD_WIDTH,BH); self.tracker=tracker
        self.welcome=welcome; self.welcome_at=time.monotonic(); self.hello_since=None; self.release_palm=False; self.palm_release_since=None
        self.mode='Whiteboard'; self.tool='Pen'; self.color='Black'; self.brush=5; self.eraser=24
        self.sensitivity=150; self.preview=True; self.skeleton=True; self.toolbar=True; self.settings=False
        self.stability=Stability(); self.palm_latched=False; self.hover=None; self.hover_since=0; self.hover_done=False
        self.start=None; self.last=None; self.stroke_tool=None; self.stroke_color=None; self.stroke_size=5
        self.mouse_down=False; self.mouse_until=0; self.smooth=None; self.cursor=None; self.pose='Pause'; self.hitboxes=[]
        self.confirm=False; self.running=True; self.message='Ready'; self.fps=0; self.hue=0
        self.out=Path(__file__).resolve().parent/'output'; self.out.mkdir(exist_ok=True)
    def end(self,commit=True):
        if self.start is not None and self.stroke_tool in SHAPES and commit:
            self.board.paint(self.start,self.last,self.stroke_color,self.stroke_size,self.stroke_tool)
        self.board.end(); self.start=self.last=self.stroke_tool=None
    def viewport(self):
        # Same logical board in both layouts, scaled uniformly to fit.
        return (X,Y,BW,round(BH*BW/BOARD_WIDTH)) if self.toolbar else (60,Y,BOARD_WIDTH,BH)
    def inside(self,p):
        x,y,w,h=self.viewport()
        return x<=p[0]<x+w and y<=p[1]<y+h and self.hit(p) is None
    def start_drawing(self):
        self.welcome=False; self.release_palm=True; self.palm_latched=True
        self.stability=Stability(); self.hover=None; self.cursor=None; self.message='Welcome! Ready to draw.'

    def paint(self,p,quick=False):
        if not self.inside(p) or self.confirm:
            self.end(False); return
        x,y,w,h=self.viewport(); q=(min(BOARD_WIDTH-1,int((p[0]-x)*BOARD_WIDTH/w)),min(BH-1,int((p[1]-y)*BH/h))); tool='Eraser' if quick else self.tool
        if self.stroke_tool!=tool: self.end(False)
        if self.start is None:
            self.board.begin(); self.start=self.last=q; self.stroke_tool=tool
            self.stroke_color=PALETTE.get(self.color,PALETTE['Black']); self.stroke_size=self.eraser if tool=='Eraser' else self.brush
        if tool not in SHAPES:
            if self.color=='Rainbow' and tool!='Eraser':
                self.hue=(self.hue+2)%180
                self.stroke_color=tuple(int(v) for v in cv2.cvtColor(np.uint8([[[self.hue,240,245]]]),cv2.COLOR_HSV2BGR)[0,0])
            self.board.paint(self.last,q,self.stroke_color,self.stroke_size,tool)
        self.last=q
    def action(self,a):
        self.end(); self.hover=None
        if self.welcome:
            if a=='Start drawing': self.start_drawing()
            return
        if self.confirm and a not in ('Confirm clear','Cancel'): return
        try:
            if a in PALETTE or a=='Rainbow': self.color=a; self.tool='Pen' if self.tool=='Eraser' else self.tool
            elif a in {'Pen','Eraser',*SHAPES}: self.tool=a
            elif a=='Mode':
                modes=['Whiteboard','Blackboard','Camera'] if self.tracker else ['Whiteboard','Blackboard']
                self.mode=modes[(modes.index(self.mode)+1)%len(modes)]
                if self.mode=='Whiteboard' and self.color=='White': self.color='Black'
                elif self.mode!='Whiteboard' and self.color=='Black': self.color='White'
            elif a=='Undo': self.board.undo()
            elif a=='Redo': self.board.redo()
            elif a=='Clear': self.confirm=True
            elif a=='Confirm clear': self.board.clear(); self.confirm=False
            elif a=='Cancel': self.confirm=False
            elif a=='Brush -': self.brush=max(1,self.brush-2)
            elif a=='Brush +': self.brush=min(40,self.brush+2)
            elif a=='Erase -': self.eraser=max(4,self.eraser-4)
            elif a=='Erase +': self.eraser=min(100,self.eraser+4)
            elif a=='Sensitivity': self.sensitivity={150:165,165:135,135:150}[self.sensitivity]
            elif a=='Preview': self.preview=not self.preview
            elif a=='Skeleton': self.skeleton=not self.skeleton
            elif a=='Toolbar': self.toolbar=not self.toolbar; self.settings=False; self.hitboxes=[]
            elif a=='Camera preview': return
            elif a=='Settings': self.settings=not self.settings; self.toolbar=True
            elif a=='Export':
                path=self.out/f'canvas-{time.strftime("%Y%m%d-%H%M%S")}-{time.time_ns()%1000000}.png'; self.board.export(path,self.mode!='Whiteboard'); self.message=f'Saved {path.name}'; return
            elif a=='Save board': self.board.save(self.out/'board.npz')
            elif a=='Load board': self.board.load(self.out/'board.npz')
            self.message=('Tools open' if self.toolbar else 'Tools hidden') if a=='Toolbar' else 'Switched to '+self.mode if a=='Mode' else a
        except (OSError,ValueError,KeyError) as e: self.message=str(e)[:100]
    def hit(self,p):
        for x,y,w,h,a in reversed(self.hitboxes):
            if x<=p[0]<x+w and y<=p[1]<y+h: return a
        return None
    def mouse(self,event,x,y,flags,param):
        # HighGUI maps mouse coordinates back to the original imshow image.
        # Keep all hitboxes and drawing coordinates in that same logical space.
        p=(int(x),int(y)); self.cursor=p
        if event==cv2.EVENT_LBUTTONDOWN:
            self.mouse_until=time.monotonic()+1; self.end(False)
            a=self.hit(p)
            if a: self.action(a); self.mouse_down=False
            elif self.inside(p) and not self.confirm and not self.welcome: self.mouse_down=True; self.paint(p)
        elif event==cv2.EVENT_MOUSEMOVE and self.mouse_down:
            self.mouse_until=time.monotonic()+1; self.paint(p)
        elif event==cv2.EVENT_LBUTTONUP and self.mouse_down:
            self.paint(p); self.end(); self.mouse_down=False; self.mouse_until=time.monotonic()+.5
    def gesture(self,landmarks,frame,now):
        if self.mouse_down or now<self.mouse_until: return
        if self.welcome:
            if now-self.welcome_at<1.0: return
            raw=classify([(l.x*frame.shape[1],l.y*frame.shape[0],l.z*frame.shape[1]) for l in landmarks],self.sensitivity) if landmarks and frame is not None else 'Pause'
            if raw=='Palm':
                if self.hello_since is None: self.hello_since=now
                if now-self.hello_since>=HELLO_DWELL: self.start_drawing()
            else: self.hello_since=None
            return
        if self.release_palm:
            if landmarks and frame is not None:
                raw=classify([(l.x*frame.shape[1],l.y*frame.shape[0],l.z*frame.shape[1]) for l in landmarks],self.sensitivity)
                if raw=='Palm': return
            self.release_palm=False; self.palm_latched=False; self.stability=Stability()

        if not landmarks or frame is None:
            self.end(False); self.smooth=None; self.cursor=None; self.pose='No hand'; self.stability.update('Pause',now); self.hover=None; return
        fh,fw=frame.shape[:2]
        raw=classify([(l.x*fw,l.y*fh,l.z*fw) for l in landmarks],self.sensitivity)
        self.pose=self.stability.update(raw,now)
        tip=landmarks[8]; p=np.array([np.clip(tip.x,0,1)*(W-1),np.clip(tip.y,0,1)*(H-1)])
        self.smooth=p if self.smooth is None else .45*p+.55*self.smooth
        p=tuple(self.smooth.astype(int)); self.cursor=p
        if raw=='Palm': self.palm_release_since=None
        elif self.palm_latched:
            if self.palm_release_since is None: self.palm_release_since=now
            if now-self.palm_release_since>=.22: self.palm_latched=False
        if self.pose=='Palm' and raw=='Palm' and not self.palm_latched and not self.confirm:
            self.action('Toolbar'); self.palm_latched=True; self.palm_release_since=None
        if self.pose in ('Draw','Erase') and not self.confirm:
            self.hover=None; self.paint(p,self.pose=='Erase')
        else:
            self.end(commit=raw in ('Select','Pause'))
            a=self.hit(p) if self.pose=='Select' and raw=='Select' else None
            if a!=self.hover: self.hover=a; self.hover_since=now; self.hover_done=False
            if a and not self.hover_done and now-self.hover_since>=SELECT_DWELL:
                self.action(a); self.hover=a; self.hover_done=True
    def text(self,img,s,x,y,scale=.48,color=(220,224,231),th=1):
        cv2.putText(img,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,th,cv2.LINE_AA)
    def button(self,img,x,y,w,h,label,action=None,active=False):
        action=action or label; self.hitboxes.append((x,y,w,h,action))
        fill=(91,68,43) if active else (42,39,36)
        cv2.rectangle(img,(x,y),(x+w-1,y+h-1),fill,-1)
        cv2.rectangle(img,(x,y),(x+w-1,y+h-1),(142,117,72) if active else (61,56,51),1)
        self.text(img,label,x+9,y+h//2+5,.45,(244,244,244) if active else (218,222,228))
        if self.hover==action:
            cv2.rectangle(img,(x,y),(x+w-1,y+h-1),(190,205,85),2)
            progress=min(1,(time.monotonic()-self.hover_since)/SELECT_DWELL)
            cv2.rectangle(img,(x,y+h-3),(x+min(w-1,int(w*progress)),y+h-1),(190,205,85),-1)
    def logo(self,img,x,y,r=18):
        cv2.circle(img,(x,y),r,(64,194,236),2,cv2.LINE_AA)
        pts=np.array([(x-r//2,y+r//3),(x,y-r//2),(x+r//2,y+r//3)],np.int32)
        cv2.polylines(img,[pts],False,(245,245,245),2,cv2.LINE_AA)
        cv2.circle(img,(x+r//2,y+r//3),3,(64,194,236),-1,cv2.LINE_AA)
    def welcome_screen(self,frame,landmarks):
        self.hitboxes=[]; img=np.full((H,W,3),(29,25,22),np.uint8)
        t=max(0,time.monotonic()-self.welcome_at)
        pulse=int(7*(1+math.sin(t*3)))
        cv2.circle(img,(640,190),75+pulse,(49,52,54),2,cv2.LINE_AA)
        self.logo(img,640,190,55)
        def center(text,y,scale,color=(235,235,235),th=1):
            width=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,th)[0][0]
            self.text(img,text,(W-width)//2,y,scale,color,th)
        center('Welcome to AirCanvas',310,1.45,th=2)
        center('Draw in the air. Create on the canvas.',355,.72,(170,184,195))
        if t<1.0:
            center('Getting your canvas ready...',450,.65,(170,184,195))
            return img
        center('Say HI using your hand to start',430,.9,(64,194,236),2)
        center('Raise an open palm and hold briefly',467,.55)
        progress=0 if self.hello_since is None else min(1,max(0,(time.monotonic()-self.hello_since)/.8))
        cv2.rectangle(img,(490,490),(790,499),(65,65,65),-1)
        if progress: cv2.rectangle(img,(490,490),(490+int(300*progress),499),(64,194,236),-1)
        if frame is not None:
            cam=cv2.resize(frame,(200,112)); img[520:632,540:740]=cam
        else: center('Camera unavailable? Use mouse mode.',570,.55)
        self.button(img,540,655,200,44,'Start drawing','Start drawing',True)
        center('Enter / click to start manually',731,.48,(155,165,175))
        return img
    def render(self,frame,landmarks):
        if self.welcome: return self.welcome_screen(frame,landmarks)
        img=np.full((H,W,3),(29,25,22),np.uint8); self.hitboxes=[]
        self.logo(img,30,29,16)
        self.text(img,'AirCanvas',53,28,.72,(245,245,245),2)
        self.text(img,'GESTURE WHITEBOARD',53,47,.31,(145,158,170))
        self.button(img,202,12,146,36,self.mode+' >','Mode',True)
        for i,(label,act) in enumerate([('Undo','Undo'),('Redo','Redo'),('Clear','Clear'),('Export PNG','Export'),('Save','Save board'),('Load','Load board')]):
            self.button(img,360+i*91,12,84,36,label,act)
        self.text(img,f'{self.fps:.0f} FPS',932,25,.45,(125,215,165))
        self.text(img,self.pose,932,44,.4,(180,190,200))
        self.button(img,1092,12,170,36,'Settings' if not self.settings else 'Back to tools','Settings',self.settings)
        self.button(img,14,66,174 if self.toolbar else 38,30,'Hide tools' if self.toolbar else '>>','Toolbar')
        if self.toolbar and not self.settings:
            self.text(img,'DRAWING TOOLS',15,116,.34,(150,164,178))
            for i,a in enumerate(['Pen','Eraser','Line','Rectangle','Circle']):
                self.button(img,14+(i%2)*89,126+(i//2)*34,85,29,a,active=self.tool==a)
            self.text(img,'COLOUR',15,246,.34,(150,164,178))
            for i,(name,col) in enumerate(PALETTE.items()):
                xx=14+(i%3)*59; yy=256+(i//3)*32
                self.button(img,xx,yy,54,27,'',name,active=self.color==name)
                cv2.circle(img,(xx+27,yy+13),8,col,-1,cv2.LINE_AA)
                cv2.circle(img,(xx+27,yy+13),9,(150,150,150),1,cv2.LINE_AA)
            self.button(img,14,322,174,28,'Rainbow colour','Rainbow',self.color=='Rainbow')
            self.text(img,f'Brush  {self.brush} px',15,372,.43)
            self.button(img,14,380,85,28,'-','Brush -'); self.button(img,103,380,85,28,'+','Brush +')
            self.text(img,f'Eraser  {self.eraser} px',15,429,.43)
            self.button(img,14,437,85,28,'-','Erase -'); self.button(img,103,437,85,28,'+','Erase +')
        elif self.toolbar:
            self.text(img,'TRACKING SETTINGS',15,117,.34,(150,164,178))
            self.button(img,14,130,174,32,'Sensitivity: '+{135:'High',150:'Normal',165:'Low'}[self.sensitivity],'Sensitivity')
            self.button(img,14,170,174,32,'Camera: '+('On' if self.preview else 'Off'),'Preview',self.preview)
            self.button(img,14,210,174,32,'Landmarks: '+('On' if self.skeleton else 'Off'),'Skeleton',self.skeleton)
        if self.toolbar:
            self.text(img,'GESTURES',15,492,.34,(150,164,178))
            for i,label in enumerate(['1 finger   Draw','2 fingers  Select','3 fingers  Erase','Fist          Pause','Palm        Tools']):
                self.text(img,label,15,511+i*19,.39)
        vx,vy,vw,vh=self.viewport()
        bg=cv2.resize(frame,(W,H))[vy:vy+vh,vx:vx+vw].copy() if self.mode=='Camera' and frame is not None else np.full((BH,BOARD_WIDTH,3),20 if self.mode=='Blackboard' else 255,np.uint8)
        if bg.shape[:2]!=(BH,BOARD_WIDTH): bg=cv2.resize(bg,(BOARD_WIDTH,BH))
        if self.mode=='Camera' and landmarks and self.skeleton:
            pts=[(int((l.x*W-vx)*BOARD_WIDTH/vw),int((l.y*H-vy)*BH/vh)) for l in landmarks]
            for a,b in LINKS: cv2.line(bg,pts[a],pts[b],(90,220,160),2)
        layer=None
        if self.stroke_tool in SHAPES and self.start is not None:
            layer=self.board.ink.copy(); self.board.paint(self.start,self.last,self.stroke_color,self.stroke_size,self.stroke_tool,target=layer)
        img[vy:vy+vh,vx:vx+vw]=cv2.resize(self.board.render(bg,layer),(vw,vh),interpolation=cv2.INTER_AREA)
        if self.preview:
            cx,cy=(14,628) if self.toolbar else (1080,620)
            self.hitboxes.append((cx,cy,174,98,'Camera preview'))
            cv2.rectangle(img,(cx-2,cy-2),(cx+175,cy+99),(110,115,120),-1)
            if frame is not None:
                cam=cv2.resize(frame,(174,98))
                if landmarks and self.skeleton:
                    pts=[(int(l.x*174),int(l.y*98)) for l in landmarks]
                    for a,b in LINKS: cv2.line(cam,pts[a],pts[b],(90,220,160),1,cv2.LINE_AA)
                img[cy:cy+98,cx:cx+174]=cam
            else:
                img[cy:cy+98,cx:cx+174]=(42,39,36); self.text(img,'No camera',cx+15,cy+52,.43)

        self.text(img,'P Pen   E Eraser   Z Undo   Y Redo   M Mode   C Clear   S Export   Q Exit',18,750,.48)
        self.text(img,self.message,18,780,.48,(130,220,170))
        if self.confirm:
            self.hitboxes=[]; overlay=img.copy(); cv2.rectangle(overlay,(0,0),(W,H),(0,0,0),-1); img=cv2.addWeighted(img,.4,overlay,.6,0)
            cv2.rectangle(img,(420,310),(860,475),(48,42,36),-1); self.text(img,'Clear the entire board?',455,355,.75); self.button(img,455,390,170,48,'Confirm clear'); self.button(img,640,390,170,48,'Cancel')
        # Draw the pointer last, above the toolbar, preview and modal.
        if self.cursor is not None:
            p=self.cursor
            selecting=self.pose=='Select' or not self.inside(p) or self.confirm
            erasing=self.pose=='Erase' or self.tool=='Eraser'
            radius=9 if selecting else max(5,self.eraser//2 if erasing else self.brush//2)
            cv2.circle(img,p,radius+2,(15,15,15),3,cv2.LINE_AA)
            cv2.circle(img,p,radius,(255,255,255),3,cv2.LINE_AA)
            cv2.circle(img,p,radius,(70,220,255) if selecting else (80,155,225),1,cv2.LINE_AA)
            if selecting:
                cv2.circle(img,p,2,(70,220,255),-1,cv2.LINE_AA)
                if self.hover is not None:
                    progress=1 if self.hover_done else max(0,min(1,(time.monotonic()-self.hover_since)/SELECT_DWELL))
                    cv2.ellipse(img,p,(radius+5,radius+5),-90,0,360*progress,(70,220,255),2,cv2.LINE_AA)
        return img
    def run(self):
        # Let HighGUI scale the complete frame to its resizable client area.
        # FREERATIO fills the window, including when maximized on widescreen monitors.
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
        initial_w, initial_h = W, H
        try:
            import tkinter as tk
            root=tk.Tk(); root.withdraw()
            scale=max(.25,min(1.0,(root.winfo_screenwidth()-40)/W,(root.winfo_screenheight()-110)/H))
            initial_w, initial_h = int(W*scale), int(H*scale)
            root.destroy()
        except Exception: pass
        cv2.resizeWindow(WINDOW, initial_w, initial_h)
        cv2.setMouseCallback(WINDOW,self.mouse)
        previous=time.monotonic()
        keys={'p':'Pen','e':'Eraser','z':'Undo','y':'Redo','m':'Mode','c':'Clear','s':'Export','b':'Save board','l':'Load board','r':'Rainbow','+':'Brush +','=':'Brush +','-':'Brush -','v':'Preview','h':'Skeleton','t':'Toolbar','g':'Settings'}
        try:
            while self.running:
                frame,landmarks=self.tracker.read() if self.tracker else (None,None)
                now=time.monotonic(); self.fps=.9*self.fps+.1/max(.001,now-previous); previous=now
                if self.tracker: self.gesture(landmarks,frame,now)
                image=self.render(frame,landmarks)
                cv2.imshow(WINDOW,image); k=cv2.waitKey(1)&255
                if k in (27,ord('q')):
                    if self.confirm: self.action('Cancel')
                    else: break
                elif self.welcome:
                    if k in (10,13,32): self.start_drawing()
                elif k==9: self.action('Toolbar')
                elif chr(k) in keys: self.action(keys[chr(k)])
                elif chr(k) in '123456': self.action(list(PALETTE)[int(chr(k))-1])
                if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1: break
        finally:
            if self.tracker: self.tracker.close()
            cv2.destroyAllWindows()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--camera',type=int,default=0); parser.add_argument('--no-camera',action='store_true'); args=parser.parse_args()
    tracker=None
    if not args.no_camera:
        try: tracker=Tracker(args.camera)
        except Exception as e: print(f'Hand tracking unavailable: {e}. Starting mouse-only mode.')
    App(tracker,welcome=True).run()

if __name__=='__main__': main()
