import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import cv2
import numpy as np
from board import Board
from gestures import classify, Stability
from main import App, X, Y, W, H

class Tests(unittest.TestCase):
    def test_history(self):
        b=Board(100,100); b.begin(); b.paint((10,10),(50,50),(0,0,0),5); b.end(); expected=b.ink.copy()
        b.undo(); self.assertFalse(b.ink.any()); b.redo(); np.testing.assert_array_equal(b.ink,expected)
        b.clear(); self.assertFalse(b.ink.any()); b.undo(); np.testing.assert_array_equal(b.ink,expected)
    def test_eraser(self):
        b=Board(100,100); b.begin(); b.paint((10,10),(50,50),(0,0,0),5); b.end(); b.begin(); b.paint((10,10),(50,50),(0,0,0),20,'Eraser'); b.end(); self.assertFalse(b.ink.any()); b.undo(); self.assertTrue(b.ink.any())
    def test_shapes(self):
        for shape in ['Line','Rectangle','Circle']:
            b=Board(100,100); b.paint((10,10),(70,70),(0,0,255),3,shape); self.assertTrue(b.ink[:,:,3].any())
    def test_export_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            b=Board(100,100); b.paint((10,10),(50,50),(0,0,0),5); b.save(Path(d)/'board.npz'); b.export(Path(d)/'canvas.png'); c=Board(100,100); c.load(Path(d)/'board.npz'); np.testing.assert_array_equal(b.ink,c.ink); self.assertEqual(cv2.imread(str(Path(d)/'canvas.png')).shape,(100,100,3))
    def test_gestures_rotation(self):
        for count,expected in enumerate(['Pause','Draw','Select','Erase','Palm']):
            p=np.zeros((21,3))
            for i,m in enumerate((5,9,13,17)):
                p[m:m+4]=[(i,0,0),(i,1,0),(i,2,0),(i,3,0)] if i<count else [(i,0,0),(i,1,0),(i+1,1,0),(i+1,0,0)]
            self.assertEqual(classify(p),expected); self.assertEqual(classify(p[:,[1,0,2]]),expected)
    def test_stability(self):
        s=Stability(); self.assertEqual(s.update('Erase',0),'Pause'); self.assertEqual(s.update('Erase',.13),'Erase'); self.assertEqual(s.update('Draw',.14),'Pause')
    def test_app_quick_erase(self):
        a=App(); a.color='Red'; a.paint((X+20,Y+20)); a.end(); self.assertTrue(a.board.ink.any()); a.paint((X+20,Y+20),True); a.end(); self.assertFalse(a.board.ink.any()); self.assertEqual(a.color,'Red'); self.assertEqual(a.tool,'Pen')
    def test_ui_and_clear_confirmation(self):
        a=App(); a.paint((X+20,Y+20)); a.end(); a.action('Clear'); self.assertTrue(a.board.ink.any()); self.assertEqual(a.render(None,None).shape,(H,W,3)); a.action('Confirm clear'); self.assertFalse(a.board.ink.any()); a.action('Mode'); self.assertEqual(a.mode,'Blackboard')
    def test_canvas_bounds(self):
        a=App(); a.paint((20,20)); a.end(); self.assertFalse(a.board.ink.any())

    def test_cursor_above_sidebar_and_modal(self):
        a=App(); a.pose='Select'; a.cursor=(35,140)
        with_cursor=a.render(None,None); a.cursor=None
        without=a.render(None,None)
        self.assertTrue(np.any(with_cursor[125:155,20:50]!=without[125:155,20:50]))
        a.confirm=True; a.cursor=(500,410)
        with_cursor=a.render(None,None); a.cursor=None
        without=a.render(None,None)
        self.assertTrue(np.any(with_cursor[395:425,485:515]!=without[395:425,485:515]))
    def test_dwell_and_single_activation(self):
        a=App(); a.render(None,None)
        frame=np.zeros((480,640,3),np.uint8)
        def point(x,y): return [SimpleNamespace(x=x/(W-1),y=y/(H-1),z=0) for _ in range(21)]
        def tick(x,y,t):
            a.smooth=None; a.gesture(point(x,y),frame,t)
        with patch('main.classify',return_value='Select'):
            tick(140,394,0); tick(140,394,.2); tick(140,394,.9)
            self.assertEqual(a.brush,5)
            tick(140,394,1.31); self.assertEqual(a.brush,7)
            tick(140,394,3); self.assertEqual(a.brush,7)
            tick(40,394,3.1); tick(40,394,4); self.assertEqual(a.brush,7)
            tick(40,394,4.3); self.assertEqual(a.brush,5)
            tick(140,394,4.4)
        with patch('main.classify',return_value='Pause'):
            tick(140,394,5.4)
        with patch('main.classify',return_value='Select'):
            tick(140,394,5.5); tick(140,394,5.7); tick(140,394,6.1)
            self.assertEqual(a.brush,5)
            tick(140,394,6.9); self.assertEqual(a.brush,7)

    def test_mouse_uses_logical_image_coordinates(self):
        a=App(); a.render(None,None)
        a.mouse(cv2.EVENT_LBUTTONDOWN,140,394,0,None)
        self.assertEqual(a.brush,7)
        a.mouse(cv2.EVENT_LBUTTONDOWN,X+20,Y+20,0,None)
        a.mouse(cv2.EVENT_LBUTTONUP,X+40,Y+40,0,None)
        self.assertTrue(a.board.ink.any())

    def test_resizable_window_and_native_frame(self):
        a=App()
        with patch('main.cv2.namedWindow') as named, patch('main.cv2.resizeWindow'), patch('main.cv2.setMouseCallback'), patch('main.cv2.imshow') as show, patch('main.cv2.waitKey',return_value=ord('q')), patch('main.cv2.destroyAllWindows'):
            a.run()
        named.assert_called_once_with('AirCanvas | Gesture whiteboard',cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)
        self.assertEqual(show.call_args.args[1].shape,(H,W,3))

    def test_welcome_palm_and_release(self):
        a=App(welcome=True); a.welcome_at=-10
        frame=np.zeros((480,640,3),np.uint8); points=[SimpleNamespace(x=.5,y=.5,z=0)]*21
        with patch('main.classify',return_value='Palm'):
            a.gesture(points,frame,1); a.gesture(points,frame,1.5); self.assertTrue(a.welcome)
            a.gesture(points,frame,1.81); self.assertFalse(a.welcome)
            a.gesture(points,frame,3); self.assertTrue(a.toolbar)
        with patch('main.classify',return_value='Pause'): a.gesture(points,frame,4)
        with patch('main.classify',return_value='Palm'):
            a.gesture(points,frame,5); a.gesture(points,frame,5.4); self.assertFalse(a.toolbar)
            a.gesture(points,frame,7); self.assertFalse(a.toolbar)
        with patch('main.classify',return_value='Pause'):
            a.gesture(points,frame,8); a.gesture(points,frame,8.3)
        with patch('main.classify',return_value='Palm'):
            a.gesture(points,frame,9); a.gesture(points,frame,9.4); self.assertTrue(a.toolbar)
    def test_sidebar_preview_and_ink(self):
        a=App(); a.paint((X+50,Y+50)); a.end(); ink=a.board.ink.copy()
        a.render(None,None); self.assertEqual(a.hit((20,140)),'Pen')
        a.action('Toolbar'); a.render(None,None)
        self.assertIsNone(a.hit((20,140))); self.assertEqual(a.hit((1100,650)),'Camera preview')
        self.assertGreater(a.viewport()[2],1060)
        self.assertEqual(a.hit((22,78)),'Toolbar'); np.testing.assert_array_equal(ink,a.board.ink)
        a.action('Toolbar'); np.testing.assert_array_equal(ink,a.board.ink)
    def test_welcome_mouse(self):
        a=App(welcome=True); a.welcome_at-=2; a.render(None,None)
        a.mouse(cv2.EVENT_LBUTTONDOWN,600,675,0,None); self.assertFalse(a.welcome)

if __name__=='__main__': unittest.main()
