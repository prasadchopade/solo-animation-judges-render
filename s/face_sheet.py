import sys, os; sys.path.insert(0, os.getcwd())
import numpy as np, bpy, math
from jl import bl, sdf as S, mats as M
from d1 import frank, frank_head as FH, frank_body as FB
from s import hand_test_parts as HP
POSE = dict(smug=(-9, -2, 4), beam=(-4, 5, 8), outrage=(7, 3, -5), innocent=(5, 7, 10), sideeye=(-5, -3, -10), caught=(5, -4, 8), laugh=(-17, 5, -8), touched=(9, 8, 12), oh=(-5, -2, -4), think=(-8, -6, -14))
A = bl.args(e='smug', w=520, h=580, spp=64, name='face', detail=.8, fur=1.0)
bl.reset()
root, info = FB.build(FH.expr(A['e']), detail=A['detail'], fur=A['fur'], headrot=POSE[A['e']], pose='behind')
bl.world((.06, .055, .075), .6)
bl.light('AREA', (-3.4, -5.0, 5.0), (0, 0, 2.6), 640, bl.kelvin(4500), 1.4)
bl.light('AREA', (3.6, 2.6, 4.4), (0, 0, 2.5), 460, bl.kelvin(7200), 1.2)
bl.light('AREA', (-3.4, 2.8, 2.9), (0, 0, 2.5), 210, (1, .38, .22), 1.0)
bl.light('AREA', (2.8, -5, 1.6), (0, 0, 2.4), 60, (1, .78, .55), 2.5)
V, Q = HP.curtain(y=4.4)
bl.make_mesh('curtain', V, Q, M.velvet('v', S.srgb('#3a0d12'), S.srgb('#a32a2a')))
bl.camera((0, -11, 2.66), (0, 0, 2.62), 128, fstop=1.3, focus=(0, -.45, 2.8))
bl.render(f"out/{A['name']}", A['w'], A['h'], A['spp'])
