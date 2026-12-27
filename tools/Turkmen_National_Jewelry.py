"""Turkmen National Jewelry: 15 artistic reconstructions (not museum replicas).
Design units mm; +Y up, +Z front.
Blender:  blender -b -P Turkmen_National_Jewelry.py      (.blend, STL, GLB, Cycles renders)
Python:   python Turkmen_National_Jewelry.py             (STL, GLB, preview renders; needs numpy, Pillow)
STL is in mm, GLB and .blend in metres."""
import os, sys, json, math, struct
from math import sin, cos, pi, hypot
import numpy as np
try:
    import bpy
except ImportError:
    bpy = None

ROOT = os.path.dirname(os.path.abspath(__file__))
# name: (colour, metallic, roughness)
MATS = {"silver": ((.78, .77, .74), 1, .22), "aged": ((.42, .40, .37), 1, .42),
        "dark": ((.045, .04, .035), .8, .6), "gold": ((.83, .60, .22), 1, .28),
        "carnelian": ((.42, .035, .012), 0, .08), "turquoise": ((.03, .36, .36), 0, .3),
        "leather": ((.07, .025, .014), 0, .75)}
PARTS = []

# ---------------- mesh primitives ----------------
def add(group, mat, v, f):
    v = np.asarray(v, float)
    tri = [(q[0], q[i], q[i+1]) for q in f for i in range(1, len(q)-1)]
    t = v[np.array(tri)]
    if np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        f = [q[::-1] for q in f]
    PARTS.append((group, mat, v, [list(q) for q in f]))

def area(p):
    return sum(p[i-1][0]*p[i][1]-p[i][0]*p[i-1][1] for i in range(len(p)))/2

def ears(p):
    idx, out = list(range(len(p))), []
    def cr(a, b, c):
        return (p[b][0]-p[a][0])*(p[c][1]-p[a][1])-(p[b][1]-p[a][1])*(p[c][0]-p[a][0])
    while len(idx) > 3:
        for k in range(len(idx)):
            a, b, c = idx[k-1], idx[k], idx[(k+1) % len(idx)]
            if abs(cr(a, b, c)) <= 1e-7:      # collinear: emit sliver-free skip
                out.append((a, b, c)); idx.pop(k); break
            if cr(a, b, c) < 0:
                continue
            if any(cr(a, b, q) >= -1e-9 and cr(b, c, q) >= -1e-9 and cr(c, a, q) >= -1e-9
                   for q in idx if q not in (a, b, c)):
                continue
            out.append((a, b, c)); idx.pop(k); break
        else:
            raise ValueError("outline cannot be triangulated")
    return out + [tuple(idx)]

def inset(p, d):
    out, n = [], len(p)
    for i in range(n):
        e = []
        for a, b in ((p[i-1], p[i]), (p[i], p[(i+1) % n])):
            l = hypot(b[0]-a[0], b[1]-a[1]); e.append((-(b[1]-a[1])/l, (b[0]-a[0])/l))
        mx, my = e[0][0]+e[1][0], e[0][1]+e[1][1]
        k = d/max(.35, 1+e[0][0]*e[1][0]+e[0][1]*e[1][1])
        out.append((p[i][0]+mx*k, p[i][1]+my*k))
    return out

def plate(out, z, th, mat="silver", bev=.6, group="Plate"):
    """Bevelled extrusion of a 2D outline."""
    out = list(out) if area(out) > 0 else list(out)[::-1]
    n, bev = len(out), min(bev, th*.4)
    inner = inset(out, bev)
    rings = [(inner, z), (out, z+bev), (out, z+th-bev), (inner, z+th)]
    v = [(x, y, h) for r, h in rings for x, y in r]
    f = [(r*n+i, r*n+(i+1) % n, (r+1)*n+(i+1) % n, (r+1)*n+i) for r in range(3) for i in range(n)]
    tri = ears(inner)
    f += [(c, b, a) for a, b, c in tri] + [(3*n+a, 3*n+b, 3*n+c) for a, b, c in tri]
    add(group, mat, v, f)

def tube(path, r, mat="silver", closed=False, sides=8, group="Wire"):
    p = np.asarray(path, float); n = len(p)
    rad = np.broadcast_to(r, n)
    tan = np.array([p[(i+1) % n]-p[i-1] if closed or 0 < i < n-1 else
                    (p[1]-p[0] if i == 0 else p[-1]-p[-2]) for i in range(n)])
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    w = np.array((0., 0, 1))
    u = np.cross(tan[0], (0, 0, 1) if abs(tan[0][2]) < .9 else (1, 0, 0))
    v = []
    for i in range(n):
        q = u - tan[i]*np.dot(u, tan[i])
        if np.linalg.norm(q) < 1e-3: q = np.cross(w, tan[i])
        u = q/np.linalg.norm(q)
        w = np.cross(tan[i], u)
        v += [p[i]+rad[i]*(cos(a)*u+sin(a)*w) for a in np.arange(sides)*2*pi/sides]
    m = n if closed else n-1
    f = [(i*sides+j, i*sides+(j+1) % sides, ((i+1) % n)*sides+(j+1) % sides, ((i+1) % n)*sides+j)
         for i in range(m) for j in range(sides)]
    if not closed:
        f += [tuple(range(sides))[::-1], tuple(range((n-1)*sides, n*sides))]
    add(group, mat, v, f)

def arc(cx, cy, rx, ry, a0=0, a1=2*pi, n=48, z=0):
    full = abs(a1-a0-2*pi) < 1e-6
    return [(cx+rx*cos(a), cy+ry*sin(a), z) for a in np.linspace(a0, a1, n, endpoint=not full)]

def ellipsoid(c, rx, ry, rz, mat="silver", n=16, m=8, group="Beads"):
    v = [(c[0], c[1], c[2]-rz)]
    for i in range(1, m):
        t = -pi/2+pi*i/m
        v += [(c[0]+rx*cos(t)*cos(a), c[1]+ry*cos(t)*sin(a), c[2]+rz*sin(t))
              for a in np.arange(n)*2*pi/n]
    v.append((c[0], c[1], c[2]+rz)); top = len(v)-1
    g = lambda i, j: 1+(i-1)*n+j % n
    f = [(0, g(1, j+1), g(1, j)) for j in range(n)]
    f += [(g(i, j), g(i, j+1), g(i+1, j+1), g(i+1, j)) for i in range(1, m-1) for j in range(n)]
    f += [(top, g(m-1, j), g(m-1, j+1)) for j in range(n)]
    add(group, mat, v, f)

def lathe(prof, c=(0, 0, 0), mat="silver", n=32, group="Turned"):
    """Revolve a closed (radius, y) loop with radius > 0 about the Y axis."""
    k = len(prof)
    v = [(c[0]+r*cos(a), c[1]+y, c[2]+r*sin(a)) for a in np.arange(n)*2*pi/n for r, y in prof]
    f = [(i*k+j, i*k+(j+1) % k, ((i+1) % n)*k+(j+1) % k, ((i+1) % n)*k+j)
         for i in range(n) for j in range(k)]
    add(group, mat, v, f)

# ---------------- ornament vocabulary ----------------
def beads(pts, r, mat="silver"):
    for p in pts:
        ellipsoid(p, r, r, r, mat, 8, 6, "Granulation")

def along(out, step, z):
    for i in range(len(out)):
        a, b = np.array(out[i-1][:2]), np.array(out[i][:2])
        k = max(1, int(np.linalg.norm(b-a)/step))
        for j in range(k):
            yield (*(a+(b-a)*j/k), z)

def stone(x, y, z, rx, ry, mat="carnelian"):
    ellipsoid((x, y, z), rx, ry, min(rx, ry)*.55, mat, 20, 10, "Stones")
    tube(arc(x, y, rx*1.08, ry*1.08, n=32, z=z+.3), max(.35, min(rx, ry)*.14), "gold", True, 8, "Bezels")

def spiral(x, y, z, s, m=1, r=None, mat="gold"):
    """Ram-horn (gochak) scroll; m=-1 mirrors."""
    pts = []
    for t in np.linspace(0, 1, 30):
        a, q = -pi/2+t*2.6*pi, s*(1-.72*t)
        pts.append((x+m*(q*cos(a)), y+q*sin(a)+s, z))
    tube(pts, r or max(.3, s*.11), mat, False, 6, "Ram_horn_scrolls")

def horns(x, y, z, s, **k):
    spiral(x+s, y, z, s, 1, **k); spiral(x-s, y, z, s, -1, **k)

def medallion(x, y, z, s, mat="gold"):
    """Stepped diamond with four scrolls."""
    d = [(x, y+s), (x+s*.7, y), (x, y-s), (x-s*.7, y)]
    plate(d, z-.6, 1.4, mat, .35, "Gilt_fields")
    tube([(*p, z+.9) for p in d], max(.3, s*.07), "silver", True, 6, "Borders")
    stone(x, y, z+1, s*.24, s*.32)
    for m in (1, -1):
        spiral(x+m*s*.85, y-s*.2, z+.2, s*.22, m, mat="silver")

def panel(out, z=0, th=2.4, rim=None, bead=True):
    """Silver body, recessed blackened field, double raised border, granulation."""
    out = out if area(out) > 0 else out[::-1]
    s = math.sqrt(area(out)); rim = rim or max(1, s*.055)
    plate(out, z, th, "silver", th*.3, "Body")
    plate(inset(out, rim), z+th-.3, .6, "dark", .2, "Engraved_field")
    for d, m in ((rim*.3, "silver"), (rim, "gold")):
        tube([(*p, z+th+.2) for p in inset(out, d)], max(.3, rim*.16), m, True, 6, "Borders")
    if bead:
        along_pts = list(along(inset(out, rim*1.7), max(2, s*.07), z+th+.5))
        beads(along_pts, max(.35, min(1, s*.012)))

def chain(a, b, r=2.2, mat="aged"):
    a, b = np.array(a, float), np.array(b, float); d = b-a; L = np.linalg.norm(d); d /= L
    s = np.cross(d, (0, 0, 1)); s /= np.linalg.norm(s); t = np.cross(d, s)
    n = max(1, round(L/(r*1.5)))
    for i in range(n):
        c, q = a+d*L*(i+.5)/n, (s if i % 2 == 0 else t)
        tube([c+d*r*cos(u)+q*r*.65*sin(u) for u in np.arange(14)*2*pi/14], r*.2, mat, True, 6, "Chains")

def bell(x, y, z, s):
    lathe([(.12*s, 0), (.45*s, -.3*s), (.55*s, -s), (.75*s, -1.25*s), (.65*s, -1.28*s),
           (.45*s, -s), (.35*s, -.4*s), (.1*s, -.15*s)], (x, y, z), "silver", 16, "Bells")
    tube(arc(x, y+.15*s, .2*s, .2*s, n=12, z=z), .07*s, "aged", True, 6, "Jump_rings")

def fringe(xs, y, z, length, s=5):
    """y: lower edge of the parent plate."""
    for i, x in enumerate(xs):
        L = length*(1 if i % 2 else .75)
        tube(arc(x, y, 1.8, 1.8, n=14, z=z), .45, "aged", True, 6, "Jump_rings")
        chain((x, y-1.5, z), (x, y-L, z))
        plate([(x, y-L+1), (x+s*.45, y-L-s*.5), (x, y-L-s), (x-s*.45, y-L-s*.5)], z-.5, 1, group="Leaves")
        bell(x, y-L-s-.4*s, z, s*.75)

def diamond(x, y, rx, ry):
    return [(x, y-ry), (x+rx, y), (x, y+ry), (x-rx, y)]

def heart(s, cx=0, cy=0):
    """Cordiform outline with soft notch and tip, so that insets stay simple."""
    h = [(0, -1.0), (.3, -.8), (.62, -.5), (.86, -.18), (.98, .16), (.96, .48), (.8, .72), (.55, .82), (.28, .76), (0, .56)]
    return [(cx+x*s, cy+y*s) for x, y in h+[(-x, y) for x, y in h[::-1][1:-1]]]

def circle(x, y, rx, ry=None, n=48):
    return [p[:2] for p in arc(x, y, rx, ry or rx, n=n)]

def bend(start, R):
    """Wrap parts[start:] around a vertical cylinder of radius R (x becomes arc length)."""
    for i in range(start, len(PARTS)):
        g, m, v, f = PARTS[i]
        a, rr = v[:, 0]/R, R+v[:, 2]
        PARTS[i] = (g, m, np.c_[rr*np.sin(a), v[:, 1], rr*np.cos(a)-R], f)

def band(length, w, z, th, mat="silver", y=0, group="Band"):
    xs = np.linspace(-length/2, length/2, max(24, int(length/2.5)))
    sec = [(y-w/2, z), (y+w/2, z), (y+w/2, z+th), (y-w/2, z+th)]
    v = [(x, a, b) for x in xs for a, b in sec]
    f = [(i*4+j, i*4+(j+1) % 4, (i+1)*4+(j+1) % 4, (i+1)*4+j) for i in range(len(xs)-1) for j in range(4)]
    f += [(3, 2, 1, 0), tuple(range(len(v)-4, len(v)))]
    add(group, mat, v, f)

def line(length, y, z, r, mat):
    tube([(x, y, z) for x in np.linspace(-length/2, length/2, max(24, int(length/2.5)))], r, mat, group="Borders")

# ---------------- the 15 pieces ----------------
def gulyaka():
    panel(circle(0, 0, 45))
    tube(arc(0, 0, 27, 27, z=2.8), 1, "gold", True, group="Borders")
    stone(0, 0, 3, 11, 11)
    for i in range(8):
        a = i*pi/4; stone(20*cos(a), 20*sin(a), 3, 3, 3, "carnelian" if i % 2 == 0 else "turquoise")
        spiral(33*cos(a+pi/8), 33*sin(a+pi/8)-3, 3, 3.2, 1 if i < 4 else -1)
    tube(arc(0, 49, 5, 5, z=1.2), 1.1, closed=True, group="Jump_rings")
    fringe((-28, -14, 0, 14, 28), -41, 1.2, 28)

def asyk():
    panel(heart(48), th=3)
    plate([(-11, 29), (11, 29), (8, 55), (0, 64), (-8, 55)], .4, 2.4)
    stone(0, 49, 3, 4.5, 6)
    medallion(0, -2, 3.8, 20)
    for m in (1, -1):
        stone(m*27, 10, 3.2, 6, 7); spiral(m*16, 18, 3.4, 6, m)
    tube(arc(0, 67, 4, 4, z=1.5), 1, closed=True, group="Jump_rings")
    fringe((-18, -9, 0, 9, 18), -46, 1.5, 24, 4.5)

def bukaw():
    tube(arc(0, 45, 72, 68, pi, 2*pi, 90), 3.2, group="Torque")
    tube(arc(0, 45, 72, 68, pi, 2*pi, 90, 2.6), .9, "gold", group="Torque_inlay")
    for x, y in ((-72, 45), (72, 45)):
        ellipsoid((x, y+4, 0), 5, 6, 5); tube(arc(x, y-1, 4, 2, n=20), 1, "gold", True, group="Terminals")
    for i, a in enumerate(np.linspace(1.18*pi, 1.82*pi, 7)):
        x, y = 72*cos(a), 45+68*sin(a)
        if i != 3:
            tube(arc(x, y-3, 2.4, 3.4, n=16, z=1), .6, "aged", True, group="Jump_rings")
            panel(diamond(x, y-15, 7, 10), z=0, th=1.8, rim=1.3, bead=False); stone(x, y-15, 2.3, 2.5, 3.2)
    chain((0, -21, 0), (0, -32, 0), 2.6)
    panel([(-32, -32), (32, -32), (36, -55), (0, -80), (-36, -55)], th=2.8)
    medallion(0, -52, 3.6, 15); horns(0, -74, 3.2, 4)
    for m in (1, -1): stone(m*22, -45, 3, 4.5, 5.5)
    fringe((-22, -11, 0, 11, 22), -68, 1.4, 30, 4.5)

def manlaylyk():
    for i in range(-4, 5):
        x, h = i*28, 24-abs(i)*2
        panel([(x-13, -12), (x+13, -12), (x+13, 8), (x, h), (x-13, 8)], rim=2, th=2)
        stone(x, 1, 2.6, 4.5, 6, "turquoise" if i % 2 else "carnelian")
        horns(x, -9.5, 2.4, 2.6, r=.45)
        if i < 4:
            for y in (-8, 4): tube(arc(x+14, y, 2.6, 1.8, n=16, z=1), .55, "aged", True, group="Jump_rings")
        fringe((x-6, x+6), -12, 1, 22, 4)
    for m in (1, -1): chain((m*125, 4, 1), (m*165, 22, 1), 2.8)

def saclyk():
    tube(arc(0, 147, 6, 6, z=1), 1.3, closed=True, group="Jump_rings")
    y = 122
    for w, h in ((17, 20), (21, 24), (26, 30)):
        panel([(-w, y-h*.6), (0, y-h), (w, y-h*.6), (w*.75, y+h*.55), (0, y+h*.8), (-w*.75, y+h*.55)])
        medallion(0, y-2, 3.2, h*.5)
        for x in (-w*.5, w*.5): chain((x, y-h*.85, 1), (x, y-h-22, 1))
        chain((0, y+h*.8, 1), (0, y+h*.8+7, 1))
        y -= h*1.8+24
    fringe((-18, -9, 0, 9, 18), y+54, 1, 35)

def gulakhalkasy():
    for c in (-35, 35):
        tube(arc(c, 38, 11, 13, -.35*pi, 1.55*pi, 50), 1.3, group="Ear_hoop")
        ellipsoid((c, 25, 0), 3.5, 3.5, 3.5, "gold")
        chain((c, 22, 0), (c, 12, 0))
        panel([(c-18, -14), (c+18, -14), (c, 13)], rim=2.2, th=2.2)
        stone(c, -5, 2.8, 4.5, 4.5); horns(c, -12.5, 2.6, 2.6, r=.45)
        fringe((c-13, c-6.5, c, c+6.5, c+13), -14, 1.1, 22, 4)

def bilezik():
    s, L, w = len(PARTS), 172, 62
    band(L, w, 0, 2.2)
    band(L-4, w-10, 2, .7, "dark", group="Engraved_field")
    for y in (-30, -24, -10, 10, 24, 30):
        line(L-1, y, 3, 1.1 if abs(y) != 24 else .8, "gold" if abs(y) == 10 else "silver")
    for x in np.arange(-72, 73, 24):
        stone(x, 0, 3.2, 5, 6.5)
        for y in (-18.5, 13.5): horns(x, y, 3.1, 2.8, r=.5)
    beads([(x, y, 3.2) for x in np.arange(-82, 83, 4) for y in (-27, 27)], 1)
    for x in (-L/2, L/2): tube([(x, y, 1.1) for y in np.linspace(-w/2, w/2, 12)], 2, group="Cuff_ends")
    bend(s, 31)

def yuzuk():
    s = len(PARTS)
    band(56, 6, 0, 1.4)
    for y in (-2.6, 2.6): line(56, y, 1.5, .45, "gold")
    beads([(x, 0, 1.5) for x in np.arange(-25, 26, 2.6) if abs(x) > 10], .6)
    bend(s, 9.2)
    panel([(0, -13), (7, -9), (11, 0), (7, 9), (0, 13), (-7, 9), (-11, 0), (-7, -9)], z=1, th=2, rim=1.4, bead=False)
    beads(list(along(circle(0, 0, 6, 8, 24), 1.8, 3.3)), .55, "gold")
    stone(0, 0, 3.4, 4.5, 6.2)

def dagdan():
    half = [(0, 36), (14, 26), (30, 42), (50, 46), (62, 34), (52, 36), (40, 30), (32, 14), (48, 0)]
    pts = half + [(x, -y) for x, y in half[::-1][1:]]
    pts += [(-x, y) for x, y in pts[::-1][1:-1]]
    panel(pts, th=3, rim=2.6)
    medallion(0, 0, 3.8, 21)
    for mx in (1, -1):
        stone(mx*31, 0, 3.4, 5.5, 5.5)
        for y in (-24, 17): spiral(mx*22, y, 3.4, 4, mx)
    tube(arc(0, 41, 5, 5, z=1.5), 1.2, closed=True, group="Jump_rings")

def sacbent():
    for x in (-42, 42):
        chain((x, 92, 1), (x*.7, 58, 1), 2.8)
    tube([(x, 94-abs(x)*.02, 1) for x in np.linspace(-52, 52, 40)], 2.2, group="Hanger_bar")
    for x in (-52, 52): ellipsoid((x, 93, 1), 4.5, 4.5, 4.5, "gold")
    panel(circle(0, 36, 34, 28), th=2.6); medallion(0, 36, 3.4, 17)
    for x in (-22, 0, 22):
        chain((x, 14 if x else 8, 1), (x, -10, 1))
        panel(diamond(x, -26, 10, 17), th=2, rim=1.8, bead=False); stone(x, -26, 2.6, 4, 6)
        fringe((x-5, x+5), -34 if x else -38, 1, 55, 4.5)

def gupba():
    R, H = 55, 42
    outer = [(R*cos(t), H*sin(t)) for t in np.linspace(0, 1.45, 14)]
    inner = [((R-2)*cos(t), (H-2)*sin(t)) for t in np.linspace(1.45, 0, 14)]
    lathe(outer+inner, mat="silver", n=64, group="Dome")
    def at(t, a, k=1.2): return ((R+k)*cos(t)*cos(a), (H+k)*sin(t), (R+k)*cos(t)*sin(a))
    for t, r, m in ((.03, 2, "silver"), (.16, 1, "gold"), (.62, 1, "gold"), (.72, 1.3, "silver")):
        tube([at(t, a) for a in np.arange(72)*2*pi/72], r, m, True, group="Borders")
    for i in range(16):
        a = i*pi/8
        ellipsoid(at(.39, a), 4, 5, 4, "carnelian" if i % 2 == 0 else "turquoise", group="Stones")
        tube([at(t, a+pi/16, .8) for t in np.linspace(.2, .58, 14)], .8, "gold", group="Ribs")
        beads([at(.095, a), at(.095, a+pi/16)], 1.6)
        x, y, z = at(0, a, 0)
        chain((x, -1, z), (x, -20, z)); bell(x, -23, z, 6)
    lathe([(.5, 40), (14, 40), (12, 45), (6, 47), (9, 53), (4, 57), (3, 66), (5, 69), (.5, 76)], group="Finial", mat="gold")

def egme():
    a = np.linspace(pi*1.02, pi*1.98, 30)
    out = [(82*cos(t), 40+74*sin(t)) for t in a]
    inn = [(62*cos(t), 40+34*sin(t)) for t in np.linspace(pi*1.98, pi*1.02, 24)]
    panel(out+inn, th=2.8, rim=3)
    for i, t in enumerate(np.linspace(pi*1.18, pi*1.82, 7)):
        x, y = 74*cos(t), 40+55*sin(t)
        stone(x, y, 3.3, 5, 6.5, "carnelian" if i % 2 == 0 else "turquoise")
    for m in (1, -1):
        ellipsoid((m*74, 39, 1.4), 7, 7, 4, "gold"); tube(arc(m*74, 50, 4, 4, z=1.4), 1, closed=True, group="Jump_rings")
    fringe([74*cos(t) for t in (1.36*pi, 1.43*pi, 1.5*pi, 1.57*pi, 1.64*pi)], -30, 1.3, 26, 4.5)

def capraz():
    q = [(9, 14), (9, 32), (18, 42), (0, 58)]
    half = q + [(-x, y) for x, y in q[::-1][1:]]
    pts = []
    for k in range(4):
        c, s = round(cos(k*pi/2)), round(sin(k*pi/2))
        pts += [(x*c-y*s, x*s+y*c) for x, y in half]
    panel(pts, th=3, rim=2.4)
    tube(arc(0, 0, 14, 14, z=3.4), 1, "gold", True, group="Borders")
    stone(0, 0, 3.6, 9, 9)
    for x, y in ((0, 39), (39, 0), (0, -39), (-39, 0)): stone(x, y, 3.4, 4.8, 4.8)
    for k in range(4): spiral(19*cos(k*pi/2+pi/4), 19*sin(k*pi/2+pi/4)-3, 3.2, 3.2)
    tube(arc(0, 62, 4.5, 4.5, z=1.5), 1.1, closed=True, group="Jump_rings")

def tumar():
    lathe([(.5, -44), (11, -44), (11, 44), (.5, 44)], mat="silver", group="Amulet_case")
    g, m, v, f = PARTS[-1]; PARTS[-1] = (g, m, np.c_[v[:, 1], -v[:, 0]+30, v[:, 2]], f)
    for x in (-42, -28, -14, 0, 14, 28, 42):
        tube([(x, 30+11.4*cos(a), 11.4*sin(a)) for a in np.arange(32)*2*pi/32], 1.1,
             "gold" if x % 28 else "silver", True, group="Borders")
    for x in (-47, 47): ellipsoid((x, 30, 0), 5, 10, 10, "gold", group="End_caps")
    panel([(-58, 17), (0, -48), (58, 17)], th=3, rim=3)
    medallion(0, -7, 3.8, 17)
    for x in (-27, 27): stone(x, 6, 3.4, 5.5, 5.5)
    for x in (-35, 35):
        tube(arc(x, 45, 4, 5, n=20), 1.1, closed=True, group="Jump_rings"); chain((x, 49, 0), (x*.4, 85, 0), 2.8)
    fringe((-32, -16), -16, 1.4, 34); fringe((16, 32), -16, 1.4, 34); fringe((0,), -45, 1.4, 28)

def kemer():
    s, n, p = len(PARTS), 11, 62
    band(n*p+70, 34, -4, 3.6, "leather", group="Leather_strap")
    for i in range(n):
        x = (i-(n-1)/2)*p
        if i == n//2:
            panel(circle(x, 0, 34, 36), th=3); medallion(x, 0, 3.8, 22)
        else:
            panel([(x-25, -22), (x+25, -22), (x+29, 0), (x+25, 22), (x-25, 22), (x-29, 0)], th=2.4, rim=2.6)
            stone(x, 0, 3, 7, 9)
            for m in (1, -1): horns(x+m*16, -5, 2.9, 3.4, r=.55)
    for m in (1, -1):
        tube(arc(m*(n*p/2+40), 0, 13, 19, z=-1), 2.6, closed=True, group="Clasp")
    bend(s, 135)

# (file name, Turkmen, English, builder, allowed largest dimension mm)
MODELS = [
 ("01_Gulyaka", "Gülýaka", "Chest_Ornament", gulyaka, (90, 170)),
 ("02_Asyk", "Asyk", "Pendant", asyk, (100, 190)),
 ("03_Bukaw", "Bukaw", "Neck_Chest_Ornament", bukaw, (140, 260)),
 ("04_Manlaylyk", "Maňlaýlyk", "Forehead_Ornament", manlaylyk, (220, 360)),
 ("05_Saclyk", "Saçlyk", "Hair_Ornament", saclyk, (220, 380)),
 ("06_Gulakhalkasy", "Gulakhalkasy", "Earrings", gulakhalkasy, (80, 150)),
 ("07_Bilezik", "Bilezik", "Bracelet", bilezik, (55, 85)),
 ("08_Yuzuk", "Ýüzük", "Ring", yuzuk, (18, 35)),
 ("09_Dagdan", "Dagdan", "Protective_Ornament", dagdan, (80, 150)),
 ("10_Sacbent", "Saçbent", "Hair_Decoration", sacbent, (150, 300)),
 ("11_Gupba", "Gupba", "Head_Ornament", gupba, (100, 150)),
 ("12_Egme", "Egme", "Curved_Ornament", egme, (130, 200)),
 ("13_Capraz", "Çapraz", "Cross_Ornament", capraz, (90, 150)),
 ("14_Tumar", "Tumar", "Triangular_Amulet", tumar, (110, 200)),
 ("15_Kemer", "Kemer", "Belt", kemer, (240, 340)),
]

def build(fn):
    """Return {(group, material): (verts, faces)}, centred on the origin."""
    PARTS.clear(); fn()
    allv = np.vstack([p[2] for p in PARTS]); c = (allv.min(0)+allv.max(0))/2
    groups = {}
    for g, m, v, f in PARTS:
        V, F = groups.setdefault((g, m), ([], []))
        k = len(V); V.extend(v-c); F.extend([i+k for i in q] for q in f)
    return {k: (np.array(V), F) for k, (V, F) in groups.items()}, [(p[1], p[2]-c, p[3]) for p in PARTS]

def check(parts, size, limits):
    errs, seen = [], set()
    for n, (m, v, f) in enumerate(parts):
        edges = [(q[i-1], q[i]) for q in f for i in range(len(q))]
        es = set(edges)
        if len(es) != len(edges) or any((b, a) not in es for a, b in es): errs.append(f"part {n} not watertight")
        t = v[np.array([(q[0], q[i], q[i+1]) for q in f for i in range(1, len(q)-1)])]
        if not np.isfinite(t).all(): errs.append(f"part {n} non-finite")
        if np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() <= 0: errs.append(f"part {n} inverted/empty")
        key = (m, len(v), tuple(np.round(v.mean(0), 2)), tuple(np.round(np.ptp(v, axis=0), 2)))
        if key in seen: errs.append(f"part {n} duplicate")
        seen.add(key)
        if m not in MATS: errs.append(f"part {n} bad material")
    if not parts: errs.append("empty")
    if not limits[0] <= size.max() <= limits[1]: errs.append(f"size {size.max():.0f} mm outside {limits}")
    return errs

# ---------------- standalone writers ----------------
def tris(groups):
    return {k: (v, np.array([(q[0], q[i], q[i+1]) for q in f for i in range(1, len(q)-1)])) for k, (v, f) in groups.items()}

def write_stl(path, T):
    a = np.concatenate([v[t] for v, t in T.values()]).astype('<f4')
    n = np.cross(a[:, 1]-a[:, 0], a[:, 2]-a[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    rec = np.zeros(len(a), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rec['n'], rec['v'] = n, a
    with open(path, 'wb') as fh:
        fh.write(b'Turkmen jewelry, mm'.ljust(80, b'\0') + struct.pack('<I', len(a)) + rec.tobytes())
    return len(a)

def write_glb(path, name, T):
    """Flat-shaded, box-projected UVs, metres."""
    blob, views, acc, prims, nodes, meshes = bytearray(), [], [], [], [], []
    mats = list(MATS)
    def put(a, kind, extra={}):
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": 34962})
        blob.extend(a.tobytes())
        acc.append({"bufferView": len(views)-1, "componentType": 5126, "count": len(a), "type": kind, **extra})
        return len(acc)-1
    for (g, m), (v, t) in T.items():
        p = v[t].astype('<f4')/1000
        n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
        ax = np.abs(n).argmax(1)
        uv = np.stack([np.delete(p[i], ax[i], axis=1) for i in range(len(p))]).reshape(-1, 2)*20
        p = p.reshape(-1, 3); nn = np.repeat(n, 3, 0).astype('<f4')
        attr = {"POSITION": put(p, "VEC3", {"min": p.min(0).tolist(), "max": p.max(0).tolist()}),
                "NORMAL": put(nn, "VEC3"), "TEXCOORD_0": put(uv.astype('<f4'), "VEC2")}
        meshes.append({"name": f"{name}_{g}_{m}", "primitives": [{"attributes": attr, "material": mats.index(m)}]})
        nodes.append({"name": f"{name}_{g}_{m}", "mesh": len(meshes)-1})
    nodes.append({"name": name, "children": list(range(len(nodes)))})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [len(nodes)-1]}], "nodes": nodes,
           "meshes": meshes, "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
           "materials": [{"name": k, "pbrMetallicRoughness": {"baseColorFactor": [*c, 1], "metallicFactor": me,
                          "roughnessFactor": r}} for k, (c, me, r) in MATS.items()]}
    j = json.dumps(doc, separators=(',', ':')).encode(); j += b' '*(-len(j) % 4)
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<4sII', b'glTF', 2, 28+len(j)+len(blob)) + struct.pack('<I4s', len(j), b'JSON') + j
                 + struct.pack('<I4s', len(blob), b'BIN\0') + blob)

def reread(stl, glb, n):
    d = open(stl, 'rb').read(); ok = struct.unpack('<I', d[80:84])[0] == n and len(d) == 84+50*n
    d = open(glb, 'rb').read(); jl = struct.unpack('<I', d[12:16])[0]
    doc = json.loads(d[20:20+jl])
    ok &= d[:4] == b'glTF' and struct.unpack('<I', d[8:12])[0] == len(d)
    ok &= sum(doc["accessors"][m["primitives"][0]["attributes"]["POSITION"]]["count"] for m in doc["meshes"]) == 3*n
    return bool(ok)

def render(T, path, W=1100, H=1100, yaw=-.35, pitch=.22, zoom=1.0):
    """Numpy preview rasteriser (orthographic, studio-style metal shading, no cast shadows)."""
    from PIL import Image
    ss = 2; w, h = W*ss, H*ss
    cy, sy, cp, sp = cos(yaw), sin(yaw), cos(pitch), sin(pitch)
    R = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    pv = {k: v@R.T for k, (v, t) in T.items()}
    allv = np.vstack(list(pv.values())); mid = (allv.max(0)+allv.min(0))/2; ext = np.ptp(allv, axis=0)
    s = .86*zoom*min(w/ext[0], h/ext[1])
    img = np.linspace(.30, .10, h)[:, None, None]*np.ones((h, w, 3)); zb = np.full((h, w), -1e18)
    lights = [((-.5, .7, .55), 1.5, .08), ((.85, .15, .5), .8, .15), ((.1, .9, -.3), .9, .05), ((0, -.1, 1), .35, .4)]
    for (g, m), (v, t) in T.items():
        col, met, rough = MATS[m]; col = np.array(col)
        q = (pv[(g, m)]-mid)*[s, -s, s]+[w/2, h/2, 0]
        for tri, obj in zip(q[t], pv[(g, m)][t]):
            n = np.cross(obj[1]-obj[0], obj[2]-obj[0]); l = np.linalg.norm(n)
            if l < 1e-9 or n[2] <= 0: continue
            n /= l; refl = 2*n[2]*n-np.array((0, 0, 1))
            spec = 0
            for d, I, size in lights:
                d = np.array(d)/np.linalg.norm(d)
                spec += I*max(0, refl@d)**(3+25*(1-rough)**3+2/size*.2)
            diff = .25+.75*max(0, n@np.array((-.4, .6, .69)))
            c = col*(.22+.35*max(0, refl[1]+.4)+spec) if met > .5 else col*diff*1.3+spec*.35*(1-rough)
            x0, y0 = np.maximum(np.floor(tri[:, :2].min(0)).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(tri[:, :2].max(0)).astype(int), (w-1, h-1))
            if x1 < x0 or y1 < y0: continue
            X, Y = np.meshgrid(np.arange(x0, x1+1)+.5, np.arange(y0, y1+1)+.5)
            (ax, ay, az), (bx, by, bz), (cx, cyy, cz) = tri
            den = (by-cyy)*(ax-cx)+(cx-bx)*(ay-cyy)
            if abs(den) < 1e-9: continue
            u = ((by-cyy)*(X-cx)+(cx-bx)*(Y-cyy))/den; vv = ((cyy-ay)*(X-cx)+(ax-cx)*(Y-cyy))/den
            ww = 1-u-vv; z = u*az+vv*bz+ww*cz
            sub = zb[y0:y1+1, x0:x1+1]; hit = (u >= -1e-6) & (vv >= -1e-6) & (ww >= -1e-6) & (z > sub)
            sub[hit] = z[hit]; img[y0:y1+1, x0:x1+1][hit] = c
    img = np.clip(img, 0, None); img = (img/(1+img*.25))**(1/1.7)
    Image.fromarray((np.clip(img, 0, 1)*255).astype(np.uint8)).resize((W, H), Image.LANCZOS).save(path)

# ---------------- Blender ----------------
def bl_materials():
    out = {}
    for k, (c, me, r) in MATS.items():
        m = bpy.data.materials.new(k); m.use_nodes = True; nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*c, 1)
        b.inputs["Metallic"].default_value = me
        b.inputs["Roughness"].default_value = r
        if k in ("silver", "aged", "gold", "leather"):
            tc, noise, bump = (nt.nodes.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeTexNoise", "ShaderNodeBump"))
            noise.inputs["Scale"].default_value = 900; bump.inputs["Distance"].default_value = .0002
            bump.inputs["Strength"].default_value = .5 if k in ("aged", "leather") else .15
            nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
        out[k] = m
    return out

def bl_object(name, v, f, mat, col, parent):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x/1000, -z/1000, y/1000) for x, y, z in v], [], f)   # Y-up -> Z-up
    me.validate(); me.materials.append(mat)
    uv = me.uv_layers.new(name="UVMap")
    for p in me.polygons:
        ax = max(range(3), key=lambda i: abs(p.normal[i]))
        for li in p.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uv.data[li].uv = [co[i]*20 for i in range(3) if i != ax]
        p.use_smooth = True
    me.set_sharp_from_angle(angle=math.radians(35)) if hasattr(me, "set_sharp_from_angle") else None
    o = bpy.data.objects.new(name, me); col.objects.link(o); o.parent = parent
    return o

def bl_main():
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; mats = bl_materials(); dirs = make_dirs(); roots, report = [], {}
    blend = os.path.join(ROOT, "Turkmen_National_Jewelry.blend")
    for i, (fn, tk, en, build_fn, lim) in enumerate(MODELS):
        groups, parts = build(build_fn)
        allv = np.vstack([p[1] for p in parts]); errs = check(parts, np.ptp(allv, axis=0), lim)
        col = bpy.data.collections.new(f"{i+1:02d} {tk} ({en})"); sc.collection.children.link(col)
        root = bpy.data.objects.new(f"{tk}__{en}", None); col.objects.link(root)
        objs = [bl_object(f"{tk}_{en}_{g}_{m}", v, f, mats[m], col, root) for (g, m), (v, f) in groups.items()]
        for o in [root]+objs: o.select_set(True)
        stl, glb = os.path.join(dirs["STL"], fn+".stl"), os.path.join(dirs["GLB"], fn+".glb")
        if hasattr(bpy.ops.wm, "stl_export"):
            bpy.ops.wm.stl_export(filepath=stl, export_selected_objects=True, global_scale=1000)
        else:
            bpy.ops.export_mesh.stl(filepath=stl, use_selection=True, global_scale=1000)
        bpy.ops.export_scene.gltf(filepath=glb, use_selection=True, export_format="GLB")
        # reopen the GLB, count meshes, then remove the imported copy
        before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=glb)
        new = set(bpy.data.objects)-before
        if sum(o.type == "MESH" for o in new) != len(objs): errs.append("GLB re-import mismatch")
        for o in new: bpy.data.objects.remove(o)
        if os.path.getsize(stl) <= 84: errs.append("empty STL")
        bpy.ops.object.select_all(action="DESELECT")
        root.location = ((i % 5-2)*.34, 0, (1-i//5)*.40)
        roots.append((fn, root, objs)); report[fn] = errs or "OK"
        bpy.ops.wm.save_as_mainfile(filepath=blend)
    # studio
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = "ORTHO"
    w = bpy.data.worlds.new("Studio"); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes["Background"]; bg.inputs["Color"].default_value = (.12, .12, .13, 1)
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, .25, 0), rotation=(math.pi/2, 0, 0))
    back = bpy.context.object; back.name = "Backdrop"
    bm = bpy.data.materials.new("backdrop"); bm.use_nodes = True
    bm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.035, .03, .028, 1)
    back.data.materials.append(bm)
    lights = []
    for name, pos, power in (("Key", (-1.2, -1.6, 1.3), 45), ("Fill", (1.6, -1.2, .3), 18), ("Rim", (.6, -.2, 1.6), 30)):
        d = bpy.data.lights.new(name, "AREA"); d.size = .8; d.energy = power
        o = bpy.data.objects.new(name, d); sc.collection.objects.link(o); o.location = pos
        o.rotation_euler = (-Vector(pos)).to_track_quat("-Z", "Y").to_euler(); lights.append(o)
    sc.render.engine = "CYCLES"; sc.cycles.samples = 96; sc.cycles.use_denoising = True
    def shot(path, target, width, rx, ry, yaw=.3):
        d = Vector((-math.sin(yaw), -math.cos(yaw), .22)).normalized()
        cam.location = Vector(target)+d*2; cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        cam.data.ortho_scale = width; sc.render.resolution_x, sc.render.resolution_y = rx, ry
        sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    shot(os.path.join(dirs["renders"], "00_Collection_Overview.png"), (0, 0, 0), 1.75, 3840, 2700, 0)
    for fn, root, objs in roots:
        home = root.location.copy(); root.location = (0, 0, 0)
        for f2, _, o2 in roots:
            for o in o2: o.hide_render = f2 != fn
        bpy.context.view_layer.update()
        size = max(max(o.dimensions) for o in objs)
        pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
        size = max(max(p[k] for p in pts)-min(p[k] for p in pts) for k in range(3))
        shot(os.path.join(dirs["renders"], fn+".png"), (0, 0, 0), size*1.2, 2000, 2000)
        shot(os.path.join(dirs["closeups"], fn+"_detail.png"), (0, 0, 0), size*.45, 1600, 1600, .15)
        root.location = home
    for _, _, o2 in roots:
        for o in o2: o.hide_render = False
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    with bpy.data.libraries.load(blend) as (src, _): report["blend_reopens"] = len(src.collections) == 15
    finish(dirs, report)

# ---------------- entry ----------------
def make_dirs():
    # Keep generated assets in the museum website's canonical directory layout.
    project = os.path.dirname(ROOT)
    d = {
        "STL": os.path.join(project, "assets", "stl"),
        "GLB": os.path.join(project, "assets", "models"),
        "renders": os.path.join(project, "assets", "reference", "renders"),
        "closeups": os.path.join(project, "assets", "reference", "closeups"),
    }
    for p in d.values(): os.makedirs(p, exist_ok=True)
    return d

def finish(dirs, report):
    report["model_count"] = len(MODELS)
    with open(os.path.join(ROOT, "QA_report.json"), "w") as fh: json.dump(report, fh, indent=1, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False))

def py_main(only):
    dirs = make_dirs(); report, cells = {}, []
    for fn, tk, en, build_fn, lim in MODELS:
        groups, parts = build(build_fn); T = tris(groups)
        size = np.ptp(np.vstack([p[1] for p in parts]), axis=0)
        errs = check(parts, size, lim)
        stl, glb = os.path.join(dirs["STL"], fn+".stl"), os.path.join(dirs["GLB"], fn+".glb")
        n = write_stl(stl, T); write_glb(glb, fn, T)
        if not reread(stl, glb, n): errs.append("export re-read failed")
        report[fn] = {"status": errs or "OK", "size_mm": [round(float(x), 1) for x in size], "triangles": n}
        png = os.path.join(dirs["renders"], fn+".png")
        if not only or fn[:2] in only:
            render(T, png)
            render(T, os.path.join(dirs["closeups"], fn+"_detail.png"), 900, 900, -.2, .12, 2.6)
        cells.append((f"{tk} · {en.replace('_', ' ')}", png))
    from PIL import Image, ImageDraw, ImageFont
    sheet = Image.new("RGB", (3000, 2000), (22, 20, 19)); dr = ImageDraw.Draw(sheet)
    try: font = ImageFont.truetype("DejaVuSans.ttf", 26)
    except OSError: font = ImageFont.load_default()
    for i, (label, png) in enumerate(cells):
        x, y = i % 5*600, i//5*666
        sheet.paste(Image.open(png).resize((600, 600), Image.LANCZOS), (x, y))
        dr.text((x+300, y+632), label, fill=(225, 215, 195), font=font, anchor="mm")
    sheet.save(os.path.join(dirs["renders"], "00_Collection_Overview.png"))
    finish(dirs, report)

if __name__ == "__main__":
    bl_main() if bpy else py_main(sys.argv[1:])