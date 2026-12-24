"""Herramientas y muebles de los aldeanos: 19 objetos con una sola textura de muestras (madera, hierro, mimbre...) y sombra por vértice.
Uso: python crear_herramientas.py salida.glb [vista.png]      (necesita bpy, numpy y PIL)
Medidas en unidades del estudio. Las de mano tienen el origen en el puño: +Y hacia el pulgar, +Z hacia los dedos. Los muebles, en el suelo con el personaje mirando a +Z."""
import bpy,bmesh,sys,math,random,os,tempfile
import numpy as np
from mathutils import Vector as V, Matrix as M, Quaternion as Q
from PIL import Image,ImageFilter
sal=sys.argv[1]; vista=sys.argv[2] if len(sys.argv)>2 else None; random.seed(7); R=np.random.default_rng(7)
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
# ------------------------------------------------------------------ muestras
N=1024; A=np.zeros((N,N,3),np.float32); FIL=204; COL=170
CELDA={'clara':(0,0,1024,204),'oscura':(0,204,1024,204)}
for i,n in enumerate('corteza hierro acero mimbre soga veta barro hojalata pan hoja manzana zanahoria carton oro cuero saco pantalla tela'.split()): CELDA[n]=(i%6*COL,408+i//6*FIL,COL,FIL)
def ruido(h,w,fy,fx,oct=4):
    s=np.zeros((h,w),np.float32); a=1; t=0
    for o in range(oct):
        g=R.random((max(2,int(fy*2**o))+1,max(2,int(fx*2**o))+1)).astype(np.float32); im=Image.fromarray(g).resize((w,h),Image.BICUBIC); s+=a*np.asarray(im); t+=a; a*=.55
    s/=t; return (s-s.min())/(s.max()-s.min()+1e-6)
def mez(a,b,k): return np.asarray(a,np.float32)*(1-k[...,None])+np.asarray(b,np.float32)*k[...,None]
def pon(n,im): x,y,w,h=CELDA[n]; A[y:y+h,x:x+w]=np.clip(im,0,1)
def madera(c0,c1,c2):
    w,h=1024,204; yy=np.mgrid[0:h,0:w][0]/h; on=ruido(h,w,2,3,3)*.5; f=np.abs(np.sin((yy*9+on*5)*np.pi)); fi=ruido(h,w,70,5,3); im=mez(c0,c1,f**.7*.75+fi*.25); im*=(.78+.36*ruido(h,w,3,5))[...,None]; im=mez(im,c2,(fi>.72)*.55*ruido(h,w,40,4))
    for _ in range(5):
        cx,cy,r=R.integers(60,960),R.integers(25,180),R.integers(5,10); Y,X=np.mgrid[0:h,0:w]; d=np.hypot((X-cx)/2.1,Y-cy)/r; im=mez(im,c2,np.clip(1.25-d,0,1)*.85); im*=(1-.22*np.exp(-(d-1.5)**2*4))[...,None]
    return im
pon('clara',madera((.50,.33,.17),(.66,.47,.27),(.26,.15,.07))); pon('oscura',madera((.27,.155,.08),(.39,.24,.13),(.12,.065,.03)))
h,w=FIL,COL; Y,X=np.mgrid[0:h,0:w].astype(np.float32)
im=mez((.17,.115,.075),(.36,.27,.19),ruido(h,w,6,26)); im*=(1-.65*(ruido(h,w,5,22,3)>.62)*1)[...,None]; pon('corteza',im)
pon('hierro',mez((.12,.125,.135),(.27,.27,.28),ruido(h,w,14,14,5))+(.10*(ruido(h,w,26,26)>.72))[...,None]*np.array([.8,.42,.2],np.float32))
pon('acero',mez((.50,.52,.55),(.72,.74,.77),ruido(h,w,3,60,3)*.8)-(.12*(ruido(h,w,60,8)>.8))[...,None])
cx=(X//17).astype(int); cy=(Y//8.5).astype(int); al=((cx+cy)%2); ph=np.where(al,np.sin((Y%8.5)/8.5*np.pi),np.sin((Y%8.5)/8.5*np.pi)*np.sin((X%17)/17*np.pi)*.8+.05); im=mez((.20,.115,.05),(.70,.49,.26),ph)*(.8+.35*ruido(h,w,10,10))[...,None]; pon('mimbre',im)
t=np.sin((X*.9+Y*.55)/6*np.pi)*.5+.5; pon('soga',mez((.30,.21,.11),(.66,.53,.34),t**.7)*(.85+.3*ruido(h,w,40,40))[...,None])
r=np.hypot(X-w/2+6,(Y-h/2)*.85); pon('veta',mez((.62,.45,.26),(.36,.22,.11),np.abs(np.sin(r/4.2+ruido(h,w,4,4)*2))**2*.8)*(1-.4*np.clip(r/95-.55,0,1))[...,None])
pon('barro',mez((.42,.19,.10),(.60,.31,.17),ruido(h,w,40,3))*(1-.25*(np.sin(Y/5)>.86))[...,None])
pon('hojalata',mez((.33,.40,.40),(.52,.58,.57),ruido(h,w,9,9,5))-(.15*(ruido(h,w,16,16)>.75))[...,None]*np.array([.3,.6,.7],np.float32))
pon('pan',mez((.44,.22,.07),(.80,.54,.25),ruido(h,w,5,5,5))); pon('hoja',mez((.12,.24,.06),(.42,.56,.20),ruido(h,w,6,18,4))); pon('manzana',mez((.50,.055,.04),(.76,.32,.10),ruido(h,w,2,14,3)**2)); pon('zanahoria',mez((.70,.26,.05),(.88,.44,.12),ruido(h,w,30,3)))
pon('carton',mez((.52,.375,.235),(.62,.465,.30),ruido(h,w,3,50,4))); pon('oro',mez((.50,.32,.06),(.92,.72,.26),ruido(h,w,14,14,4))); pon('cuero',mez((.19,.095,.05),(.36,.20,.11),ruido(h,w,16,16,5)))
te=(np.sin(X*np.pi/2.2)*np.sin(Y*np.pi/2.2))*.5+.5; pon('saco',mez((.38,.29,.18),(.64,.53,.36),te*.7+.3*ruido(h,w,8,8))); pon('tela',mez((.44,.075,.07),(.62,.14,.11),te*.4+.6*ruido(h,w,6,6))*np.where((Y%34<5)[...,None],np.array([1.3,3.6,3.2],np.float32),1))
p=mez((.02,.05,.10),(.08,.22,.34),Y/h); 
for i in range(4):
    for j in range(5): p[22+j*34:42+j*34,18+i*36:38+i*36]=[(.8,.3,.25),(.25,.7,.4),(.9,.7,.25),(.35,.5,.9)][(i+j)%4]
pon('pantalla',p)
A=-np.log(1-np.clip(A,0,.95))/2.7      # el visor aclara los colores: se guardan ya compensados
TEX=tempfile.mkdtemp()+'/Herramientas.png'; Image.fromarray((np.clip(A,0,1)*255).astype(np.uint8)).save(TEX)
img=bpy.data.images.load(TEX); img.name='Herramientas'
def mat(n,metal,rug):
    m=bpy.data.materials.new(n); m.use_nodes=True; b=m.node_tree.nodes['Principled BSDF']; t=m.node_tree.nodes.new('ShaderNodeTexImage'); t.image=img; m.node_tree.links.new(t.outputs[0],b.inputs['Base Color']); b.inputs['Metallic'].default_value=metal; b.inputs['Roughness'].default_value=rug; return m
MATE,METAL=mat('Herramienta_Mate',0,.85),mat('Herramienta_Metal',.55,.42); METALES={'hierro','acero','oro','hojalata'}
# ------------------------------------------------------------------ piezas sueltas
class Obj:
    def __init__(s,n): s.n=n; s.bm=bmesh.new(); s.uv=s.bm.loops.layers.uv.new('UVMap')
    def _uv(s,caras,m,T=None,esc=1.):
        """proyección por la cara dominante dentro de la muestra; la fibra sigue el lado largo"""
        x0,y0,w,h=CELDA[m]; vs={v for f in caras for v in f.verts}; P=[v.co for v in vs]; ext=[max(p[i] for p in P)-min(p[i] for p in P) for i in range(3)]; mn=[min(p[i] for p in P) for i in range(3)]; largo=max(range(3),key=lambda i:ext[i]); dens=853.*esc if w>500 else 520.*esc
        o={}
        for f in caras:
            f.normal_update(); k=max(range(3),key=lambda i:abs(f.normal[i])); a,b=[i for i in range(3) if i!=k]
            if b==largo: a,b=b,a
            d=min(dens,(w-6)/max(ext[a],1e-4),(h-6)/max(ext[b],1e-4))
            if k not in o: o[k]=(random.random()*(w-6-ext[a]*d),random.random()*(h-6-ext[b]*d))
            for l in f.loops: u=x0+3+o[k][0]+(l.vert.co[a]-mn[a])*d; v=y0+3+o[k][1]+(l.vert.co[b]-mn[b])*d; l[s.uv].uv=(u/N,1-v/N)
            f.material_index=int(m in METALES)
    def caja(s,c,t,m='clara',g=(0,0,0),bis=.006,esc=1.):
        r=bmesh.ops.create_cube(s.bm,size=1); vs=r['verts']; bmesh.ops.scale(s.bm,verts=vs,vec=t); fs=list({f for v in vs for f in v.link_faces})
        if bis: b=bmesh.ops.bevel(s.bm,geom=list({e for f in fs for e in f.edges}),offset=min(bis,min(t)*.3),segments=1,affect='EDGES',profile=.5); vs=list({v for f in b['faces'] for v in f.verts}); fs=list({f for v in vs for f in v.link_faces})
        s._uv(fs,m,esc=esc); s._mueve(vs,c,g); return vs
    def _mueve(s,vs,c,g): bmesh.ops.transform(s.bm,matrix=M.Translation(c)@M.Rotation(g[2],4,'Z')@M.Rotation(g[1],4,'Y')@M.Rotation(g[0],4,'X'),verts=vs)
    def torno(s,perf,m='clara',c=(0,0,0),g=(0,0,0),n=16,fibra=True,tapas=True,ap=(1,1)):
        """perf: [(radio, y)] de abajo a arriba, girado sobre Y"""
        x0,y0,w,h=CELDA[m]; an=w>500; an_=[[s.bm.verts.new((r*math.cos(2*math.pi*i/n)*ap[0],y,r*math.sin(2*math.pi*i/n)*ap[1])) for i in range(n)] if r>1e-5 else [s.bm.verts.new((0,y,0))]*n for r,y in perf]
        L=[0]; [L.append(L[-1]+math.hypot(b[0]-a[0],b[1]-a[1])) for a,b in zip(perf,perf[1:])]; T=L[-1] or 1; k=min(1,.0+T*853/(w-6)) if an else 1; of=random.random()*(1-k); rm=max(p[0] for p in perf); ka=min(1,2*math.pi*rm*853/(h-6)/1.0) if an else 1; vs=set(); fs=[]
        for j in range(len(perf)-1):
            for i in range(n):
                q=[(an_[j][i],i,j),(an_[j+1][i],i,j+1),(an_[j+1][(i+1)%n],i+1,j+1),(an_[j][(i+1)%n],i+1,j)]; q=[x for t,x in enumerate(q) if x[0] not in [y[0] for y in q[:t]]]
                if len(q)<3: continue
                f=s.bm.faces.new([x[0] for x in q]); fs.append(f); f.material_index=int(m in METALES); f.smooth=True
                for l,x in zip(f.loops,q):
                    a,b=x[1]/n,L[x[2]]/T
                    if an: u,v=x0+3+(of+b*k)*(w-6),y0+3+(abs(a*2-1))*ka*(h-6)
                    else: u,v=x0+3+a*(w-6),y0+3+b*(h-6)
                    l[s.uv].uv=(u/N,1-v/N)
                vs|={x[0] for x in q}
        if tapas:
            for j,sg in ((0,1),(-1,-1)):
                if perf[j][0]>1e-5:
                    f=s.bm.faces.new(an_[j][::sg]); vs|=set(an_[j]); f.material_index=int(m in METALES); mm='veta' if an or m=='corteza' else m; X,Y,W,H=CELDA[mm]
                    for l in f.loops: p=l.vert.co; l[s.uv].uv=((X+W/2+p.x/perf[j][0]*(W/2-4))/N,1-(Y+H/2+p.z/perf[j][0]*(H/2-4))/N)
        s._mueve(list(vs),c,g); return vs
    def tubo(s,P,r,m='hierro',n=8,cer=False,ap=1.):
        """tubo por una lista de puntos; r fijo o lista"""
        P=[V(p) for p in P]; k=len(P); r=r if isinstance(r,(list,tuple)) else [r]*k; x0,y0,w,h=CELDA[m]; B=[]; up=None; L=0
        for i,p in enumerate(P):
            d=((P[(i+1)%k]-P[i-1]) if cer else (P[min(i+1,k-1)]-P[max(i-1,0)])).normalized()
            if up is None: up=d.orthogonal().normalized()
            up=(up-d*up.dot(d)).normalized(); z=d.cross(up); L+=(p-P[i-1]).length if i else 0
            B.append(([s.bm.verts.new(p+(up*math.cos(2*math.pi*a/n)*ap+z*math.sin(2*math.pi*a/n))*r[i]) for a in range(n)],L))
        if cer: B.append((B[0][0],L+(P[0]-P[-1]).length))
        for (a,l0),(b,l1) in zip(B,B[1:]):
            for i in range(n):
                f=s.bm.faces.new([a[i],a[(i+1)%n],b[(i+1)%n],b[i]]); f.smooth=True; f.material_index=int(m in METALES)
                for l,(aa,LL) in zip(f.loops,((i,l0),(i+1,l0),(i+1,l1),(i,l1))): D=B[-1][1] or 1; l[s.uv].uv=((x0+3+(LL/max(D,(w-6)/853.))*(w-6))/N,1-(y0+3+abs(aa/n*2-1)*min(1,.4 if w>500 else 1)*(h-6))/N)
        if not cer:
            for v,sg in ((B[0][0],-1),(B[-1][0],1)):
                f=s.bm.faces.new(v[::sg]); f.material_index=int(m in METALES)
                for i,l in enumerate(f.loops): l[s.uv].uv=((x0+w/2+math.cos(i)*8)/N,1-(y0+h/2+math.sin(i)*8)/N)
    def bola(s,c,r,m,ap=(1,1,1),g=(0,0,0),n=12): k=max(5,n//2); vs=s.torno([(math.sin(math.pi*i/k)*r,-math.cos(math.pi*i/k)*r) for i in range(k+1)],m,n=n,tapas=False); bmesh.ops.scale(s.bm,verts=list(vs),vec=ap); s._mueve(list(vs),c,g); return vs
    def placa(s,pts,gr,m='acero',filo=None,eje='x',c=(0,0,0),g=(0,0,0)):
        """silueta en el plano YZ (y,z) con grueso en X; los índices de filo se quedan sin grueso"""
        filo=filo or []; a=[s.bm.verts.new((0 if i in filo else gr/2,y,z)) for i,(y,z) in enumerate(pts)]; b=[a[i] if i in filo else s.bm.verts.new((-gr/2,y,z)) for i,(y,z) in enumerate(pts)]; n=len(pts); fs=[s.bm.faces.new(a),s.bm.faces.new(b[::-1])]
        for i in range(n):
            j=(i+1)%n; q=[]; [q.append(x) for x in (a[j],a[i],b[i],b[j]) if x not in q]
            if len(q)>2: fs.append(s.bm.faces.new(q))
        bmesh.ops.recalc_face_normals(s.bm,faces=fs); s._uv(fs,m); s._mueve(list(set(a+b)),c,g)
    def fin(s,padre=None):
        me=bpy.data.meshes.new(s.n); s.bm.to_mesh(me); s.bm.free(); me.materials.append(MATE); me.materials.append(METAL); o=bpy.data.objects.new(s.n,me); sc.collection.objects.link(o); o.parent=padre; HECHOS.append(o); return o
HECHOS=[]; arco=lambda n,f:[f(i/(n-1)) for i in range(n)]; pi=math.pi
def clavos(o,pts,eje=2,r=.0085,m='hierro'):
    for p in pts: o.bola(p,r,m,ap=[.45 if i==eje else 1 for i in range(3)],n=6)
# ------------------------------------------------------------------ de mano
o=Obj('hacha'); o.tubo([(0,y,.014*math.sin((y+.17)*5)) for y in np.linspace(-.17,.50,12)],[.021,.0175]+[.0165]*8+[.018,.019],'clara',n=10,ap=.78)
o.placa([(.385,-.045),(.385,.03),(.350,.10),(.300,.165),(.375,.188),(.445,.192),(.515,.180),(.492,.10),(.470,.03),(.470,-.045)],.046,'hierro',filo=[3,4,5,6]); o.placa([(.330,.135),(.299,.168),(.375,.194),(.445,.198),(.518,.184),(.497,.135),(.42,.142)],.021,'acero',filo=[1,2,3,4]); o.caja((0,.505,.0),(.012,.02,.03),'oscura',bis=.002); o.fin()
o=Obj('hoz'); o.torno([(.017,-.115),(.022,-.105),(.0175,-.05),(.019,0),(.0165,.05),(.020,.066)],'clara',n=10); o.torno([(.020,.062),(.020,.085),(.011,.094)],'hierro',n=10)
C=[(.0+.17-.17*math.cos(t),.095+.185*math.sin(t)) for t in np.linspace(0,pi*1.12,18)]
b=o.bm; ce=V((.17,.095,0)); fil=[]
for i,(x,y) in enumerate(C):
    k=i/(len(C)-1); a=.032*(1-k**2.2)+.001; d=(ce-V((x,y,0))).normalized(); p=V((x,y,0)); fil.append((b.verts.new(p+V((0,0,.004*(1-k)+.0006))),b.verts.new(p+V((0,0,-.004*(1-k)-.0006))),b.verts.new(p+d*a)))
fs=[]
for a,c in zip(fil,fil[1:]): fs+=[b.faces.new((a[0],c[0],c[2],a[2])),b.faces.new((a[1],a[2],c[2],c[1])),b.faces.new((a[0],a[1],c[1],c[0]))]
fs.append(b.faces.new(fil[0])); bmesh.ops.recalc_face_normals(b,faces=fs); o._uv(fs,'acero'); o.fin()
o=Obj('martillo'); o.tubo([(0,y,0) for y in np.linspace(-.13,.185,8)],[.019,.0175,.0155,.0145,.014,.014,.014,.0145],'clara',n=10,ap=.82); o.caja((0,.168,0),(.036,.040,.062),'hierro'); o.torno([(.0165,0),(.0165,.022),(.0215,.028),(.0215,.052),(.019,.056)],'hierro',(0,.168,.026),(pi/2,0,0),n=12); o.placa([(.150,-.03),(.186,-.03),(.176,-.088),(.170,-.092)],.032,'hierro'); o.fin()
def colgante(o,alto,ancho,r=.0125,m='soga'): o.tubo(arco(15,lambda t:(0,-alto+alto*math.sin(pi*t),ancho*-math.cos(pi*t))),r,m,n=8)
o=Obj('cesta'); H=.30
def tor(o,perf,m,ap): return o.torno(perf,m,n=22,ap=ap,tapas=False)
ap=(.80,1.); y=-.24; tor(o,[(0,y-.150),(.115,y-.150),(.142,y-.10),(.165,y-.03),(.172,y)],'mimbre',ap); tor(o,[(.162,y),(.150,y-.035),(.0,y-.045)],'mimbre',ap)
for yy,rr in ((y,.169),(y-.15,.118)): o.tubo([(rr*math.cos(t)*ap[0],yy,rr*math.sin(t)) for t in np.linspace(0,2*pi,24,False)],.0125,'mimbre',n=6,cer=True)
o.tubo(arco(17,lambda t:(0,y+.24*math.sin(pi*t)**.8,-.166*math.cos(pi*t))),.0125,'mimbre',n=8)
for c,r,m in (((.05,y+.0,.05),.046,'manzana'),((-.045,y-.005,.085),.044,'manzana'),((-.06,y+.0,-.02),.047,'manzana'),((.055,y-.002,-.055),.045,'manzana'),((-.02,y+.004,-.09),.043,'manzana')): o.bola(c,r,m,ap=(1,.9,1)); o.tubo([V(c)+V((0,r*.75,0)),V(c)+V((.004,r*1.25,.004))],.003,'corteza',n=4)
for i in range(4): o.bola((.01+.02*i,y+.018,.11-.06*i),.034,'hoja',ap=(1.3,.32,.8),g=(.4*i,.9*i,.3))
o.fin()
o=Obj('saquito'); o.torno([(0,-.265),(.060,-.262),(.092,-.225),(.095,-.17),(.070,-.115),(.036,-.085),(.030,-.070),(.050,-.045),(.056,-.035)],'saco',n=16,tapas=False,ap=(.82,1)); o.torno([(.052,-.036),(.028,-.066),(0,-.068)],'saco',n=16,tapas=False,ap=(.82,1)); o.tubo([(.034*math.cos(t)*.84,-.077,.036*math.sin(t)) for t in np.linspace(0,2*pi,14,False)],.0075,'soga',n=6,cer=True); o.tubo(arco(13,lambda t:(0,-.078+.078*math.sin(pi*t),-.038*math.cos(pi*t))),.0075,'soga',n=6); o.fin()
o=Obj('regadera'); y=-.36; o.torno([(.100,y),(.104,y+.006),(.100,y+.012),(.092,y+.10),(.088,y+.19),(.092,y+.196),(.088,y+.203)],'hojalata',n=20); o.tubo([(.0935*math.cos(t),y+.10,.0935*math.sin(t)) for t in np.linspace(0,2*pi,20,False)],.004,'hojalata',n=5,cer=True)
o.tubo([(0,y+.03,.085),(0,y+.06,.15),(0,y+.14,.215),(0,y+.225,.275)],[.024,.018,.014,.012],'hojalata',n=10); o.torno([(.012,0),(.036,.035),(.038,.042),(.0,.050)],'hojalata',(0,y+.222,.272),(.75,0,0),n=14,tapas=False); o.tubo([(0,y+.12,.198),(0,y+.17,.09)],.006,'hojalata',n=6)
o.tubo([(0,y+.19,.075),(0,y+.27,.07),(0,y+.335,.045),(0,y+.36,0),(0,y+.345,-.05),(0,y+.28,-.105),(0,y+.17,-.122),(0,y+.07,-.095)],.0125,'hojalata',n=8); o.fin()
o=Obj('vaso'); o.torno([(.031,-.062),(.034,-.058),(.035,0),(.039,.062),(.041,.070),(.036,.070),(.033,.052),(0,.048)],'oscura',n=18,tapas=True)
for yy,r in ((-.045,.0355),(.045,.0395)): o.torno([(r,yy-.006),(r+.0015,yy-.004),(r+.0015,yy+.004),(r,yy+.006)],'hierro',n=18,tapas=False)
o.fin()
o=Obj('movil'); o.caja((0,0,0),(.012,.082,.168),'hierro',bis=.004); o.caja((.0062,0,0),(.0015,.074,.154),'pantalla',bis=0); o.caja((-.0065,.022,.055),(.003,.026,.032),'acero',bis=.001); o.fin()
o=Obj('azada'); o.tubo([(0,y,0) for y in np.linspace(-.44,.94,14)],[.0185]+[.0165]*12+[.0175],'clara',n=10); o.torno([(.026,-.028),(.027,.022),(.022,.028)],'hierro',(0,.925,0),n=12);
o.placa([(z,x) for x,z in [(-.022,.0),(.022,.0),(.026,.05),(.082,.08),(.092,.225),(-.092,.225),(-.082,.08),(-.026,.05)]],.011,'hierro',c=(0,.925,0),g=(pi/2-.22,0,pi/2)); o.fin()
# ------------------------------------------------------------------ cargas (origen entre las dos palmas)
def cajon(o,W,D,Hh,m='clara',tablas=2,suelo=True,gr=.016,c=(0,0,0)):
    a=(Hh-.012*(tablas-1))/tablas; cx,cy,cz=c
    for i in range(tablas):
        y=cy+a/2+i*(a+.012); j=lambda:random.uniform(-.002,.002)
        for s in (1,-1): o.caja((cx+j(),y,cz+s*(D/2-gr/2)),(W,a,gr),m); o.caja((cx+s*(W/2-gr/2),y+j(),cz),(gr,a,D-2*gr),m); clavos(o,[(cx+t*(W/2-.03),y,cz+s*(D/2+.0005)) for t in (1,-1)])
    for s in (1,-1):
        for t in (1,-1): o.caja((cx+s*(W/2-gr-.013),cy+Hh/2,cz+t*(D/2-gr-.013)),(.026,Hh,.026),m)
    if suelo: o.caja((cx,cy+.008,cz),(W-2*gr,.014,D-2*gr),m)
z=.13; o=Obj('cajon'); cajon(o,.46,.33,.19,c=(0,0,z))
o.caja((0,.10,z),(.42,.02,.29),'oscura')
for (x,zz,m) in [(-.14,-.07,'hoja'),(.02,.07,'hoja'),(.15,-.06,'hoja')]:
    o.bola((x,.185,z+zz),.075,m,ap=(1,.85,1),n=14)
    for k in range(6): t=k*pi/3+x*9; o.bola((x+math.cos(t)*.05,.18,z+zz+math.sin(t)*.05),.052,m,ap=(.9,1.05,.28),g=(.25,-t+pi/2,0),n=8)
for (x,zz,g) in [(-.15,.08,.3),(-.09,.10,-.2),(.15,.07,.5),(.0,-.09,.2),(-.03,-.10,-.35)]:
    o.torno([(0,-.075),(.010,-.05),(.021,.03),(.022,.05),(.010,.058)],'zanahoria',(x,.182,z+zz),(1.45,g,0),n=9,tapas=False)
    for k in range(3): p=V((x,.17,z+zz))+V((math.sin(g)*.06,.03,math.cos(g)*.06)); o.tubo([p,p+V((.012*(k-1),.035,.02)),p+V((.03*(k-1),.06,.028))],[.005,.004,.001],'hoja',n=4)
for (x,zz) in [(.08,.09),(-.04,.0),(.06,-.08)]: o.bola((x,.185,z+zz),.036,'manzana')
o.fin()
o=Obj('lena'); r=.046; L=[(-1.5,0),(-.5,0),(.5,0),(1.5,0),(-1,1),(0,1),(1,1),(-.5,2),(.5,2)]
for i,(a,b) in enumerate(L): rr=r*random.uniform(.86,1.02); l=random.uniform(.50,.58); o.torno([(rr*random.uniform(.94,1.02),-l/2),(rr,-l/6),(rr*random.uniform(.94,1.04),l/6),(rr*.96,l/2)],'corteza',(random.uniform(-.02,.02),r+b*r*1.74,z+.02+a*r*2),(0,random.uniform(-.03,.03),pi/2+random.uniform(-.02,.02)),n=10)
for x in (-.14,.14): o.tubo([(x,.004,z-.17),(x,.004,z+.21),(x,.06,z+.225),(x,.19,z+.115),(x,.262,z+.07),(x,.262,z-.03),(x,.19,z-.075),(x,.06,z-.185)],.009,'soga',n=6,cer=True)
o.fin()
o=Obj('barrilete'); o.torno([(.108,-.215),(.122,-.21),(.140,-.12),(.148,0),(.140,.12),(.122,.21),(.108,.215)],'oscura',(0,.148,z+.02),(0,0,pi/2),n=20)
for x,rr in ((-.18,.131),(-.09,.1455),(.09,.1455),(.18,.131)): o.torno([(rr-.002,-.013),(rr+.003,-.012),(rr+.003,.012),(rr-.002,.013)],'hierro',(x,.148,z+.02),(0,0,pi/2),n=20,tapas=False)
o.torno([(.018,0),(.016,.02),(.012,.03)],'clara',(0,.292,z+.02),n=8); o.fin()
o=Obj('caja_carton'); o.caja((0,.14,z),(.44,.28,.32),'carton',bis=.004); o.caja((0,.2803,z),(.44,.002,.055),'saco',bis=0); o.caja((0,.25,z-.1605),(.055,.06,.002),'saco',bis=0); o.caja((0,.25,z+.1605),(.055,.06,.002),'saco',bis=0); o.caja((.10,.14,z-.161),(.11,.075,.002),'tela',bis=0); o.fin()
# ------------------------------------------------------------------ muebles
o=Obj('taburete'); zs=-.355; o.torno([(.185,.520),(.200,.528),(.202,.552),(.194,.563),(0,.565)],'clara',(0,0,zs),n=24)
pat=[pi/2+i*2*pi/3+pi/3 for i in range(3)]
for a in pat: o.tubo([(math.cos(a)*.115,.525,zs+math.sin(a)*.115),(math.cos(a)*.150,.26,zs+math.sin(a)*.150),(math.cos(a)*.185,.0,zs+math.sin(a)*.185)],[.021,.024,.017],'oscura',n=10)
for i in range(3): a,b=pat[i],pat[(i+1)%3]; o.tubo([(math.cos(a)*.157,.20+.03*i,zs+math.sin(a)*.157),(math.cos(b)*.157,.20+.03*i,zs+math.sin(b)*.157)],.0115,'oscura',n=8)
o.fin()
cof=Obj('cofre'); W,D,Hc,z0=.86,.50,.70,.475; zc=z0+D/2
for i in range(4): a=(Hc-.10)/4; y=.10+a/2+i*a; cof.caja((0,y,z0+.013),(W-.02,a-.004,.026),'oscura'); cof.caja((0,y,z0+D-.013),(W-.02,a-.004,.026),'oscura'); [cof.caja((s*(W/2-.013),y,zc),(.026,a-.004,D-.05),'oscura') for s in (1,-1)]
cof.caja((0,.10,zc),(W-.03,.03,D-.03),'oscura'); cof.caja((0,.045,zc),(W+.03,.09,D+.03),'oscura',bis=.012)
for x in (-.30,.30): cof.caja((x,.40,z0-.004),(.055,.60,.012),'hierro',bis=.003); cof.caja((x,.40,z0+D+.004),(.055,.60,.012),'hierro',bis=.003); clavos(cof,[(x,y,z0-.010) for y in (.14,.27,.40,.53,.66)],r=.011)
for s in (1,-1):
    for zz in (z0+.02,z0+D-.02): cof.caja((s*(W/2-.012),.40,zz),(.05,.61,.052),'hierro',bis=.004)
    cof.tubo(arco(9,lambda t:(s*(W/2+.012+.035*math.sin(pi*t)),.47-.05*math.sin(pi*t),zc-.075*math.cos(pi*t))),.009,'hierro',n=6)
cof.caja((0,.61,z0-.008),(.13,.13,.016),'hierro',bis=.004); cof.caja((0,.60,z0-.018),(.018,.045,.008),'oro',bis=.002)
cof.caja((0,.50,zc),(W-.06,.02,D-.06),'cuero')
for i in range(70): x,zz=random.uniform(-.36,.36),random.uniform(-.19,.19); cof.torno([(.024,-.003),(.024,.003)],'oro',(x,.525+.07*(1-(x/.4)**2)*(1-(zz/.24)**2)+random.uniform(0,.012),zc+zz),(random.uniform(-.5,.5),0,random.uniform(-.5,.5)),n=9)
for x,zz,m in ((-.2,.05,'manzana'),(.17,-.06,'pantalla'),(.02,.10,'hoja')): cof.bola((x,.605,zc+zz),.026,m,n=6)
cofre=cof.fin()
t=Obj('cofre_tapa'); k=9; ra=D/2      # origen en la bisagra (arriba y detrás)
for i in range(k):
    a0,a1=pi*i/k,pi*(i+1)/k; a=(a0+a1)/2; t.caja((0,math.sin(a)*.155,-ra-math.cos(a)*(ra-.008)),(W-.02,.026,math.hypot((math.cos(a0)-math.cos(a1))*ra,(math.sin(a1)-math.sin(a0))*.155)+.006),'oscura',(-math.atan2((math.sin(a1)-math.sin(a0))*.155,(math.cos(a0)-math.cos(a1))*ra),0,0))
for s in (1,-1):
    t.placa([(-.006,-.005)]+[(math.sin(pi*i/k)*.150,-ra+math.cos(pi*i/k)*(ra-.004)) for i in range(k+1)][1:-1]+[(-.006,-D+.005)],.024,'oscura',c=(s*(W/2-.02),0,0))
for x in (-.30,.30,-W/2+.018,W/2-.018): t.tubo(arco(13,lambda q:(x,math.sin(pi*q)*.168,-ra+math.cos(pi*q)*(ra+.008))),.022,'hierro',n=4)
t.caja((0,-.015,-D-.012),(.07,.10,.014),'hierro',bis=.004); t.tubo([(0,-.045,-D-.022),(-.02,-.06,-D-.034),(.02,-.06,-D-.034)],.006,'oro',n=6,cer=True); tapa=t.fin(cofre); tapa.location=(0,.70,z0+D)
o=Obj('mostrador'); W=1.5; z0=-.085; D=.44
for i in range(3): o.caja((0,1.075,z0-.07+.0933+i*(D+.10)/3),(W+.08,.04,(D+.10)/3-.004),'clara',bis=.008)
n=10
for i in range(n): x=-W/2+W/n*(i+.5); o.caja((x,.53,z0+.012),(W/n-.005,1.03,.022),'oscura'); o.caja((x,.53,z0+D-.012),(W/n-.005,1.03,.022),'oscura')
for s in (1,-1): [o.caja((s*(W/2-.011),.53,z0+.075+i*.097),(.022,1.03,.092),'oscura') for i in range(4)]
for y in (.10,.97): [o.caja((0,y,z),(W+.02,.075,.022),'clara') for z in (z0-.010,z0+D+.010)]
for x in np.linspace(-.68,.68,5): clavos(o,[(x,y,z0+D+.021) for y in (.10,.97)]); clavos(o,[(x,y,z0-.021) for y in (.10,.97)])
Y0=1.095; o.torno([(.055,0),(.082,.03),(.092,.09),(.075,.16),(.045,.20),(.043,.235),(.055,.25),(.046,.25),(.036,.23),(0,.20)],'barro',(-.56,Y0,z0+.27),n=18); o.tubo(arco(9,lambda q:(-.56-.045-.085*math.sin(pi*q)*1.1,Y0+.225-.13*q,z0+.27)),.010,'barro',n=6)
o.torno([(.035,0),(.040,.09),(.044,.10),(.038,.10),(.034,.02),(0,.02)],'oscura',(-.40,Y0,z0+.33),n=14)
o.caja((.42,Y0+.01,z0+.22),(.42,.02,.24),'oscura'); 
for x,zz,g in ((.33,.20,.2),(.50,.25,-.3)): o.bola((x,Y0+.058,z0+zz),.062,'pan',ap=(1.6,.75,.95),g=(0,g,0),n=16)
o.bola((.43,Y0+.125,z0+.22),.056,'pan',ap=(1.5,.72,.95),g=(0,.9,0),n=16); o.caja((.13,Y0+.004,z0+.25),(.24,.006,.20),'tela',(0,.25,0),bis=0); o.fin()
o=Obj('caja_grande'); W,D,Hh,z0=1.0,.80,1.50,.665; zc=z0+D/2; k=7; a=Hh/k; o.caja((0,Hh/2,zc),(W-.07,Hh-.06,D-.07),'corteza',bis=0)
for i in range(k):
    y=a/2+i*a
    for s in (1,-1): o.caja((0,y,zc+s*(D/2-.014)),(W-.01,a-.006,.028),'clara'); o.caja((s*(W/2-.014),y,zc),(.028,a-.006,D-.06),'clara')
for i in range(5): o.caja((0,Hh-.012,z0+.08+i*.16),(W-.01,.024,.154),'clara')
for s in (1,-1):
    zz=zc+s*(D/2+.010)
    for x in (-W/2+.05,W/2-.05): o.caja((x,Hh/2,zz),(.10,Hh,.022),'oscura'); clavos(o,[(x+.02*(-1)**i,a/2+i*a,zz+s*.0115) for i in range(k)])
    for y in (.05,Hh-.05): o.caja((0,y,zz),(W-.205,.10,.022),'oscura')
    if s>0: o.caja((0,Hh/2,zz),(.09,math.hypot(W-.2,Hh-.2),.018),'oscura',(0,0,math.atan2(W-.2,Hh-.2)))
    xx=s*(W/2+.010)
    for zq in (z0+.05,z0+D-.05): o.caja((xx,Hh/2,zq),(.022,Hh,.10),'oscura')
    for y in (.05,Hh-.05): o.caja((xx,y,zc),(.022,.10,D-.205),'oscura')
    o.caja((xx,Hh/2,zc),(.018,math.hypot(D-.2,Hh-.2),.09),'oscura',(-math.atan2(D-.2,Hh-.2),0,0))
o.fin()
o=Obj('caja_baja'); cajon(o,.46,.30,.235,c=(-.05,0,.53)); [o.caja((-.05,.245,.53-.10+i*.10),(.48,.018,.094),'clara') for i in range(3)]; clavos(o,[(-.05+x,.255,.53+zz) for x in (-.2,.2) for zz in (-.1,0,.1)],eje=1)
o.tubo([(-.13,.254,.495),(-.13,.285,.495)],.004,'hierro',n=5); o.fin()
# ------------------------------------------------------------------ normales, sombra y exportar
sc.render.engine='CYCLES'; sc.cycles.samples=24; sc.cycles.device='CPU'; sc.world=bpy.data.worlds.new('w'); sc.world.light_settings.distance=.22
for o in HECHOS:
    me=o.data; me.color_attributes.new('Color','FLOAT_COLOR','POINT'); bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active=o; bpy.ops.object.shade_smooth_by_angle(angle=math.radians(42))
for o in HECHOS:
    fam={o.name,'cofre','cofre_tapa'} if o.name.startswith('cofre') else {o.name}
    for q in HECHOS: q.hide_render=q.name not in fam
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active=o; bpy.ops.object.bake(type='AO',target='VERTEX_COLORS'); c=o.data.color_attributes['Color']; a=np.zeros(len(c.data)*4,np.float32); c.data.foreach_get('color',a); a=a.reshape(-1,4); k=.42+.58*np.clip(a[:,:1]*1.08,0,1)**.9; a[:,:3]=np.repeat(k,3,1); a[:,3]=1; c.data.foreach_set('color',a.ravel())
for q in HECHOS: q.hide_render=False
print({o.name:len(o.data.loop_triangles) or sum(len(p.vertices)-2 for p in o.data.polygons) for o in HECHOS})
for m in (MATE,METAL):
    t=m.node_tree; b=t.nodes['Principled BSDF']; te=[x for x in t.nodes if x.type=='TEX_IMAGE'][0]; mx=t.nodes.new('ShaderNodeMix'); mx.data_type='RGBA'; mx.blend_type='MULTIPLY'; mx.inputs[0].default_value=1; vc=t.nodes.new('ShaderNodeVertexColor'); vc.layer_name='Color'; t.links.new(te.outputs[0],mx.inputs[6]); t.links.new(vc.outputs[0],mx.inputs[7]); t.links.new(mx.outputs[2],b.inputs['Base Color'])
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=sal,export_format='GLB',export_yup=False,export_image_format='JPEG',export_image_quality=88,export_vertex_color='ACTIVE',export_apply=False,export_animations=False); print(os.path.getsize(sal)//1024,'KB')
if vista:
    orden=['hacha','hoz','martillo','cesta','saquito','regadera','vaso','movil','azada','cajon','lena','barrilete','caja_carton','taburete','cofre','mostrador','caja_grande','caja_baja']; piv=bpy.data.objects.new('g',None); sc.collection.objects.link(piv); piv.rotation_euler=(pi/2,0,0); tapa.rotation_euler=(1.1,0,0)
    for i,n in enumerate(orden):
        o=bpy.data.objects[n]; P=[V(c) for c in o.bound_box]; c=sum(P,V())/8; e=max((p-c).length for p in P); k=.46/e; o.parent=piv; o.scale=(k,)*3; fx=i%6*1.05; fz=-(i//6)*1.05; r=Q((0,1,0),pi+.6 if n not in('hacha','hoz','martillo','azada') else 1.1); o.rotation_mode='QUATERNION'; o.rotation_quaternion=r; o.location=V((fx,fz,0))-r@c*k
    sc.view_settings.view_transform='Standard'; w=sc.world; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.45,.47,.52,1); s=bpy.data.objects.new('s',bpy.data.lights.new('s','SUN')); s.data.energy=3; s.rotation_euler=(.8,.3,.4); sc.collection.objects.link(s)
    c=bpy.data.objects.new('c',bpy.data.cameras.new('c')); sc.collection.objects.link(c); sc.camera=c; c.data.type='ORTHO'; c.data.ortho_scale=6.4; c.location=(2.62,-9,-1.05+2.2); c.rotation_euler=(pi/2-.24,0,0); sc.render.resolution_x,sc.render.resolution_y=1500,790; sc.render.filepath=vista; bpy.ops.render.render(write_still=True)
