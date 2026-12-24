import json,struct,numpy as np
def lee(f):
    b=open(f,'rb').read(); n=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+n]); B=b[28+n:]
    def acc(i):
        a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; o=v.get('byteOffset',0)+a.get('byteOffset',0); T=dict(SCALAR=1,VEC2=2,VEC3=3,VEC4=4,MAT4=16)[a['type']]; dt={5126:'<f4',5123:'<u2',5122:'<i2',5121:'u1',5120:'i1',5125:'<u4'}[a['componentType']]
        x=np.frombuffer(B,dt,a['count']*T,o).reshape(-1,T).astype(float)
        if a.get('normalized'): x=x/{'<u2':65535,'<i2':32767,'u1':255,'i1':127}[dt]
        return x
    N=j['nodes']; P=[-1]*len(N)
    for i,x in enumerate(N):
        for c in x.get('children',[]): P[c]=i
    base=[(np.array(x.get('translation',[0,0,0]),float),np.array(x.get('rotation',[0,0,0,1]),float),np.array(x.get('scale',[1,1,1]),float)) for x in N]
    A={}
    for a in j.get('animations',[]):
        d={}
        for c in a['channels']:
            s=a['samplers'][c['sampler']]; d[(c['target']['node'],c['target']['path'])]=(acc(s['input'])[:,0],acc(s['output']),s.get('interpolation','LINEAR'))
        A[a['name']]=d
    return j,N,P,base,A,acc
def q2m(q):
    x,y,z,w=q/np.linalg.norm(q); return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def m2q(m):
    K=np.array([[m[0,0]-m[1,1]-m[2,2],0,0,0],[m[0,1]+m[1,0],m[1,1]-m[0,0]-m[2,2],0,0],[m[0,2]+m[2,0],m[1,2]+m[2,1],m[2,2]-m[0,0]-m[1,1],0],[m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1],m.trace()]])/3; w,v=np.linalg.eigh(K,UPLO='L'); q=v[:,-1]; return q*(1 if q[3]>=0 else -1)
def muestrea(c,t,cuat):
    T,V,I=c; 
    if I=='CUBICSPLINE': V=V[1::3]
    k=np.clip(np.searchsorted(T,t,'right')-1,0,len(T)-1); k2=min(k+1,len(T)-1); u=0 if T[k2]==T[k] or I=='STEP' else np.clip((t-T[k])/(T[k2]-T[k]),0,1); a,b=V[k],V[k2]
    if cuat and a@b<0: b=-b
    r=a*(1-u)+b*u; return r/np.linalg.norm(r) if cuat else r
def mundo(N,P,base,anim=None,t=0):
    L=[None]*len(N); 
    for i in range(len(N)):
        tr,ro,sc=base[i]
        if anim:
            if (i,'translation') in anim: tr=muestrea(anim[(i,'translation')],t,0)
            if (i,'rotation') in anim: ro=muestrea(anim[(i,'rotation')],t,1)
        M=np.eye(4); M[:3,:3]=q2m(ro)*sc; M[:3,3]=tr; L[i]=M
    W=[None]*len(N)
    def w(i):
        if W[i] is None: W[i]=L[i] if P[i]<0 else w(P[i])@L[i]
        return W[i]
    return [w(i) for i in range(len(N))]
