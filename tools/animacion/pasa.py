"""Pasa los movimientos de la Universal Animation Library (Quaternius, CC0) al esqueleto del estudio.
Uso: python pasa.py quaternius_ual.glb salida.js   (necesita numpy)   -> tabla de cuaterniones locales (int16, base64) por animación"""
import sys,base64,json; sys.path.insert(0,__import__('os').path.dirname(__file__)); from lee import *
J=['pelvisRot','torsoRot','neckRot','head','shoulderL','shoulderR','elbowL','elbowR','wristL','wristR','hipL','hipR','kneeL','kneeR','ankleL','ankleR']
SRC=dict(zip(J,'hips spine.003 neck head upper_arm.L upper_arm.R forearm.L forearm.R hand.L hand.R thigh.L thigh.R shin.L shin.R foot.L foot.R'.split()))
PAD=dict(torsoRot='pelvisRot',neckRot='torsoRot',head='neckRot',shoulderL='torsoRot',shoulderR='torsoRot',elbowL='shoulderL',elbowR='shoulderR',wristL='elbowL',wristR='elbowR',hipL='pelvisRot',hipR='pelvisRot',kneeL='hipL',kneeR='hipR',ankleL='kneeL',ankleR='kneeR')
HIJO=dict(shoulderL='forearm.L',shoulderR='forearm.R',elbowL='hand.L',elbowR='hand.R',wristL='f_middle.01.L',wristR='f_middle.01.R',hipL='shin.L',hipR='shin.R',kneeL='foot.L',kneeR='foot.R')
CAD,MUS,PAN,ANCHO=.270,.548,.522,.114; PUNTA,TALON=np.array([0,-.075,.17]),np.array([0,-.075,-.05])      # medidas del cuerpo de referencia
def arco(a,b):
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); v=np.cross(a,b); c=a@b
    if c<-.9999: return np.diag([1,-1,-1.])
    K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K/(1+c)
def ej(eje,a):
    c,s=np.cos(a),np.sin(a); return {'x':np.array([[1,0,0],[0,c,-s],[0,s,c]]),'y':np.array([[c,0,s],[0,1,0],[-s,0,c]]),'z':np.array([[c,-s,0],[s,c,0],[0,0,1]])}[eje]
def orto(M): u,_,v=np.linalg.svd(M[:3,:3]); return u@v
def convierte(f,nombre,fps,brazo=.27,suelo=0,vuelo=1):
    j,N,P,base,A,acc=lee(f); no=[x.get('name','') for x in N]; ix=lambda k:no.index('DEF-'+k); R0=mundo(N,P,base); an=A[nombre]; T=max(x[0][-1] for x in an.values()); n=max(2,round(T*fps)); pos0=lambda k:R0[ix(k)][:3,3]
    cadera0=(pos0('thigh.L')+pos0('thigh.R'))/2; pierna=np.linalg.norm(pos0('thigh.L')-pos0('shin.L'))+np.linalg.norm(pos0('shin.L')-pos0('foot.L')); k=(MUS+PAN)/pierna
    alin={q:arco(np.array([0,-1.,0]),pos0(h)-pos0(SRC[q])) for q,h in HIJO.items()}
    alin.update({q:ej('z',np.pi/2 if q[-1]=='L' else -np.pi/2) for q in ('shoulderL','shoulderR','elbowL','elbowR','wristL','wristR')})
    Q,PP=[],[]
    for t in np.linspace(0,T,n+1):
        W=mundo(N,P,base,an,t); G={}
        for q in J: b=ix(SRC[q]); G[q]=orto(W[b])@orto(R0[b]).T@alin.get(q,np.eye(3))
        c=orto(W[ix('spine.002')])@orto(R0[ix('spine.002')]).T; q0,q1=m2q(G['torsoRot']),m2q(c); q1=q1*np.sign(q0@q1); G['torsoRot']=q2m(q0*.6+q1*.4)
        L={q:(G[PAD[q]].T@G[q] if q in PAD else G[q]) for q in J}
        for s,l in ((1,'L'),(-1,'R')):          # los brazos se separan lo justo para no meterse en la armadura
            d=L['shoulder'+l]@np.array([0,-1.,0]); ab=np.arctan2(s*d[0],max(-d[1],.05)); falta=np.log1p(np.exp((brazo-ab)*14))/14*np.clip(-d[1]*1.6,0,1); L['shoulder'+l]=ej('z',s*falta)@L['shoulder'+l]
        cad=np.array([0,-CAD,0]); m=k*((W[ix('thigh.L')][:3,3]+W[ix('thigh.R')][:3,3])/2-cadera0); p=m+cad-G['pelvisRot']@cad
        alt=[]; 
        for s,l in ((1,'L'),(-1,'R')):
            a=p+G['pelvisRot']@np.array([s*ANCHO,-CAD,0])+G['hip'+l]@np.array([0,-MUS,0])+G['knee'+l]@np.array([0,-PAN,0]); alt+=[(a+G['ankle'+l]@v)[1] for v in (PUNTA,TALON)]
        so=[]
        for l in 'LR':
            fw=orto(W[ix('foot.'+l)])@orto(R0[ix('foot.'+l)]).T; a=W[ix('foot.'+l)][:3,3]; so+=[k*(a+fw@v)[1] for v in (np.array([0,-.1,.17]),np.array([0,-.1,-.05]))]
        piso=-CAD-MUS-PAN-.075; mal=(min(alt)-piso)-max(min(so),0); p[1]-=mal*(1 if not suelo else np.clip((m[1]+.75)/.3,0,1))
        if suelo: p[1]=max(p[1],-(CAD+MUS+PAN+.082)+suelo)
        if vuelo<1: p[1]-=max(min(so),0)*(1-vuelo)          # baja la fase de vuelo sin tocar los apoyos
        Q.append([m2q(L[q]) for q in J]); PP.append(p)
    Q=np.array(Q); PP=np.array(PP)
    for i in range(1,len(Q)): s=np.sign((Q[i]*Q[i-1]).sum(-1)); s[s==0]=1; Q[i]*=s[:,None]
    return T,n,Q,PP
if __name__=='__main__':
    f,sal=sys.argv[1:3]; o=[]
    for clave,nom,fps,op in (('idle','Idle_Loop',12,{}),('walk','Walk_Loop',30,{}),('run','Jog_Fwd_Loop',30,dict(vuelo=.4)),('sprint','Sprint_Loop',30,{}),('crouch','Crouch_Fwd_Loop',20,{}),('death','Death01',30,dict(suelo=.17,brazo=.22))):
        T,n,Q,PP=convierte(f,nom,fps,**op)
        cierra=lambda: float(np.degrees(2*np.arccos(np.clip(np.abs((Q[0]*Q[-1]).sum(-1)),0,1))).max())
        if clave!='death' and cierra()>1.5: Q=np.concatenate([Q,Q[:1]*np.sign((Q[0]*Q[-1]).sum(-1))[None,:,None]]); PP=np.concatenate([PP,PP[:1]]); T*=(n+1)/n; n+=1      # al ciclo le faltaba el último fotograma
        if clave!='death': print(clave,'cierre del ciclo',round(float(np.degrees(2*np.arccos(np.clip(np.abs((Q[0]*Q[-1]).sum(-1)),0,1))).max()),2),'grados',np.round(np.abs(PP[0]-PP[-1]).max(),4),'m'); Q[-1]=Q[0]*np.sign((Q[0]*Q[-1]).sum(-1))[:,None]; PP[-1]=PP[0]
        d=np.concatenate([np.round(Q.reshape(len(Q),-1)*32767),np.round(PP*10000)],1).clip(-32768,32767).astype('<i2'); print(clave,round(T,2),n,'pelvis y',np.round(PP[:,1].min(),3),np.round(PP[:,1].max(),3),d.nbytes)
        o.append(f"{clave}: [{T:.4f}, {n}, '{base64.b64encode(d.tobytes()).decode()}']")
    open(sal,'w').write('{ '+',\n  '.join(o)+' }')
