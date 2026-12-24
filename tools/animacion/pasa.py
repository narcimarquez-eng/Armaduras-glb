"""Pasa los movimientos de la Universal Animation Library (Quaternius, CC0) al esqueleto del estudio.
Uso: python pasa.py AnimationLibrary_Godot_Standard.glb UAL2_Standard.glb salida.js   (necesita numpy)   -> tabla de cuaterniones locales (int16, base64) por animación"""
import sys,base64,json; sys.path.insert(0,__import__('os').path.dirname(__file__)); from lee import *
J=['pelvisRot','torsoRot','neckRot','head','shoulderL','shoulderR','elbowL','elbowR','wristL','wristR','hipL','hipR','kneeL','kneeR','ankleL','ankleR']
SRC=dict(zip(J,'hips spine.003 neck head upper_arm.L upper_arm.R forearm.L forearm.R hand.L hand.R thigh.L thigh.R shin.L shin.R foot.L foot.R'.split()))
UAL2={'hips':'pelvis','neck':'neck_01','head':'Head','spine.002':'spine_02','spine.003':'spine_03'}; UAL2.update({a+'.'+l:b+'_'+l.lower() for l in 'LR' for a,b in (('upper_arm','upperarm'),('forearm','lowerarm'),('hand','hand'),('thigh','thigh'),('shin','calf'),('foot','foot'),('f_middle.01','middle_01'))})      # la segunda biblioteca nombra los huesos de otra forma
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
_leido={}
def convierte(f,nombre,fps,brazo=.27,suelo=0,vuelo=1,desde=0,hasta=None):
    if f not in _leido: _leido[f]=lee(f)
    j,N,P,base,A,acc=_leido[f]; no=[x.get('name','') for x in N]; ix=lambda k:no.index('DEF-'+k if 'DEF-'+k in no else UAL2[k]); R0=mundo(N,P,base); an=A[nombre]; T=max(x[0][-1] for x in an.values()); T=(hasta or T)-desde; n=max(2,round(T*fps)); raiz=no.index('root'); pos0=lambda k:R0[ix(k)][:3,3]
    cadera0=(pos0('thigh.L')+pos0('thigh.R'))/2; pierna=np.linalg.norm(pos0('thigh.L')-pos0('shin.L'))+np.linalg.norm(pos0('shin.L')-pos0('foot.L')); k=(MUS+PAN)/pierna
    alin={q:arco(np.array([0,-1.,0]),pos0(h)-pos0(SRC[q])) for q,h in HIJO.items()}
    alin.update({q:ej('z',np.pi/2 if q[-1]=='L' else -np.pi/2) for q in ('shoulderL','shoulderR','elbowL','elbowR','wristL','wristR')})
    Q,PP=[],[]
    for t in np.linspace(desde,desde+T,n+1):
        W=mundo(N,P,base,an,t); quieta=W[raiz][:3,3]*[1,0,1]; G={}      # sin el avance: el personaje se queda en el sitio
        W=[w.copy() for w in W]
        for w in W: w[:3,3]-=quieta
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
    # ual1 = AnimationLibrary_Godot_Standard.glb, ual2 = UAL2_Standard.glb (de opengameart.org/content/universal-animation-library y -2)
    u1,u2,sal=sys.argv[1:4]; o=[]; G=dict(brazo=.12)
    for clave,f,nom,fps,op in (('idle',u1,'Idle_Loop',12,{}),('walk',u1,'Walk_Loop',30,{}),('run',u1,'Jog_Fwd_Loop',30,dict(vuelo=.4)),('crouch',u1,'Crouch_Fwd_Loop',20,{}),('death',u1,'Death01',30,dict(suelo=.17,brazo=.22)),('swim',u1,'Swim_Fwd_Loop',24,G),
        ('tajoA',u2,'Sword_Regular_A',30,G),('tajoA_fin',u2,'Sword_Regular_A_Rec',20,G),('tajoB',u2,'Sword_Regular_B',30,G),('tajoB_fin',u2,'Sword_Regular_B_Rec',20,G),('tajoC',u2,'Sword_Regular_C',30,dict(brazo=.12,hasta=1.6)),('mazazo',u1,'Sword_Attack',30,G),('chop',u2,'TreeChopping_Loop',30,G),
        ('directo',u1,'Punch_Cross',30,G),('jab',u1,'Punch_Jab',30,G),('gancho',u2,'Melee_Hook',30,G),('gancho_fin',u2,'Melee_Hook_Rec',20,G),('lanzada',u2,'OverhandThrow',30,G),
        ('conjuro_ini',u1,'Spell_Simple_Enter',30,G),('conjuro',u1,'Spell_Simple_Shoot',30,G),('conjuro_fin',u1,'Spell_Simple_Exit',20,G),('voltereta',u1,'Roll',30,dict(brazo=.05,suelo=.17)),('tocado',u1,'Hit_Chest',30,G),('salto',u1,'Jump_Start',30,G),('aterriza',u1,'Jump_Land',30,G),
        ('embestida',u2,'Sword_Dash_RM',30,G),('carga',u2,'Shield_Dash_RM',30,G),('escudazo',u2,'Shield_OneShot',30,G),('bloqueo',u2,'Sword_Block',30,G),('brinco',u2,'NinjaJump_Start',30,G),('cae',u2,'NinjaJump_Land',30,G),('conjuro_quieto',u1,'Spell_Simple_Idle_Loop',12,G),
        # vida diaria y oficios de los aldeanos
        ('sit_down',u1,'Sitting_Enter',20,G),('sit_idle',u1,'Sitting_Idle_Loop',10,G),('sit_talk',u1,'Sitting_Talking_Loop',15,G),('stand_up',u1,'Sitting_Exit',20,G),('talk',u1,'Idle_Talking_Loop',15,G),('arms_crossed',u2,'Idle_FoldArms_Loop',10,G),('say_no',u2,'Idle_No_Loop',12,G),('thumbs_up',u2,'Yes',12,G),
        ('use',u1,'Interact',15,G),('pick_up',u1,'PickUp_Table',24,G),('eat',u2,'Consume',20,G),('dance',u1,'Dance_Loop',20,G),('carry',u2,'Walk_Carry_Loop',20,G),('push',u1,'Push_Loop',15,G),('phone',u2,'Idle_TalkingPhone_Loop',12,G),
        ('harvest',u2,'Farm_Harvest',15,G),('plant',u2,'Farm_PlantSeed',15,G),('water',u2,'Farm_Watering',12,G),('repair',u1,'Fixing_Kneeling',12,G),('counter_call',u2,'Idle_Rail_Call',15,G),('open_chest',u2,'Chest_Open',20,G)):
        T,n,Q,PP=convierte(f,nom,fps,**op)
        if clave in ('idle','walk','run','crouch','swim','sit_idle','sit_talk','talk','arms_crossed','dance','carry','push','phone','chop'):
            cierra=lambda: float(np.degrees(2*np.arccos(np.clip(np.abs((Q[0]*Q[-1]).sum(-1)),0,1))).max())
            if cierra()>1.5: Q=np.concatenate([Q,Q[:1]*np.sign((Q[0]*Q[-1]).sum(-1))[None,:,None]]); PP=np.concatenate([PP,PP[:1]]); T*=(n+1)/n; n+=1      # al ciclo le faltaba el último fotograma
            if clave=='run':          # la rodilla original pega un salto al apoyar: se reparte entre los fotogramas vecinos
                q=Q[:-1]; z=lambda d:np.roll(q,d,0)*np.sign((np.roll(q,d,0)*q).sum(-1))[...,None]; q=.5*q+.25*z(1)+.25*z(-1); Q=np.concatenate([q,q[:1]]); Q/=np.linalg.norm(Q,axis=-1)[...,None]
            print(clave,'cierre del ciclo',round(cierra(),2),'grados'); Q[-1]=Q[0]*np.sign((Q[0]*Q[-1]).sum(-1))[:,None]; PP[-1]=PP[0]
        d=np.concatenate([np.round(Q.reshape(len(Q),-1)*32767),np.round(PP*10000)],1).clip(-32768,32767).astype('<i2'); print(clave,round(T,2),n,'pelvis y',np.round(PP[:,1].min(),3),np.round(PP[:,1].max(),3),d.nbytes)
        o.append(f"{clave}: [{T:.4f}, {n}, '{base64.b64encode(d.tobytes()).decode()}']")
    open(sal,'w').write('{ '+',\n  '.join(o)+' }')
