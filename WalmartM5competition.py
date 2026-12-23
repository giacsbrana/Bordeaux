import math as mm
import numpy as np
import scipy
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize  

urls = [
    "https://raw.githubusercontent.com/giacsbrana/M5_dataset/main/M5_insample{}.txt".format(i) for i in range(1, 6)
] + ["https://raw.githubusercontent.com/giacsbrana/M5_dataset/main/M5_outsample.txt"]
aa = [pd.read_csv(url, sep='\s+', header=None).values for url in urls]
sales = np.vstack(aa[:5])
outsample = aa[5]
weights=pd.read_csv('https://raw.githubusercontent.com/giacsbrana/Non-Negative-ARMA/refs/heads/main/M5weights.csv')

L12={f'{n}':{'item': weights['Agg_Level_1'][n],'dept':weights['Agg_Level_2'][n],'data':sales[n].tolist()+outsample[n].tolist(),'w':float(weights['weight'][n]),'arma':[]} 
     for n in range(30490)}


weights=[L12[f'{i}']['w'] for i in range(30489)]; steps=28

######################## Functions ##########################################

mean=lambda x: sum(x)/len(x)
var=lambda x: sum([i**2 for i in x])/len(x)-mean(x)**2
listsum= lambda x: [sum([u[g] for u in x]) for g in range(len(x[0]))]
listssum= lambda x,y: [y[g]+x[g] for g in range(len(x))]
identity=lambda x: [[1 if i==j else 0 for j in range(x) ]for i in range(x)]
xTx=lambda x: [[i*j for j in x] for i in x]
diff=lambda x:[x[i]-x[i-1] for i in range(1,len(x))]
MeanAbsD=lambda x:mean([abs(x[i]-x[i-1]) for i in range(1,len(x))])
qnorm=lambda x: scipy.stats.norm.ppf(x).tolist()
zero=lambda x: x if x>=0 else 0

def matprod(x,y):
  '''This provides the product of two matrices. As matrix we use a list of lists'''
  '''first we check if the lists of each list have the same number of elements'''
  a=len(x[0]);b=len(y[0])
  for i,j in zip(x,y): 
      if len(i)!=a: return print('x is not a matrix!')
      elif len(j)!=b: return print('y is not a matrix!')
  '''Second we check if the no. of cols of x corresponds to the no. of rows of y'''
  if len(x[0])!=len(y): return print('x and y cannot be multiplied!')
  yt=[[i[h] for i in y] for h in range(len(y[0]))]
  return [[sum([q*i[k] for k,q in enumerate(j)]) for j in yt] for i in x]

# mpr is the same as matprod #
mpr=lambda x,y: [[sum([q*i[k] for k,q in enumerate(j)]) for j in [[i[h] for i in y] for h in range(len(y[0]))]] for i in x]

def mp(x,y):         # matrix product
  '''This provides the product of two matrices, that is, either lists or lists of lists'''
  try: 
       if len(x[0])>1:  
         matrprod=[[sum([q*i[k] for k,q in enumerate(j)]) for j in [[i[h] for i in y] for h in range(len(y[0]))]] for i in x]
         
       elif len(x[0])==1:
          matrprod=[[i[0]*j for j in y] for i in x]
          
  except:
      matrprod=[sum([x[j]*y[j][i] for j in range(len(x))]) for i in range(len(y[0]))]
                          
  return matrprod


def T(x):  
    '''This provide the transpose of x (both matrix and vector'''
    try: 
        # if x is a list of lists...
        if len(x[0])>1: Transpose=[[j[i] for j in x] for i in range(len(x[0]))] 
        elif len(x[0])==1: Transpose=[j[0] for j in x] 
    # othewise, x is a list...        
    except:  Transpose=[[t] for t in x]
    return Transpose

########### spl is a measure of dispersion used in M5 competition ############

def spl(y,act,metodo,steps):
    u=[0.75,0.835,0.975,0.995]
    A1=[[u[g]*(act[s]-metodo['upper'][s][g+1]) if metodo['upper'][s][g+1]<=act[s] else (1-u[g])*(metodo['upper'][s][g+1]-act[s]) for s in range(steps)] for g in range(4)]
    u=[0.25,0.165,0.025,0.005]
    A2=[[u[g]*(act[s]-metodo['lower'][s][g+1]) if metodo['lower'][s][g+1]<=act[s] else (1-u[g])*(metodo['lower'][s][g+1]-act[s]) for s in range(steps)] for g in range(4)]
    A3=[[.5*(act[s]-metodo['upper'][s][0]) if metodo['upper'][s][0]<=act[s] else .5*(metodo['upper'][s][0]-act[s]) for s in range(steps)]]
    SPL=A1+A2+A3
    return mean([mean(SPL[k])/MeanAbsD(y) for k in range(len(SPL))])

################# ARMA prediction functions ##############################

######## This reproduce the results as in Sbrana & Babai 2026 ##############
def NNarma(y,steps):
    p1=.5; p2=.67; p3=.95; p4=.99; 
    s=7; cma=['NA']*len(y) # I create a list with the same length of y
    # I fill the values of cma (centered moving average) starting at 3 (i.e. position 4)
    for g in range(len(y)-s+1):    cma[g+3]=sum([h/s for h in y[g:(g+s)]])    
    residuals=[y[i]/cma[i] if cma[i]!="NA" and cma[i]!=0 else "NA" for i in range(len(cma))]
    sfactors=[mean([residuals[h] for h in range(w,len(y),s) if residuals[h]!='NA']) for w in range(s)]    
    sfactout=(sfactors*(len(y)))[len(y):(len(y)+steps)];div=(sfactors*(len(y)))[:len(y)]
    if min(sfactors)>0:    y=[y[f]/div[f] for f in range(len(y))]
    def ARMAg(para):
        phi=1-mm.exp(-abs(para[0]));theta=-phi*(1-mm.exp(-abs(para[1])));co=abs(para[2])
        m=0;v=y[0];K=phi+theta;like=0
        for t in range(1,len(y)):
            m=phi*m+K*v
            v=y[t]-co-m
            like+=v*v
        return like    
    res = minimize(ARMAg, [1,1,1]).x; res=res.tolist();
    phi=1-mm.exp(-abs(res[0]));theta=-phi*(1-mm.exp(-abs(res[1])));co=abs(res[2])
    m=0;v=[y[0]];K=phi+theta;
    for t in range(1,len(y)):
        m=phi*m+K*v[-1]
        v+=[y[t]-co-m]
    mf=[phi*m+K*v[-1]];
    for s in range(1,steps): mf+=[phi*mf[s-1]]
    fo=[f+co for f in  mf]; fout=var(v)    
    if min(sfactors)>0:  fo=[fo[f]*sfactout[f] for f in range(len(fo))] 
    Interv=[];Interv+=[fout];
    for j in range(2,steps+1): Interv+=[Interv[-1]+K**2*phi**(2*(j-2))*fout]
    lower=[[fo[i]]+[zero(fo[i]-qnorm((1+u)/2)*mm.sqrt(Interv[i])) for u in [p1,p2,p3,p4]] for i in range(len(fo))]
    upper=[[fo[i]]+[zero(fo[i]+qnorm((1+u)/2)*mm.sqrt(Interv[i])) for u in [p1,p2,p3,p4]] for i in range(len(fo))]
  
    return {'mean':fo,'lower':lower,'upper':upper}


############ SARMA(1,1)  ##############


def ARMAse(para):
    phi1=1-mm.exp(-abs(para[0]));phi7=1-mm.exp(-abs(para[1])); theta1=-phi1*(1-mm.exp(-abs(para[2]))); theta7=-phi7*(1-mm.exp(-abs(para[3])))             
    n = len(y);   Tr=[[0]*8 for i in range(8)];
    for j in range(1,8): Tr[j-1][j]=1
    Tr[0][0]=phi1;Tr[6][0]=phi7;Tr[7][0]=-phi1*phi7;K=[0]*8;K[0]=phi1+theta1;K[6]=phi7+theta7;K[7]=-phi1*phi7+theta1*theta7
    Tr = np.array(Tr);   K=[0]*8;K[0]=phi1+theta1;K[6]=phi7+theta7;K[7]=-phi1*phi7+theta1*theta7;  K = np.array(K)    
    H = np.array([1, 0, 0, 0, 0, 0, 0, 0]);  x = np.zeros((n, 8));  e = np.zeros(n);
    x[0] = np.array([0]*8)
    e[0] = y[0]; like=0
    for t in range(1, n):
        x[t] = Tr @ x[t-1] + K * e[t-1] 
        e[t] = y[t] - H @ x[t]          
        like+=e[t]*e[t]
    
    return like

def SARMA(y,steps):        
    #a=1;     t=steps*a
    #while t<(len(y)-1):
    #    t+=1
    #    if sum(y[(t-a*steps):t])==0: y=y[:(t-a*steps)]+y[t:]; t=a*steps
    p1=.5; p2=.67; p3=.95; p4=.99; co=mean(y);y=[j-co for j in y]        
    res = minimize(ARMAse, [1,1,1,1],method='L-BFGS-B').x; res=res.tolist();
    phi1=1-mm.exp(-abs(res[0]));phi7=1-mm.exp(-abs(res[1]));theta1=-phi1*(1-mm.exp(-abs(res[2])));theta7=-phi7*(1-mm.exp(-abs(res[3])))
    n = len(y);  Tr=[[0]*8 for i in range(8)]
    for j in range(1,8): Tr[j-1][j]=1
    Tr[0][0]=phi1;Tr[6][0]=phi7;Tr[7][0]=-phi1*phi7;K=[0]*8;K[0]=phi1+theta1;K[6]=phi7+theta7;K[7]=-phi1*phi7+theta1*theta7
    Tr = np.array(Tr);  K=[0]*8;K[0]=phi1+theta1;K[6]=phi7+theta7;K[7]=-phi1*phi7+theta1*theta7; K = np.array(K);  H = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    x = np.zeros((n, 8)); e = np.zeros(n);    x[0] = np.array([0]*8);   e[0] = y[0] 

    for t in range(1, n):
        x[t] = Tr @ x[t-1] + K * e[t-1]   
        e[t] = y[t] - H @ x[t]            

    xt=Tr@x[t]+K*e[t]
    mf=[float(co+H@xt)];A=Tr[:];
    for s in range(1,steps):
        mf+=[float(co+H@(A@xt))];A=mp(Tr,A)[:]; 
    fout=var(y[-2*steps:])
    Interv=[fout];A=identity(8)
    for j in range(1,steps):
        p=mp(mp(A,mp(T(K),K)),T(A))
        Interv+=[Interv[-1]+fout*p[0][0]];
        A=mp(Tr,A)[:]
    
    lower=[[mf[i]]+[zero(mf[i]-qnorm((1+u)/2)*mm.sqrt(Interv[i])) for u in [p1,p2,p3,p4]] for i in range(len(mf))]
    upper=[[mf[i]]+[zero(mf[i]+qnorm((1+u)/2)*mm.sqrt(Interv[i])) for u in [p1,p2,p3,p4]] for i in range(len(mf))]
  
    return {'mean':mf,'lower':lower,'upper':upper}

def ARMAGARCH(y,steps):
    
    a=1
    t=a*steps
    while t<(len(y)-1):
        t+=1
        if sum(y[(t-a*steps):t])==0: y=y[:(t-a*steps)]+y[t:]; t=a*steps
    s=7; cma=['NA']*len(y)
    for g in range(len(y)-s+1):
        cma[g+3]=sum([h/s for h in y[g:(g+s)]])    
    residuals=[y[i]-cma[i] if cma[i]!="NA" else "NA" for i in range(len(cma))]
    sfactors=[mean([residuals[h] for h in range(w,len(y),s) if residuals[h]!='NA']) for w in range(s)]    
    sfactout=(sfactors*(len(y)))[len(y):(len(y)+steps)];div=(sfactors*(len(y)))[:len(y)]
    y=[y[f]-div[f] for f in range(len(y))]
    co=mean(y); y=[i-co for i in y] 
    
    def ARMAg(para):
        phi=(1-mm.exp(-abs(para[0])));theta=-phi*(1-mm.exp(-abs(para[1])));beta=1*(1-mm.exp(-abs(para[2])));alpha=beta*(1-mm.exp(-abs(para[3])));cc=abs(para[4]);
        m=0;v=y[0];K=phi+theta;like=0;f=var(y)
        for t in range(1,len(y)):
           m=phi*m+K*v
           v=y[t]-m
           like+=.5*mm.log(2*mm.pi+1)+.5*(mm.log(f)+(v*v/f))
           f=cc+alpha*(v**2)+beta*f           
        
        return like    
    res = minimize(ARMAg, [2,1,2,.2,.01],method='L-BFGS-B').x; res=res.tolist();
    phi=(1-mm.exp(-abs(res[0])));theta=-phi*(1-mm.exp(-abs(res[1])));beta=1*(1-mm.exp(-abs(res[2])));alpha=beta*(1-mm.exp(-abs(res[3])));cc=abs(res[4]);
    #print(round(alpha,3),round(beta,3))
    m=[0];v=y[0];K=phi+theta;f=[var(y)]
    for t in range(1,len(y)):
        m+=[phi*m[t-1]+K*v]
        v=y[t]-m[t]
        f+=[cc+alpha*(v**2)+beta*f[-1]]
        #else: f+=[f[-1]]
    mf=[phi*m[-1]+K*v];
    for s in range(1,steps): mf+=[phi*mf[s-1]]
    fo=[g+co for g in  mf]; fout=f[-1]
    fo=[fo[g]+sfactout[g] for g in range(len(fo))] 
    Interv=[];Interv+=[fout]; p1=.5; p2=.67; p3=.95; p4=.99; 
    for j in range(2,steps+1): Interv+=[Interv[-1]+K**2*phi**(2*(j-2))*fout]
    lower=[[fo[i]]+[zero(fo[i]-qnorm((1+u)/2)*mm.sqrt(Interv[i])) for u in [p1,p2,p3,p4]] for i in range(len(fo))]
    upper=[[fo[i]]+[zero(fo[i]+qnorm((1+u)/2)*mm.sqrt(Interv[i])) for u in [p1,p2,p3,p4]] for i in range(len(fo))]
    
    return {'mean':fo,'lower':lower,'upper':upper}

### Run the M5 competition using 2 competitors comparing WRMSSE and spl ###
WRMSSE1=[];WRMSSE2=[]
SPL1=[];SPL2=[]
J=0;ALL=[]
steps=28

for good in range(30490): 
  y=L12[f'{good}']['data'][:-steps]
  act=L12[f'{good}']['data'][-steps:];
  a=0;w=L12[f'{good}']['w']
  while y[a]==0:a+=1 
  y=y[a:]
  method1=ARMAGARCH(y,steps); 
  method2=ARMAGARCHz(y,steps); 
  err1=[act[g]-method1['mean'][g] for g in  range(len(method1['mean']))]
  err2=[act[g]-method2['mean'][g] for g in  range(len(method2['mean']))]
  SPL1+=[spl(y,act,method1,steps)*w];SPL2+=[spl(y,act,method2,steps)*w]
  WRMSSE1+=[mm.sqrt(mean([e**2 for e in err1])/mean([g**2 for g in diff(y)]))*w]
  WRMSSE2+=[mm.sqrt(mean([e**2 for e in err2])/mean([g**2 for g in diff(y)]))*w]
  ALL+=[[sum(WRMSSE1)/sum(WRMSSE2),sum(SPL1)/sum(SPL2)]]; J+=1
  print(ALL[-1],J)