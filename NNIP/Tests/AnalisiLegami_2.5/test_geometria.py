from analisi import geom,edgekey,anelli,metriche,np,Counter
from itertools import product
def cicli(x,L,rc):
    v,d,img=geom(np.array(x),L)
    return Counter(map(len,anelli(edgekey(d<rc,img),len(v))))
a=np.arange(3)*2*np.pi/3
assert metriche(np.stack([np.cos(a),np.sin(a),np.zeros(3)],axis=1))[0]<1e-10
assert abs(metriche(np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]))[1]-1)<1e-10
assert cicli([[.1,.1,0],[.9,.1,0],[0,.3,0]],1,.25)=={3:1}
assert not cicli([[0,0,0],[.33,0,0],[.66,0,0]],1,.37)
assert cicli([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],10,1.5)=={4:1}
assert cicli([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0]],10,2.1)=={3:4}
# Supercella di diamante 2x2x2 con i primi vicini a sqrt(3)/4
b=np.array([[0,0,0],[0,.5,.5],[.5,0,.5],[.5,.5,0]])
x=np.vstack([np.vstack([b,b+.25])+t for t in product(range(2),repeat=3)])
cycles=cicli(x,2,.5)
print('Diamante',cycles)
assert cycles[6]==128 and not sum(cycles[i] for i in [3,4,5])
print('Test superati')
