import qutip as qt
import matplotlib.pyplot as plt
import numpy as np

beta = 1
steps = 100

#Setup
P0 = qt.basis(2,0).proj()
P1 = qt.basis(2,1).proj()
Psum = qt.Qobj([[1, 1], [1, 1]])/2
Pr = qt.Qobj([[1, -1j], [1j, 1]])/2
projectors = [P0, P1, Psum, Pr]

Lambda = [[P0], [P1], [Psum], [Pr]]

# S
w_S=1
H_S = w_S*qt.sigmaz()/2
state_S = qt.qeye(2) / 2
# M
w_M=1
H_M = w_M*qt.sigmaz()/2
state_M =  (-beta * H_M).expm()
state_M = state_M / state_M.tr()
# A
w_A=1
H_A = w_A*qt.sigmaz()/2
state_A =  (-beta * H_A).expm()
state_A = state_A / state_A.tr()
#interaction
g=0.2
H_int = g/2 * (qt.tensor(qt.sigmax(), qt.sigmax())+ qt.tensor(qt.sigmay(), qt.sigmay()) + qt.tensor(qt.sigmaz(), qt.sigmaz()))
H0 = qt.tensor(H_S, qt.qeye(2), qt.qeye(2)) + qt.tensor(qt.qeye(2), H_M, qt.qeye(2))+ qt.tensor(qt.qeye(2), qt.qeye(2), H_A)

tau1 = 0.2
H_SM = H0 + qt.tensor(H_int, qt.qeye(2))
U_SM = (-1j * H_SM * tau1).expm()

tau2 = 0.2
H_MA = H0 + qt.tensor(qt.qeye(2), H_int)
U_MA = (-1j * H_MA * tau2).expm()


# evolution
for k in range(4):
    SMstate = qt.tensor(projectors[k], state_M)
    for n in range(steps):
        SMAstate = U_SM * qt.tensor(SMstate, state_A) * U_SM.dag()
        SMAstate = U_MA * SMAstate * U_MA.dag()
        SMstate = SMAstate.ptrace([0,1])
        Lambda[k].append(SMstate.ptrace(0))


#Base Lambda[x], x=1,X,Y,Z
for k in range(4):
    Lambda[k] = np.array(Lambda[k])
Base1 = Lambda[0]+Lambda[1]
BaseX = 2*Lambda[2]-Base1
BaseY = 2*Lambda[3]-Base1
BaseZ = Lambda[0]-Lambda[1]


def mat2vec(mat):
    return np.array([(qt.sigmax()*mat).tr(), (qt.sigmay()*mat).tr(), (qt.sigmaz()*mat).tr()])

def vec2mat(vec):
    return (qt.qeye(2)+vec[0]*qt.sigmax() + vec[1]*qt.sigmay() + vec[2]*qt.sigmaz())/2

def evolution(mat0):
    r0 = mat2vec(mat0)
    return (Base1+r0[0]*BaseX+r0[1]*BaseY+r0[2]*BaseZ)/2

#Representació de vectors
c = np.array([[((qt.sigmax()*Base1[n]).tr()).real,
               ((qt.sigmay()*Base1[n]).tr()).real,
               ((qt.sigmaz()*Base1[n]).tr()).real]
              for n in range(steps+1)]) / 2
M = np.array([
    [[((qt.sigmax()*BaseX[n]).tr()).real, ((qt.sigmax()*BaseY[n]).tr()).real, ((qt.sigmax()*BaseZ[n]).tr()).real],
     [((qt.sigmay()*BaseX[n]).tr()).real, ((qt.sigmay()*BaseY[n]).tr()).real, ((qt.sigmay()*BaseZ[n]).tr()).real],
     [((qt.sigmaz()*BaseX[n]).tr()).real, ((qt.sigmaz()*BaseY[n]).tr()).real, ((qt.sigmaz()*BaseZ[n]).tr()).real]]
    for n in range(steps+1)]) / 2

#Lambda_n,n-1
def jump(mat0,n):
    r = mat2vec(mat0)
    r0 = np.linalg.solve(M[n-1], r-c[n-1])
    rn = M[n] @ r0 + c[n]
    return vec2mat(rn)

#pasar de base de projectors a base caònica
BtoC = np.column_stack([P0.full().flatten(), P1.full().flatten(), Psum.full().flatten(), Pr.full().flatten()])
CtoB = np.linalg.inv(BtoC)

jump_matrices = np.array([
    np.column_stack([
        jump(projectors[i], n).full().flatten()
        for i in range(4)
    ]) @ CtoB
    for n in range(1, steps+1)
])


#methods 2
state = qt.qeye(2)/2

E = [qt.expect(H_S, evolution(state)[n]).real for n in range(steps+1)]
DifE = [E[n+1]-E[n] for n in range(steps)]

Nq = [-1+qt.expect(qt.basis(2,0).proj(), evolution(state)[n]).real*(np.abs(jump_matrices[n,0,0])+np.abs(jump_matrices[n,3,0]))+
      qt.expect(qt.basis(2,1).proj(), evolution(state)[n]).real*(np.abs(jump_matrices[n,0,3])+np.abs(jump_matrices[n,3,3]))
       for n in range(steps)]

maxentangledket = (qt.tensor(qt.basis(2,0), qt.basis(2,0)) + qt.tensor(qt.basis(2,1), qt.basis(2,1))).unit()
maxentangledstate = qt.ket2dm(maxentangledket)
maxentangledvec = maxentangledstate.full().flatten()

gs = []
for n in range(steps):
    choi_terms = []
    for i in range(2):
        for j in range(2):
            prod = np.asarray(jump_matrices[n] @ qt.basis(4, 2 * i + j).full()).reshape((2, 2))
            op_ij = qt.basis(2, i) * qt.basis(2, j).dag()  # |i><j| (no el bra-ket invertit)
            choi_terms.append(qt.tensor(qt.Qobj(prod, dims=[[2], [2]]), op_ij))
    choi_state = sum(choi_terms) / 2
    gn = choi_state.norm("tr") - 1
    gs.append(gn)


xax =list(range(1,steps+1))

plt.plot(xax,jump_matrices[:,0,3].real,marker='s',color="#36A344",linestyle='dashed',label=r'$b$',alpha=0.6)
plt.plot(xax,-jump_matrices[:,3,0].real,marker='.',color="#C24656",linestyle='dashed',label=r'$a-1$',alpha=0.6)
#plt.plot(jump_matrices[:,0,1].real,label='0')
bicho = [np.abs(jump_matrices[n,1,1])**2-jump_matrices[n,0,0]*jump_matrices[n,3,3] for n in range(steps)]
plt.plot(xax,bicho,marker='d',color="#3936CC",linestyle='dashed',label=r'$|c|^2-a(1-b)$',alpha=0.6)

plt.plot(xax,gs,marker='.',color="#000000",linestyle='dotted',label=r'$g_n$',alpha=0.6)
plt.plot(xax,Nq,marker='^',color="#7A5620",linestyle='dotted',label=r'$N_q$',alpha=0.6)
plt.plot(xax,DifE,marker='v',color="#29BEB7",linestyle='dashed',label=r'$\langle E_S\rangle/\omega_S$',alpha=0.6)


plt.xlim(1, steps)
plt.xlabel('Steps',fontsize=12)
plt.grid(alpha=0.5)
plt.tick_params(axis="both", labelsize=14)
plt.legend(fontsize=12)
plt.show()