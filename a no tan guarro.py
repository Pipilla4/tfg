import qutip as qt
import matplotlib.pyplot as plt
import numpy as np

beta = 1
B = 0.2
phis = np.linspace(0, 2*np.pi, 100)
thetas = np.linspace(0, np.pi, 100)

w_S=1
H_S = w_S*qt.sigmaz()/2
w_A=1
H_A = w_A*qt.sigmaz()/2

# A
state_A =  (-beta * H_A).expm()
state_A = state_A / state_A.tr()

gamma=state_A

H_B = qt.tensor(qt.qeye(2), B * qt.sigmax()/2)
#interaction
g = B
H_int = g/2 * (qt.tensor(qt.sigmax(), qt.sigmax())+ qt.tensor(qt.sigmay(), qt.sigmay()) + qt.tensor(qt.sigmaz(), qt.sigmaz()))

H0 = qt.tensor(H_S, qt.qeye(2)) + qt.tensor(qt.qeye(2), H_A)



H_SA = H0 + H_int

swap = (-1j*H_SA * np.pi/2/g).expm()
X_A = (-1j*H_B * np.pi/B).expm()
def SWAP(rho):
    return swap * rho * swap.dag()
def NOT(rho):
    return X_A * rho * X_A.dag()
#def NOT(rho):
#    return qt.tensor(qt.qeye(2), qt.sigmax()) * rho * qt.tensor(qt.qeye(2), qt.sigmax())

def bloch_state(theta, phi):
    return (
        qt.ket2dm(
        np.cos(theta/2) * qt.basis(2, 0)
        + np.exp(1j*phi) * np.sin(theta/2) * qt.basis(2, 1)
    ))

#sequential optimization
# S
state_S =  (-beta * H_S).expm()
state_S = state_S / state_S.tr()

# evolution
SAstate = SWAP(NOT(SWAP(qt.tensor(state_S, state_A))))


Sstate_final = SAstate.ptrace(0)
Wseq = qt.entropy_relative(Sstate_final, state_A)/beta

#joint optimization

Wjoint = []
for theta in thetas:
    W_theta = []
    for phi in phis:
        # S
        state_S =  bloch_state(theta, phi)
        
        # evolution
        SAstate = SWAP(NOT(SWAP(qt.tensor(state_S, state_A))))

        Sstate_final = SAstate.ptrace(0)
        Winvestment = qt.entropy_relative(state_S, state_A)/beta
        W = qt.entropy_relative(Sstate_final, state_A)/beta
        W_theta.append(W - Winvestment)

    Wjoint.append(W_theta)

def rotated_state(phi):
    rot_operator = np.cos(phi/2)*qt.qeye(2)+1j*np.sin(phi/2)*qt.sigmax()
    return rot_operator * gamma * rot_operator.dag()

Wjoint2 = []
for phi in phis:
    # S
    state_S =  rotated_state(phi)
    
    # evolution
    SAstate = SWAP(NOT(SWAP(qt.tensor(state_S, state_A))))
    Sstate_final = SAstate.ptrace(0)

    Winvestment = qt.entropy_relative(state_S, state_A)/beta
    W = qt.entropy_relative(Sstate_final, state_A)/beta
    Wjoint2.append(W - Winvestment)


print(Wseq)

Wjoint_flat = np.array(Wjoint2).flatten()
print(max(Wjoint_flat))

matriu = np.array(Wjoint)
row, col  = np.unravel_index(np.argmax(matriu), matriu.shape)
print('max joint optimization: W = {}, theta = {}, phi = {}'.format(matriu[row, col], thetas[row], phis[col]))

for i in [0, 25, 50, 75, 99]:
    plt.plot(phis, Wjoint[i], label=r'$\theta={}$'.format(round(thetas[i], 2)))

plt.plot(phis, Wjoint2, '.',color="#1eb1a9", label=r'Rotated thermal state')

plt.hlines(Wseq, 0, 2*np.pi, colors='k', linestyles='dashed', label=r'Sequential optimization')

plt.xlabel(r'$\phi$',size=10)
plt.ylabel(r'$\frac{W}{\hbar\omega}$',rotation=0,size=15,labelpad=15)
plt.xlim(0, 2*np.pi)
plt.tick_params(axis='both', direction='in', top=True, right=True)
plt.legend()
plt.show()