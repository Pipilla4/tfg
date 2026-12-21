import qutip as qt
import matplotlib.pyplot as plt
import numpy as np

beta = 0.5


Work1 = []
Work2 = []
W0 = -1/2 + np.log(2*np.cosh(beta/2))/beta

Bs = np.linspace(0.01, 1, 50)

for B in Bs:
    # S
    w_S=1
    H_S = w_S*qt.sigmaz()/2
    state_S =  (-beta * H_S).expm()
    state_S = state_S / state_S.tr()

    # A
    w_A=1
    H_A = w_A*qt.sigmaz()/2
    state_A =  (-beta * H_A).expm()
    state_A = state_A / state_A.tr()

    
    H_B = B * qt.sigmax()/2
    #interaction
    g = B
    H_int = g/2 * (qt.tensor(qt.sigmax(), qt.sigmax())+ qt.tensor(qt.sigmay(), qt.sigmay()) + qt.tensor(qt.sigmaz(), qt.sigmaz()))
    H0 = qt.tensor(H_S, qt.qeye(2)) + qt.tensor(qt.qeye(2), H_A+H_B)

    t = np.pi/g  
    H_SA = H0 + H_int
    U_SA = (-1j * H_SA * t).expm()

    # evolution
    SAstate = U_SA * qt.tensor(state_S, state_A) * U_SA.dag()

    Sstate_final = SAstate.ptrace(0)
    W = qt.entropy_relative(Sstate_final, state_A)/beta
    Work1.append(W)

for B in Bs:
    # S
    w_S=1
    H_S = w_S*qt.sigmaz()/2
    #state_S =  (-beta * H_S).expm()
    #state_S = state_S / state_S.tr()
    state_S = qt.Qobj([[0, 0], [0, 1]])

    # A
    w_A=1
    H_A = w_A*qt.sigmaz()/2
    state_A =  (-beta * H_A).expm()
    state_A = state_A / state_A.tr()

    
    H_B = B * qt.sigmax()/2
    #interaction
    g = B
    H_int = g/2 * (qt.tensor(qt.sigmax(), qt.sigmax())+ qt.tensor(qt.sigmay(), qt.sigmay()) + qt.tensor(qt.sigmaz(), qt.sigmaz()))
    H0 = qt.tensor(H_S, qt.qeye(2)) + qt.tensor(qt.qeye(2), H_A+H_B)

    t = np.pi/g  
    H_SA = H0 + H_int
    U_SA = (-1j * H_SA * t).expm()

    # evolution
    SAstate = U_SA * qt.tensor(state_S, state_A) * U_SA.dag()

    Sstate_final = SAstate.ptrace(0)
    W = qt.entropy_relative(Sstate_final, state_A)/beta
    Work2.append(W-W0)

plt.plot(Bs, Work1,'^', label='Sequential optimization')
plt.plot(Bs, Work2,'o', label='Joint optimization')
plt.xlabel(r'$g/\omega$',size=10)
plt.ylabel(r'$\frac{W}{\hbar\omega}$',rotation=0,size=15,labelpad=15)
plt.xlim(0, 1)
plt.tick_params(axis='both', direction='in', top=True, right=True)
plt.legend()
plt.show()