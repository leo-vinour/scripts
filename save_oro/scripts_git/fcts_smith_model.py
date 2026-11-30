import numpy as np
import fcts_vickery_model as vic
import fcts_param_models as parmod

def I(r, v, fcor):
    
    dr   = np.unique(np.diff(r))[0] # meters
    ksi  = 2 * v / r + fcor
    zeta = np.gradient(v, dr) + v / r + fcor
    
    return np.sqrt(ksi * zeta)

def delta(K, i):
    return np.sqrt(2 * K / i)

def nu(v, Cd, delta, K):
    return Cd * v * delta / K

def a1(nu):
    
    num = - nu * (nu + 1)
    den = 2 * nu ** 2 + 3 * nu + 2
    
    return (num / den)

def a2(nu):
    
    num = nu
    den = 2 * nu ** 2 + 3 * nu + 2
    
    return (num / den)

def v_prime(r, v, z, fcor, Cd, K):
    
    i = vic.I(r, v, fcor)
    d = delta(K, i)
    n = nu(v, Cd, d, K)
    
    return v * np.exp(-z/d)*(a1(n)*np.cos(z/d)+a2(n)*np.sin(z/d))

def ki(r, v, fcor):
    
    dr   = np.unique(np.diff(r))[0] # meters
    ksi  = 2 * v / r + fcor
    zeta = np.gradient(v, dr) + v / r + fcor
    
    return np.sqrt(ksi / zeta)

def U(r, V, z, lat, fred):
    
    V10 = V*fred
    fcor = parmod.coriolis(lat)
    Cd = vic.Cd(r,V10)
    K=50.
    i = vic.I(r, V, fcor)
    d = delta(K, i)
    n = nu(V, Cd, d, K)
    
    return - ki(r, V, fcor) * V * np.exp(-z/d)*(a2(n)*np.cos(z/d) - a1(n)*np.sin(z/d))

def V(r, z, V, lat, fred):
    
    V10 = V*fred
    fcor = parmod.coriolis(lat)
    Cd = vic.Cd(r,V10)
    K=50.
    i = I(r, V, fcor)
    d = delta(K, i)
    n = nu(V, Cd, d, K)
    
    return V + v_prime(r,V,z,fcor,Cd,K)
