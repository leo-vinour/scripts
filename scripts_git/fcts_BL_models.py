import numpy as np
import fcts_kepert_model as kep

def U_rad(theta,r,V,Ut,K,C,fcor):
    return np.sqrt(kep.u_BL(theta,r,V,Ut,K,C,fcor)**2+kep.v_BL(theta,r,V,Ut,K,C,fcor)**2).mean(axis=1)