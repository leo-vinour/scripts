import numpy as np
import fcts_param_models as parmod

def I(r,V,f):
    return (np.sqrt(f+2*V/r)*(f+V/r+np.gradient(V)/np.gradient(r)))

def H_BL(r,V,f):
    # regression from Vickery et al., 2008 #
    return 343.7+0.26/I(r,V,f)

def Cd(r,V10):
    Cd = r*0.
    Cd[V10<25] = 0.0005+(0.002-0.0005)*V10[V10<25]/25 
    Cd[V10>25] = 0.002
    Cd_r = (0.0881*r+17.66)*0.0001
    return np.min((Cd,Cd_r),axis=0)

def ustar(Cd,V10):
    rho = 1.15
    return np.sqrt(rho*Cd*V10**2)

def U(r,z,V,lat,fred):

    V10 = V*fred
#     k = 0.4
#     a = 0.4
#     n=2.
#     z0 = 0.002
#     f = parmod.coriolis(lat)
    
#     Usfc = ustar(Cd(r,V10),V10)/k*(np.log(z/z0)-a*(z/H_BL(r,V,f))**n)
    
#     #Usfc = Usfc.where(np.abs(Usfc.differentiate(coord='r'))<100,np.nan)
#     Usfc = Usfc.where((Usfc<0)|(Usfc>V.max()))
    # return Usfc
    return V10