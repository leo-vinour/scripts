import numpy as np
import xarray as xr

def coriolis(lat):
    '''Absolute vorticity.
    Latitude must be in degrees.'''
    Omega = 7.2921e-5                            # Earth rotation vector
    fcor  = 2 * Omega * np.sin(lat * np.pi / 180) # Coriolis parameter at 20° latitude and assuming it's constant 
    return fcor

def rankine(r,Rmax,Vmax,Vmin,x):
    '''We assume V = alpha * r inside and V * r ^ x = alpha outside'''
    alpha = (Vmax-Vmin)/Rmax
    V = r * 0.
    Vin = Vmin + alpha * r
    Vou = Vmin + (alpha * Rmax) * (Rmax ** x) / (r ** x)
    V[r <=Rmax] = Vin[r <=Rmax]
    V[r > Rmax] = Vou[r > Rmax]
    return V

def hoB(Rmax,Vmax,lat,Pin):
    Pout = 101300
    fcor = coriolis(lat)
    rho = 1.15
    # central pressure parameterized based on Knaff and Zehr, 2006 #
    S=1.
    dP = (Pout-Pin)
    # B regression is based on Vickery and Wadhera, 2008 #
    Rd = 287.
    Ts = 28
    A = Rmax*fcor/np.sqrt(2*Rd*Ts*np.log(1+dP/(Pin*np.exp(1))))
    B = 1.7642-1.2098*np.sqrt(A)
    return B

def slosh1973(r,Rmax,Vmax,Vmin,q):
    
    '''From Jelesnianski et al., 1973 - modified version as used by Murty et al., 2016'''
    V = (Vmax-Vmin)*(2*Rmax*r/(Rmax**2+r**2))**q+Vmin
    V[np.isnan(V)] = 0.

    return V

def holland1980(r, Rmax, Vmax, lat, Pin, B):
    
    '''We assume that rho is constant and equals 1.15 kg.m-3'''
    
    Pout = 101300
    rho = 1.15
    fcor = coriolis(lat)
    dP = max((Pout-Pin),0.01)
    V = r * 0.
    V =  - fcor*r/2 + np.sqrt( (fcor*r/2)**2 + dP*B/rho * (Rmax/r)**B * np.exp(-(Rmax/r)**B) )
    V[0] = V[1]
    V[np.isnan(V)] = 0.
    
    return V*Vmax/V.max()

def holland1980_vmin(r, Rmax, Vmax, lat, Vmin, Pin, B):
    
    '''We assume that rho is constant and equals 1.15 kg.m-3'''
    
    Pout = 101300
    rho = 1.15
    fcor = coriolis(lat)
    dP = max((Pout-Pin),0.01)
    V = r * 0.
    V = Vmin + (Vmax-Vmin)/Vmax * (- fcor*r/2 + np.sqrt( (fcor*r/2)**2 + dP*B/rho * (Rmax/r)**B * np.exp(-(Rmax/r)**B) ))
    V[0] = V[1]
    V[np.isnan(V)] = 0.

    return V*Vmax/V.max()

def demaria1987(r,Rmax,Vmax,Vmin,b):
    
    ''' From DeMaria et al., 1987 '''
    V = Vmin+r*(Vmax-Vmin)/Rmax*np.exp((1-(r/Rmax)**b)/b)
    V[np.isnan(V)] = 0.
    return V

def willoughby2006(r,Rmax,Vmax,Vmin,X1,n):
        
    rkm = r
    Rmaxkm = Rmax
    V = r * 0.
    Vinf = (Vmax - Vmin) * ((rkm / Rmaxkm) ** n) + Vmin
    Vsup = (Vmax-Vmin) * np.exp((-1.) * ((rkm - Rmaxkm) / X1)) + Vmin
    V[r <=Rmax] = Vinf[r <=Rmax]
    V[r > Rmax] = Vsup[r > Rmax]
    V[np.isnan(V)] = 0.

    return V

def chavas2015(r,Rmax,Vmax,lat,Vmin,alpha,ck_cd):

    ''' inner-core radial model from Chavas et al., 2015 '''

    f = coriolis(lat)
    Mm = Rmax*(Vmax-Vmin)+1./2*f*Rmax**2
    r_rm = r/Rmax
    inds_lower = np.where((r_rm>0.) & (r_rm<1.))
    V_chav = 1/r*(Mm*(2*(r_rm)**2/(2-ck_cd+ck_cd*(r_rm)**2))**(1/(2-ck_cd))-1./2*f*r**2)+Vmin
    V_chav[inds_lower]=Vmin+(Vmax-Vmin)/Vmax*V_chav[inds_lower]*r_rm[inds_lower]**alpha
    V_chav[V_chav<0] = np.nan
    V_chav[0] = 0
    V_chav[np.isnan(V_chav)] = 0.
    
    return V_chav

def wood2013(r,Rmax,Vmax,Vmin,eta,lda,kap):
    
    ''' From Wood et al., 2013 '''
    
    rho = r/Rmax
    if eta<kap:
        eta=kap+0.01*kap
    phi = eta**lda*rho**kap/(eta-kap+kap*rho**(eta/lda))**lda
    V = Vmin+(Vmax-Vmin)*phi
    V[np.isnan(V)] = 0.
    
    return V

def loridan2015(r,Rmax,Vmax,Vmin,X1,Y1,n):
    
    ''' from Loridan et al., 2014 '''
    
    rkm = r
    Rmaxkm = Rmax
    V = r * 0.
    Vinf = (Vmax - Vmin) * ((rkm / Rmaxkm) ** n) * np.exp((n - Rmaxkm / X1) * (1 - rkm / Rmaxkm)) + Vmin
    Vsup = (Vmax - Vmin) * np.exp((-1.) * ((rkm - Rmaxkm) / X1) * (rkm / Rmaxkm) ** Y1) + Vmin
    V[r <=Rmax] = Vinf[r <=Rmax]
    V[r > Rmax] = Vsup[r > Rmax]
    V[np.isnan(V)] = 0.

    return V

def get_params_bounds(model,Rmax,Vmax,Vmin,Lat,V):
    
    if model=='Rankine':
        ### RANKINE ###

        param_names_rk = np.array(['Rmax','Vmax','Vmin','x'])
        bounding_factors_rk = np.array([0.,0.,0.5,5.])
        fg_params_rk=np.array([Rmax,Vmax,Vmin,0.8])
        fg_params_rk=np.array([Rmax,Vmax,Vmin,0.83])
        fg_bounds_rk = np.transpose(np.array([fg_params_rk-np.sign(fg_params_rk)*fg_params_rk*bounding_factors_rk,\
                              fg_params_rk+np.sign(fg_params_rk)*fg_params_rk*bounding_factors_rk]))
        fg_bounds_rk[param_names_rk=='Vmin'] = [0.,Vmax]
        fg_bounds_rk = np.transpose(fg_bounds_rk)
        fg_bounds_rk[1][fg_bounds_rk.std(axis=0)==0]=fg_bounds_rk[1][fg_bounds_rk.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_rk,fg_params_rk,fg_bounds_rk,bounding_factors_rk

    elif model=='SLOSH, 1966 (mod. exponent)':
        ### SLOSH 1973 ###

        param_names_sl = np.array(['Rmax','Vmax','Vmin','q'])
        bounding_factors_sl = np.array([0.,0.,0.5,6.])
        fg_params_sl = np.array([Rmax,Vmax,Vmin,1.])
        fg_params_sl = np.array([Rmax,Vmax,Vmin,2.41])
        fg_bounds_sl = np.transpose(np.array([fg_params_sl-np.sign(fg_params_sl)*fg_params_sl*bounding_factors_sl,\
                              fg_params_sl+np.sign(fg_params_sl)*fg_params_sl*bounding_factors_sl]))
        fg_bounds_sl[param_names_sl=='Vmin'] = [0.,Vmax]
        fg_bounds_sl = np.transpose(fg_bounds_sl)
        fg_bounds_sl[1][fg_bounds_sl.std(axis=0)==0]=fg_bounds_sl[1][fg_bounds_sl.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_sl,fg_params_sl,fg_bounds_sl,bounding_factors_sl

    elif model=='Holland, 1980 (no Vmin)':
        ### HOLLAND 1980 ###

        param_names_ho = np.array(['Rmax','Vmax','Lat','Pin','B'])
        bounding_factors_ho = np.array([0.01,0.05,0.01,0.01,5.])
        S=1.
        Pin_fg = (23.286-0.483*Vmax*1.944-(Vmax*1.944/24.254)**2-12.587*S-0.483*Lat)*100.+101300
        fg_params_ho = np.array([Rmax,Vmax,Lat,Pin_fg,hoB(Rmax,Vmax,Lat,Pin_fg)])
        fg_bounds_ho = np.transpose(np.array([fg_params_ho-np.sign(fg_params_ho)*fg_params_ho*bounding_factors_ho,\
                                              fg_params_ho+np.sign(fg_params_ho)*fg_params_ho*bounding_factors_ho]))
        #fg_bounds_ho[param_names_ho=='Pin'] = np.array([86000,101300])
        fg_bounds_ho[param_names_ho=='B'] = [0.1,5.]
        fg_bounds_ho = np.transpose(fg_bounds_ho)
        fg_bounds_ho[1][fg_bounds_ho.std(axis=0)==0] = fg_bounds_ho[1][fg_bounds_ho.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_ho,fg_params_ho,fg_bounds_ho,bounding_factors_ho

    elif model=='Holland, 1980':
        ### HOLLAND 1980 (with VMIN) ###

        param_names_hovmin = np.array(['Rmax','Vmax','Lat','Vmin','Pin','B'])
        bounding_factors_hovmin = np.array([0.01,0.01,0.01,0.01,0.01,5.])
        Pin_fg = (23.286-0.483*Vmax*1.944-(Vmax*1.944/24.254)**2-12.587-0.483*Lat)*100.+101300
        fg_params_hovmin = np.array([Rmax,Vmax,Lat,Vmin,Pin_fg,hoB(Rmax,Vmax,Lat,Pin_fg)])
        fg_bounds_hovmin = np.transpose(np.array([fg_params_hovmin-np.sign(fg_params_hovmin)*fg_params_hovmin*bounding_factors_hovmin,\
                              fg_params_hovmin+np.sign(fg_params_hovmin)*fg_params_hovmin*bounding_factors_hovmin]))
        #fg_bounds_hovmin[param_names_hovmin=='Pin'] = np.array([86000,101300])
        fg_bounds_hovmin[param_names_hovmin=='B'] = [0.1,5.]
        fg_bounds_hovmin[param_names_hovmin=='Vmin'] = [0.,Vmax]
        fg_bounds_hovmin = np.transpose(fg_bounds_hovmin)
        fg_bounds_hovmin[1][fg_bounds_hovmin.std(axis=0)==0] = fg_bounds_hovmin[1][fg_bounds_hovmin.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_hovmin,fg_params_hovmin,fg_bounds_hovmin,bounding_factors_hovmin

    elif model=='DeMaria et al., 1987':
        ### DEMARIA 1987 ###

        param_names_de = np.array(['Rmax','Vmax','Vmin','b'])
        bounding_factors_de = np.array([0.,0.,0.5,10.])
        fg_params_de=np.array([Rmax,Vmax,Vmin,0.63])
        fg_params_de=np.array([Rmax,Vmax,Vmin,1.42])
        fg_bounds_de = np.transpose(np.array([fg_params_de-np.sign(fg_params_de)*fg_params_de*bounding_factors_de,\
                              fg_params_de+np.sign(fg_params_de)*fg_params_de*bounding_factors_de]))
        fg_bounds_de[param_names_de=='Vmin'] = [0.,Vmax]
        fg_bounds_de[param_names_de=='b'] = [0.1,5.]
        fg_bounds_de = np.transpose(fg_bounds_de)
        fg_bounds_de[1][fg_bounds_de.std(axis=0)==0]=fg_bounds_de[1][fg_bounds_de.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_de,fg_params_de,fg_bounds_de,bounding_factors_de

    elif model=='Willoughby et al., 2006':
        ### WILLOUGHBY 2006 ###

        param_names_wi = np.array(['Rmax','Vmax','Vmin','X1','n'])
        bounding_factors_wi = np.array([0.,0.,0.5,5.,5.])
        fg_params_wi=np.array([Rmax,Vmax,Vmin,max(10.,270.5-4.78*Vmax+6.176*Lat),max(0.1,0.431+0.136*Vmax-0.006*Lat)])
        #fg_params_wi=np.array([Rmax,Vmax,Vmin,160,2.11])
        fg_bounds_wi = np.transpose(np.array([fg_params_wi-np.sign(fg_params_wi)*fg_params_wi*bounding_factors_wi,\
                              fg_params_wi+np.sign(fg_params_wi)*fg_params_wi*bounding_factors_wi]))
        fg_bounds_wi[param_names_wi=='Vmin'] = [0.,Vmax]
        fg_bounds_wi[param_names_wi=='n'] = [0.1,12.]
        fg_bounds_wi[param_names_wi=='X1'] = [10.,1000.]
        fg_bounds_wi = np.transpose(fg_bounds_wi)
        fg_bounds_wi[1][fg_bounds_wi.std(axis=0)==0]=fg_bounds_wi[1][fg_bounds_wi.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_wi,fg_params_wi,fg_bounds_wi,bounding_factors_wi

    elif model=='Wood et al., 2013':
        ### WOOD 2013 ###

        param_names_wo = np.array(['Rmax','Vmax','Vmin','eta','lda','kap'])
        bounding_factors_wo = np.array([0.,0.,0.5,5.,5.,5.])
        fg_params_wo=np.array([Rmax,Vmax,Vmin,2.,0.2,1.5])
        fg_params_wo=np.array([Rmax,Vmax,Vmin,3.39,0.6,2.3])
        fg_bounds_wo = np.transpose(np.array([fg_params_wo-np.sign(fg_params_wo)*fg_params_wo*bounding_factors_wo,\
                              fg_params_wo+np.sign(fg_params_wo)*fg_params_wo*bounding_factors_wo]))
        fg_bounds_wo[param_names_wo=='eta'] = [1.,15.]
        fg_bounds_wo[param_names_wo=='lda'] = [0.,1.]
        fg_bounds_wo[param_names_wo=='kap'] = [1.,15.]
        fg_bounds_wo[param_names_wo=='Vmin'] = [0.,Vmax]
        #fg_bounds_wo[param_names_wo=='eta'] = [0.,2.]
        fg_bounds_wo = np.transpose(fg_bounds_wo)
        fg_bounds_wo[1][fg_bounds_wo.std(axis=0)==0]=fg_bounds_wo[1][fg_bounds_wo.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_wo,fg_params_wo,fg_bounds_wo,bounding_factors_wo

    elif model=='Emanuel and Rotunno, 2011':
        ### CHAVAS 2015 ###

        param_names_ch = np.array(['Rmax','Vmax','Lat','Vmin','alpha','ck_cd'])
        bounding_factors_ch = np.array([0.,0.,0.01,0.5,5.,5.])
        fg_params_ch=np.array([Rmax,Vmax,Lat,Vmin,1.,0.00055*Vmax**2-0.0259*Vmax+0.763])
        #fg_params_ch=np.array([Rmax,Vmax,Lat,Vmin,0.68,1.45])
        fg_bounds_ch = np.transpose(np.array([fg_params_ch-np.sign(fg_params_ch)*fg_params_ch*bounding_factors_ch,
                              fg_params_ch+np.sign(fg_params_ch)*fg_params_ch*bounding_factors_ch]))
        fg_bounds_ch[1][fg_bounds_ch.std(axis=0)==0]=fg_bounds_ch[1][fg_bounds_ch.std(axis=0)==0]+1.
        fg_bounds_ch[param_names_ch=='Vmin'] = [0.,Vmax]
        fg_bounds_ch = np.transpose(fg_bounds_ch)
        fg_bounds_ch[1][fg_bounds_ch.std(axis=0)==0]=fg_bounds_ch[1][fg_bounds_ch.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_ch,fg_params_ch,fg_bounds_ch,bounding_factors_ch

    elif model=='Loridan et al., 2015':
        ### LORIDAN 2015 ###

        param_names_lo = np.array(['Rmax','Vmax','Vmin','X1','Y1','n'])
        bounding_factors_lo = np.array([0.,0.,0.5,5.,5.,5.])
        fg_params_lo=np.array([Rmax,Vmax,Vmin,270.5-4.78*Vmax+6.176*Lat,-0.55,0.431+0.136*Vmax-0.006*Lat])
        fg_params_lo=np.array([Rmax,Vmax,Vmin,max(10.,270.5-4.78*Vmax+6.176*Lat),-0.55,max(0.1,0.431+0.136*Vmax-0.006*Lat)])
        fg_bounds_lo = np.transpose(np.array([fg_params_lo-np.sign(fg_params_lo)*fg_params_lo*bounding_factors_lo,\
                              fg_params_lo+np.sign(fg_params_lo)*fg_params_lo*bounding_factors_lo]))
        fg_bounds_lo[param_names_lo=='Vmin'] = [0.,Vmax]
        fg_bounds_lo[param_names_lo=='Y1'] = [-0.56,-0.54]
        fg_bounds_lo[param_names_lo=='n'] = [0.1,12.]
        fg_bounds_lo[param_names_lo=='X1'] = [10.,1000.]
        fg_bounds_lo = np.transpose(fg_bounds_lo)
        fg_bounds_lo[1][fg_bounds_lo.std(axis=0)==0]=fg_bounds_lo[1][fg_bounds_lo.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_lo,fg_params_lo,fg_bounds_lo,bounding_factors_lo
    
    #fg_bounds[fg_bounds*np.sign(fg_params)<0] = 0.001*-fg_bounds[fg_bounds*np.sign(fg_params)<0]
    
    return param_names,fg_params,fg_bounds,bfs

def get_best_fit(r,V,f,params,bfs):
    param_ranges = [np.linspace(max(0,params[pk]-bfs[pk]),\
                                               params[pk]+bfs[pk],7)\
                                   for pk in range(0,len(params))]
    param_choices = xr.Dataset(data_vars=dict(param=(["n", "p"],np.array(np.meshgrid(*param_ranges)).T.reshape(-1,len(params)))))
    #fcts[k](r,*params)
    param_choices = xr.Dataset(data_vars=dict(param=(["n", "p"], np.unique(param_choices.param,axis=0))))
    print("NB of param. sets : "+str(param_choices.dims['n']))
    allprfs = np.zeros((param_choices.dims['n'],len(r)))
    for kp in range(0,param_choices.dims['n']):
        allprfs[kp] = f(r,*param_choices.param.isel(n=kp).values)
    allprfs = xr.Dataset(data_vars=dict(profile=(["n","r"],allprfs)))
    allprfs = allprfs.where(~np.isnan(allprfs.profile),0.)
    allprfs = allprfs.where(~np.isnan(V),np.nan)
    params_fitted = param_choices.param.isel(n=int(np.sqrt((allprfs.profile-V)**2).mean(dim='r').argmin().data)).data
    return params_fitted
