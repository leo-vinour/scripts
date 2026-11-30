import numpy as np
import xarray as xr
from shapely.geometry import LineString
from scipy.interpolate import interp1d
import copy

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

def E04_outerwind_r0input_nondim_MM0(r0, fcor, C_d, w_cool, Nr):
    ## Initialization
    fcor = abs(fcor)
    M0 = 0.5 * fcor * r0 ** 2  # [m2/s] M at outer radius

    drfracr0 = 0.001
    if (r0 > 2500 * 1000) or (r0 < 200 * 1000):
        drfracr0 = drfracr0 / 10 
        # Extra precision for very large storm to avoid funny bumps near r0 (though rest of solution is stable!)
        # or for tiny storm that requires E04 extend to very small radii to match with ER11

    if Nr > 1 / drfracr0:
        Nr = 1 / drfracr0  # Grid radii must be > 0

    rfracr0_max = 1  # [-] start at r0, move radially inwards
    rfracr0_min = rfracr0_max - (Nr - 1) * drfracr0  # [-] inner-most node
    rrfracr0 = np.arange(rfracr0_min, rfracr0_max + drfracr0, drfracr0)  # [] r/r0 vector
    MMfracM0 = np.full(rrfracr0.size, np.nan)  # [] M/M0 vector initialized to 1 (M/M0 = 1 at r/r0=1)
    MMfracM0[-1] = 1

    ## First step inwards from r0: d(M/M0)/d(r/r0) = 0 by definition
    rfracr0_temp = rrfracr0[-2]  # one step inwards from r0
    MfracM0_temp = MMfracM0[-1]
    MMfracM0[-2] = MfracM0_temp

    ##################################################################
    ## Variable C_d: code from Cd_Donelan04.m (function call is slow) ######
    ## Piecewise linear fit parameters estimated from Donelan2004_fit.m
    C_d_lowV = 6.2e-4
    V_thresh1 = 6  # m/s transition from constant to linear increasing
    V_thresh2 = 35.4  # m/s transition from linear increasing to constant
    C_d_highV = 2.35e-3
    linear_slope = (C_d_highV - C_d_lowV) / (V_thresh2 - V_thresh1)
    ##################################################################

    ## Integrate inwards from r0 to obtain profile of M/M0 vs. r/r0
    for ii in range(int(Nr) - 2):  # First two nodes already done above
        ## Calculate model parameter, gamma
        gam = C_d * fcor * r0 / w_cool  # [] non-dimensional model parameter

        ## Update dMfracM0_drfracr0 at next step inwards
        dMfracM0_drfracr0_temp = gam * ((MfracM0_temp - rfracr0_temp ** 2) ** 2) / (1 - rfracr0_temp ** 2)

        ## Integrate M/M0 radially inwards
        MfracM0_temp = MfracM0_temp - dMfracM0_drfracr0_temp * drfracr0

        ## Update r/r0 to follow M/M0
        rfracr0_temp = rfracr0_temp - drfracr0  # [] move one step inwards

        ## Save updated values
        MMfracM0[MMfracM0.shape[0] - 1 - ii - 2] = MfracM0_temp

    return rrfracr0, MMfracM0

def ER11_radprof_raw(Vmax, r_in, rmax_or_r0, fcor, CkCd, rr_ER11):
    fcor = np.abs(fcor)
    if rmax_or_r0 == 'rmax':
        rmax = r_in
    else:
        print('rmax_or_r0 must be set to "rmax"')
        return None, None

    ## CALCULATE Emanuel and Rotunno (2011) theoretical profile
    V_ER11 = (1. / rr_ER11) * (Vmax * rmax + 0.5 * fcor * rmax ** 2) * \
             ((2 * (rr_ER11 / rmax) ** 2) / (2 - CkCd + CkCd * (rr_ER11 / rmax) ** 2)) ** (1 / (2 - CkCd)) - 0.5 * fcor * rr_ER11
    
    ## make V=0 at r=0
    V_ER11[rr_ER11 == 0] = 0

    if rmax_or_r0 == 'rmax':
        i_rmax = np.argwhere(V_ER11 == np.max(V_ER11))[0, 0]
        f = interp1d(V_ER11[i_rmax + 1:], rr_ER11[i_rmax + 1:], fill_value='extrapolate')
        r0_profile = f(0.)
        r_out = r0_profile.tolist()  # Use value from profile itself
    else:
        print('rmax_or_r0 must be set to "rmax"')
        return None, None
    
    return V_ER11, r_out

def ER11_radprof(Vmax, r_in, rmax_or_r0, fcor, CkCd, rr_ER11):
    dr = rr_ER11[1] - rr_ER11[0]
    
    ## Call ER11_radprof_raw
    V_ER11, r_out = ER11_radprof_raw(Vmax, r_in, rmax_or_r0, fcor, CkCd, rr_ER11)
    
    if rmax_or_r0 == 'rmax':
        drin_temp = r_in - rr_ER11[np.argmax(V_ER11)]
    elif rmax_or_r0 == 'r0':
        f = interp1d(V_ER11[2:], rr_ER11[2:])
        drin_temp = r_in - f(0).tolist()
    
    ## Calculate error in Vmax
    dVmax_temp = Vmax - np.max(V_ER11)
    
    ## Check if errors are too large and adjust accordingly
    r_in_save = copy.copy(r_in)
    Vmax_save = copy.copy(Vmax)
    
    n_iter = 0
    while (np.abs(drin_temp) > dr / 2) or (np.abs(dVmax_temp / Vmax_save) >= 1e-2):
        n_iter += 1
        if n_iter > 20:
            V_ER11 = np.full(rr_ER11.shape, np.nan)
            r_out = np.nan
            break
        
        ## Adjust estimate of r_in according to error
        r_in += drin_temp
        
        ## Adjust estimate of Vmax according to error
        while np.abs(dVmax_temp / Vmax) >= 1e-2:
            Vmax += dVmax_temp
            V_ER11, r_out = ER11_radprof_raw(Vmax, r_in, rmax_or_r0, fcor, CkCd, rr_ER11)
            dVmax_temp = Vmax_save - np.max(V_ER11)
        
        V_ER11, r_out = ER11_radprof_raw(Vmax, r_in, rmax_or_r0, fcor, CkCd, rr_ER11)
        dVmax_temp = Vmax_save - np.max(V_ER11)
        
        if rmax_or_r0 == 'rmax':
            drin_temp = r_in_save - rr_ER11[np.argmax(V_ER11)]
        elif rmax_or_r0 == 'r0':
            f = interp1d(V_ER11[2:], rr_ER11[2:])
            drin_temp = r_in_save - f(0)
    
    return V_ER11, r_out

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

def ER11(r,Rmax,Vmax,lat,Vmin,alpha,ck_cd):

    ''' inner-core radial model from Chavas et al., 2015 '''

    f = coriolis(lat)
    Mm = Rmax*(Vmax-Vmin)+1./2*f*Rmax**2
    r_rm = r/Rmax
    inds_lower = np.where((r_rm>0.) & (r_rm<1.))
    V_er11 = 1/r*(Mm*(2*(r_rm)**2/(2-ck_cd+ck_cd*(r_rm)**2))**(1/(2-ck_cd))-1./2*f*r**2)+Vmin
    V_er11[inds_lower]=Vmin+(Vmax-Vmin)/Vmax*V_er11[inds_lower]*r_rm[inds_lower]**alpha
    V_er11[V_er11<0] = np.nan
    V_er11[0] = 0
    V_er11[np.isnan(V_er11)] = 0.
    
    return V_er11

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

def chavas2015(r,Rmax,Vmax,lat,Cd,wc,ckcd):
    r=r*1000
    Rmax=Rmax*1000
    fcor = coriolis(lat)
    
    ## Initialization
    fcor = np.abs(fcor)

    # 'Ck/Cd is capped at 1.9'
    CkCd = np.min((1.9, ckcd))

    ## Step 1: Calculate ER11 M/Mm vs. r/rm
    drfracrm = 0.01
    if Rmax > 100. * 1000:
        drfracrm /= 10  # Extra precision for large storm

    rfracrm_min = 0.0  # Start at r=0
    rfracrm_max = 50.0  # Extend out to many rmaxs
    rrfracrm_ER11 = np.arange(rfracrm_min, rfracrm_max + drfracrm, drfracrm)
    rr_ER11 = rrfracrm_ER11 * Rmax
    rmax_or_r0 = 'rmax'
    soln_converged = 0
    count = 0

    while soln_converged == 0:
        count += 1
        VV_ER11, _ = ER11_radprof(Vmax, Rmax, rmax_or_r0, fcor, ckcd, rr_ER11)
        
        ## Check if solution converged
        if not np.isnan(np.max(VV_ER11)):
            soln_converged = 1
        else:
            soln_converged = 0
            CkCd += 0.1
            if Rmax == 0.0:
                Rmax = 25.0
            print('Adjusting CkCd to find convergence')
            if count >= 50:
                break

    if soln_converged == 1:
        Mm = 0.5 * fcor * Rmax**2 + Rmax * Vmax
        MMfracMm_ER11 = (rr_ER11 * VV_ER11 + 0.5 * fcor * rr_ER11**2) / Mm
        
        ## Step 2: Converge rmaxr0 geometrically
        rmaxr0_min = 0.001
        rmaxr0_max = 0.75
        rmaxr0_new = (rmaxr0_max + rmaxr0_min) / 2
        rmaxr0 = rmaxr0_new
        drmaxr0 = rmaxr0_max - rmaxr0
        drmaxr0_thresh = 0.000001
        iterN = 0
        
        while np.abs(drmaxr0) >= drmaxr0_thresh:
            iterN += 1
            
            # Calculate E04 M/M0 vs r/r0
            r0 = Rmax / rmaxr0_new
            Nr = 100000
            rrfracr0_E04, MMfracM0_E04 = E04_outerwind_r0input_nondim_MM0(r0, fcor, Cd, wc, Nr)
            
            # Convert ER11 to M/M0 vs. r/r0 space
            rrfracr0_ER11 = rrfracrm_ER11 * rmaxr0_new
            M0_E04 = 0.5 * fcor * r0**2
            MMfracM0_ER11 = MMfracMm_ER11 * (Mm / M0_E04)
            
            # Find intersection
            l1 = LineString(zip(rrfracr0_E04, MMfracM0_E04))
            l2 = LineString(zip(rrfracr0_ER11, MMfracM0_ER11))
            intersection = l1.intersection(l2)
            
            if intersection.is_empty:  # No intersections, r0 too large
                drmaxr0 = np.abs(drmaxr0) / 2
            else:  # At least one intersection, r0 too small
                if intersection.geom_type == 'Point':
                    X0, Y0 = intersection.coords[0]
                elif intersection.geom_type == 'MultiPoint':
                    X0, Y0 = intersection.geoms[0].coords[0]
                drmaxr0 = -np.abs(drmaxr0) / 2
                rmerger0 = np.mean(X0)
                MmergeM0 = np.mean(Y0)
            
            rmaxr0 = rmaxr0_new
            rmaxr0_new += drmaxr0
        
        if not intersection.is_empty:
            ## Compute output variables
            M0 = 0.5 * fcor * r0**2
            MmM0 = Mm / M0
            
            ## Interpolate to a grid
            ii_ER11 = np.argwhere((rrfracr0_ER11 < rmerger0) & (MMfracM0_ER11 < MmergeM0))[:, 0]
            ii_E04 = np.argwhere((rrfracr0_E04 >= rmerger0) & (MMfracM0_E04 >= MmergeM0))[:, 0]
            MMfracM0_temp = np.hstack((MMfracM0_ER11[ii_ER11], MMfracM0_E04[ii_E04]))
            rrfracr0_temp = np.hstack((rrfracr0_ER11[ii_ER11], rrfracr0_E04[ii_E04]))
            
            rfracrm_min = 0
            rfracrm_max = r0 / Rmax
            rrfracrm = np.arange(rfracrm_min, rfracrm_max, drfracrm)
            f = interp1d(rrfracr0_temp * (r0 / Rmax), MMfracM0_temp * (M0 / Mm))
            MMfracMm = f(rrfracrm)
            
            rrfracr0 = rrfracrm * Rmax / r0
            MMfracM0 = MMfracMm * Mm / M0
            
            ## Compute wind speed and radii
            VV = (Mm / Rmax) * (MMfracMm / rrfracrm) - 0.5 * fcor * Rmax * rrfracrm
            rr = rrfracrm * Rmax
            VV[rr == 0] = 0
            
            rmerge = rmerger0 * r0
            Vmerge = (M0 / r0) * ((MmergeM0 / rmerger0) - rmerger0)
        else:
            rr, VV = rr_ER11, VV_ER11
            rmerge, Vmerge = np.nan, np.nan
    else:
        rr, VV = np.nan * np.zeros(len(r)), np.nan * np.zeros(len(r))
        r0, rmerge, Vmerge = np.nan, np.nan, np.nan
    
    V = interp1d(rr,VV)(r)

    return r*0+V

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
        fg_bounds_wo = np.transpose(fg_bounds_wo)
        fg_bounds_wo[1][fg_bounds_wo.std(axis=0)==0]=fg_bounds_wo[1][fg_bounds_wo.std(axis=0)==0]+1.
        param_names,fg_params,fg_bounds,bfs = param_names_wo,fg_params_wo,fg_bounds_wo,bounding_factors_wo

    elif model=='Emanuel and Rotunno, 2011':
        ### CHAVAS 2015 ###

        param_names_ch = np.array(['Rmax','Vmax','Lat','Vmin','alpha','ck_cd'])
        bounding_factors_ch = np.array([0.,0.,0.01,0.5,5.,5.])
        fg_params_ch=np.array([Rmax,Vmax,Lat,Vmin,1.,0.00055*Vmax**2-0.0259*Vmax+0.763])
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

    elif model=='Chavas et al., 2015':
        ### CHAVAS 2015 ###
        wc = 0.002
        ckcd = 0.00055*Vmax**2-0.0259*Vmax+0.763
        Cd = 0.001
        param_names = ["Rmax","Vmax","Lat","Cd","wc","ckcd"]
        fg_params=[Rmax,Vmax,Lat,Cd,wc,ckcd]
        bfs = [0,0,0,0,0,0]
        fg_bounds = np.array([[Rmax-0.01,Rmax+0.01],[Vmax-0.01,Vmax+0.01],[Lat-0.001,Lat+0.001],[0.0001,0.1],[0.0001,0.1],[0.1,10]]).transpose()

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
