#/usr/bin/env python
import numpy as np
import sys
import copy
from shapely.geometry import LineString
from scipy.optimize import fsolve
from scipy.interpolate import interp1d

#######################################################################
# NOTES FOR USER:
# Parameter units listed in []
# Characteristic values listed in {}
#######################################################################

def E04_outerwind_r0input_nondim_MM0(r0, fcor, Cdvary, C_d, w_cool, Nr):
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
        ## Calculate C_d varying with V, if desired
        if Cdvary == 1:
            ## Calculate V at this r/r0 (for variable C_d only)
            V_temp = (M0 / r0) * ((MfracM0_temp / rfracr0_temp) - rfracr0_temp)

            ## Calculate C_d
            if V_temp <= V_thresh1:
                C_d = C_d_lowV
            elif V_temp > V_thresh2:
                C_d = C_d_highV
            else:
                C_d = C_d_lowV + linear_slope * (V_temp - V_thresh1)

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


def ER11E04_nondim_r0input(Vmax, r0, fcor, Cdvary, C_d, w_cool, CkCdvary, CkCd, eye_adj, alpha_eye):
    # Initialization
    fcor = np.abs(fcor)
    
    if CkCdvary == 1:
        CkCd_coefquad = 5.5041e-04
        CkCd_coeflin = -0.0259
        CkCd_coefcnst = 0.7627
        CkCd = CkCd_coefquad * Vmax ** 2 + CkCd_coeflin * Vmax + CkCd_coefcnst
    
    # Capping Ck/Cd at 1.9
    CkCd = min(1.9, CkCd)
    
    # Step 1: Calculate E04 M/M0 vs. r/r0
    Nr = 100000
    rrfracr0_E04, MMfracM0_E04 = E04_outerwind_r0input_nondim_MM0(r0, fcor, Cdvary, C_d, w_cool, Nr)
    M0_E04 = 0.5 * fcor * r0 ** 2
    
    # Step 2: Converge rmax/r0 geometrically
    count = 0
    soln_converged = False
    
    while not soln_converged:
        count += 1
        rmaxr0_min = 0.001
        rmaxr0_max = 0.75
        rmaxr0_new = (rmaxr0_max + rmaxr0_min) / 2
        rmaxr0 = rmaxr0_new
        drmaxr0 = rmaxr0_max - rmaxr0
        drmaxr0_thresh = 1e-6
        iterN = 0
        rfracrm_min = 0
        rfracrm_max = 50
        
        while abs(drmaxr0) >= drmaxr0_thresh:
            iterN += 1
            rmax = rmaxr0_new * r0
            drfracrm = 0.01
            if rmax > 100000:
                drfracrm /= 10  # Extra precision for large storms
            
            rrfracrm_ER11 = np.arange(rfracrm_min, rfracrm_max + drfracrm, drfracrm)
            rr_ER11 = rrfracrm_ER11 * rmax
            rmax_or_r0 = 'rmax'
            VV_ER11, _ = ER11_radprof(Vmax, rmax, rmax_or_r0, fcor, CkCd, rr_ER11)
            
            if not np.isnan(np.max(VV_ER11)):
                rrfracr0_ER11 = rr_ER11 / r0
                MMfracM0_ER11 = (rr_ER11 * VV_ER11 + 0.5 * fcor * rr_ER11 ** 2) / M0_E04
                l1 = LineString(zip(rrfracr0_E04, MMfracM0_E04))
                l2 = LineString(zip(rrfracr0_ER11, MMfracM0_ER11))
                intersection = l1.intersection(l2)
                
                if intersection.is_empty:
                    drmaxr0 = abs(drmaxr0) / 2
                else:
                    if intersection.geom_type == 'Point':
                        X0, Y0 = intersection.coords[0]
                    elif intersection.geom_type == 'MultiPoint':
                        X0, Y0 = intersection[0].coords[0]
                    drmaxr0 = -abs(drmaxr0) / 2
                    rmerger0 = np.mean(X0)
                    MmergeM0 = np.mean(Y0)
            else:
                drmaxr0 = -abs(drmaxr0) / 2
            
            rmaxr0 = rmaxr0_new
            rmaxr0_new += drmaxr0
        
        if ('rmerger0' in locals() and not np.isnan(np.max(VV_ER11))):
            soln_converged = True
        else:
            CkCd += 0.1
    
    # Calculate dimensional values
    M0 = 0.5 * fcor * r0 ** 2
    Mm = 0.5 * fcor * rmax ** 2 + rmax * Vmax
    MmM0 = Mm / M0
    
    # Interpolation to a grid
    ii_ER11 = np.argwhere((rrfracr0_ER11 < rmerger0) & (MMfracM0_ER11 < MmergeM0))[:, 0]
    ii_E04 = np.argwhere((rrfracr0_E04 >= rmerger0) & (MMfracM0_E04 >= MmergeM0))[:, 0]
    MMfracM0_temp = np.hstack((MMfracM0_ER11[ii_ER11], MMfracM0_E04[ii_E04]))
    rrfracr0_temp = np.hstack((rrfracr0_ER11[ii_ER11], rrfracr0_E04[ii_E04]))
    
    drfracrm = 0.01
    rfracrm_min = 0
    rfracrm_max = r0 / rmax
    rrfracrm = np.arange(rfracrm_min, rfracrm_max, drfracrm)
    f = interp1d(rrfracr0_temp * (r0 / rmax), MMfracM0_temp * (M0 / Mm))
    MMfracMm = f(rrfracrm)
    
    rrfracr0 = rrfracrm * rmax / r0
    MMfracM0 = MMfracMm * Mm / M0
    
    # Calculate dimensional wind speed and radii
    VV = (Mm / rmax) * (MMfracMm / rrfracrm) - 0.5 * fcor * rmax * rrfracrm
    rr = rrfracrm * rmax
    
    # Ensure V=0 at r=0
    VV[rr == 0] = 0
    
    rmerge = rmerger0 * r0
    Vmerge = (M0 / r0) * ((MmergeM0 / rmerger0) - rmerger0)
    
    return rr, VV, rmerge, Vmerge, rmax


def ER11E04_nondim_rmaxinput(Vmax, rmax, fcor, Cdvary, C_d, w_cool, CkCdvary, CkCd):
    ## Initialization
    fcor = np.abs(fcor)
    if CkCdvary == 1:
        CkCd_coefquad = 5.5041e-04
        CkCd_coeflin = -0.0259
        CkCd_coefcnst = 0.7627
        CkCd = CkCd_coefquad * Vmax**2 + CkCd_coeflin * Vmax + CkCd_coefcnst
    
    # 'Ck/Cd is capped at 1.9'
    CkCd = np.min((1.9, CkCd))
    
    ## Step 1: Calculate ER11 M/Mm vs. r/rm
    drfracrm = 0.01
    if rmax > 100. * 1000:
        drfracrm /= 10  # Extra precision for large storm
    
    rfracrm_min = 0.0  # Start at r=0
    rfracrm_max = 50.0  # Extend out to many rmaxs
    rrfracrm_ER11 = np.arange(rfracrm_min, rfracrm_max + drfracrm, drfracrm)
    rr_ER11 = rrfracrm_ER11 * rmax
    rmax_or_r0 = 'rmax'
    soln_converged = 0
    count = 0
    
    while soln_converged == 0:
        count += 1
        VV_ER11, _ = ER11_radprof(Vmax, rmax, rmax_or_r0, fcor, CkCd, rr_ER11)
        
        ## Check if solution converged
        if not np.isnan(np.max(VV_ER11)):
            soln_converged = 1
        else:
            soln_converged = 0
            CkCd += 0.1
            if rmax == 0.0:
                rmax = 25.0
            print('Adjusting CkCd to find convergence')
            if count >= 50:
                break
    
    if soln_converged == 1:
        Mm = 0.5 * fcor * rmax**2 + rmax * Vmax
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
            r0 = rmax / rmaxr0_new
            Nr = 100000
            rrfracr0_E04, MMfracM0_E04 = E04_outerwind_r0input_nondim_MM0(r0, fcor, Cdvary, C_d, w_cool, Nr)
            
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
                    X0, Y0 = intersection[0].coords[0]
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
            rfracrm_max = r0 / rmax
            rrfracrm = np.arange(rfracrm_min, rfracrm_max, drfracrm)
            f = interp1d(rrfracr0_temp * (r0 / rmax), MMfracM0_temp * (M0 / Mm))
            MMfracMm = f(rrfracrm)
            
            rrfracr0 = rrfracrm * rmax / r0
            MMfracM0 = MMfracMm * Mm / M0
            
            ## Compute wind speed and radii
            VV = (Mm / rmax) * (MMfracMm / rrfracrm) - 0.5 * fcor * rmax * rrfracrm
            rr = rrfracrm * rmax
            VV[rr == 0] = 0
            
            rmerge = rmerger0 * r0
            Vmerge = (M0 / r0) * ((MmergeM0 / rmerger0) - rmerger0)
        else:
            rr, VV = rr_ER11, VV_ER11
            rmerge, Vmerge = np.nan, np.nan
    else:
        rr, VV = np.nan * np.zeros(10), np.nan * np.zeros(10)
        r0, rmerge, Vmerge = np.nan, np.nan, np.nan
    
    return rr, VV, r0, rmerge, Vmerge

def ER11E04_nondim_rfitinput(Vmax, rfit, Vfit, fcor, Cdvary, C_d, w_cool, CkCdvary, CkCd, eye_adj, alpha_eye):
    # Initialization
    fcor = np.abs(fcor)
    if CkCdvary == 1:
        CkCd_coefquad = 5.5041e-04
        CkCd_coeflin = -0.0259
        CkCd_coefcnst = 0.7627
        CkCd = CkCd_coefquad * Vmax**2 + CkCd_coeflin * Vmax + CkCd_coefcnst
    CkCd = np.min((1.9, CkCd))
    
    Mfit = rfit * Vfit + 0.5 * fcor * rfit**2
    soln_converged = 0
    
    while soln_converged == 0:
        rmaxrfit_min = 0.01
        rmaxrfit_max = 1.0
        rmaxrfit_new = (rmaxrfit_max + rmaxrfit_min) / 2
        rmaxrfit = rmaxrfit_new
        drmaxrfit = rmaxrfit_max - rmaxrfit
        drmaxrfit_thresh = 0.0001
        
        while np.abs(drmaxrfit) >= drmaxrfit_thresh:
            rmax = rmaxrfit_new * rfit
            drfracrm = 0.01
            if rmax > 100 * 1000:
                drfracrm /= 10.0
            
            rfracrm_min = 0.0
            rfracrm_max = 50.0
            rrfracrm_ER11 = np.arange(rfracrm_min, rfracrm_max + drfracrm, drfracrm)
            rr_ER11 = rrfracrm_ER11 * rmax
            rmax_or_r0 = 'rmax'
            VV_ER11, _ = ER11_radprof(Vmax, rmax, rmax_or_r0, fcor, CkCd, rr_ER11)
            
            if not np.isnan(np.max(VV_ER11)):
                Mm = rmax * Vmax + 0.5 * fcor * rmax**2
                MMfracMm_ER11 = (rr_ER11 * VV_ER11 + 0.5 * fcor * rr_ER11**2) / Mm
                rmaxr0_min = 0.01
                rmaxr0_max = 0.75
                rmaxr0_new = (rmaxr0_max + rmaxr0_min) / 2
                rmaxr0 = rmaxr0_new
                drmaxr0 = rmaxr0_max - rmaxr0
                drmaxr0_thresh = 0.000001
                
                while np.abs(drmaxr0) >= drmaxr0_thresh:
                    r0 = rmax / rmaxr0_new
                    Nr = 100000
                    rrfracr0_E04, MMfracM0_E04 = E04_outerwind_r0input_nondim_MM0(r0, fcor, Cdvary, C_d, w_cool, Nr)
                    
                    rrfracr0_ER11 = rrfracrm_ER11 * rmaxr0_new
                    M0_E04 = 0.5 * fcor * r0**2
                    MMfracM0_ER11 = MMfracMm_ER11 * (Mm / M0_E04)
                    
                    l1 = LineString(zip(rrfracr0_E04, MMfracM0_E04))
                    l2 = LineString(zip(rrfracr0_ER11, MMfracM0_ER11))
                    intersection = l1.intersection(l2)
                    
                    if intersection.is_empty:
                        drmaxr0 = np.abs(drmaxr0) / 2
                    else:
                        if intersection.geom_type == 'Point':
                            X0, Y0 = intersection.coords[0]
                        elif intersection.geom_type == 'MultiPoint':
                            X0, Y0 = intersection[0].coords[0]
                        
                        drmaxr0 = -np.abs(drmaxr0) / 2
                        rmerger0 = np.mean(X0)
                        MmergeM0 = np.mean(Y0)
                    
                    rmaxr0 = rmaxr0_new
                    rmaxr0_new += drmaxr0
                
                rfitr0 = rfit / r0
                MfitM0 = Mfit / M0_E04
                
                if rfitr0 <= 1:
                    f = interp1d(rrfracr0_ER11, MMfracM0_ER11)
                    MfitM0_temp = f(rfitr0)
                    MfitM0_err = MfitM0 - MfitM0_temp
                else:
                    MfitM0_err = 1000000
                
                drmaxrfit = np.abs(drmaxrfit) / 2 if MfitM0_err > 0 else -np.abs(drmaxrfit) / 2
            else:
                drmaxrfit = -abs(drmaxrfit) / 2
            
            rmaxrfit = rmaxrfit_new
            rmaxrfit_new += drmaxrfit
        
        if not np.isnan(np.max(VV_ER11)):
            soln_converged = 1
        else:
            soln_converged = 0
            CkCd += 0.1
            print('Adjusting CkCd to find convergence')
    
    drfracrm = 0.01
    rfracrm_min = 0.0
    rfracrm_max = r0 / rmax
    rrfracrm = np.arange(rfracrm_min, rfracrm_max, drfracrm)
    f = interp1d(rrfracr0_ER11 * (r0 / rmax), MMfracM0_ER11 * (M0_E04 / Mm))
    MMfracMm = f(rrfracrm)
    rrfracr0 = rrfracrm * rmax / r0
    MMfracM0 = MMfracMm * Mm / M0_E04
    
    VV = (Mm / rmax) * (MMfracMm / rrfracrm) - 0.5 * fcor * rmax * rrfracrm
    rr = rrfracrm * rmax
    
    VV[rr == 0] = 0
    rmerge = rmerger0 * r0
    Vmerge = (M0_E04 / r0) * ((MmergeM0 / rmerger0) - rmerger0)
    
    return rr, VV, rmax, r0, rmerge, Vmerge


