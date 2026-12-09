###### This moduel includes functions to calculate:
###### Daily qgpv(nplev,nlat,nlon), qref(nplev,nlat), lwa(nplev,nlat,nlon), fawa(nplev,nlat), kc(nplev,nlat), dqdt_diabatic(nplev,nlat,nlon),dAdt_diabatic(nplev,nlat,nlon)
###### Daily coloumn average version
###### Note, only inner levels (1:nplev-1) is valid, surface value (index 0) is NOT reliable, we include that only for index convenience of later calculation

def fill_mask(var0, plev0, lat,lon):
    ### This function is to fill the nan data if necessary (Note, the best way is using the ncl function (e.g. ecmwf) to extrapolate the data below the ground) ###
    ### In case the data isn't processed, here we use gridfill package, it fills the miss (nan) by solving possion eqaution (Gausian smooth)
    import numpy as np
    import numpy.ma as ma
    from gridfill import fill
    
    nlon=len(lon)
    nlat=len(lat)
    nplev0=len(plev0)
    var_filled=np.zeros([nplev0,nlat,nlon])
    
    var_masked = ma.masked_invalid(var0)  ### first need to mask all nan invalid values ###
    for zz in np.arange(nplev0):
        ### Detect if this level has masked value ###
        if ma.is_masked(var_masked[zz,:,:]):
            kw = dict(eps=1e-4, relax=0.6, itermax=1e4, initzonal=True,
            cyclic=True, verbose=True)

            var_filled[zz,:,:] = fill(var_masked[zz,:,:], 1, 0, **kw)[0]
        else:
            var_filled[zz,:,:]=ma.getdata(var_masked[zz,:,:])      
    return var_filled



def qgpv(a, H, omega, rkappa, jb, u0,v0,T0,plev0, plev, zlev, nplev,lon, lat, slat_3d, clat_3d, clat_2d, dlat, dlon):
    
    from math import exp
    import numpy as np
    from metpy.interpolate import log_interpolate_1d
    
            
    nlon=len(lon)
    nlat=len(lat)
    lat_mid = int(nlat/2)
    lat_SH = lat[0:lat_mid]
    lat_NH = lat[lat_mid:]
    nlat_SH = len(lat_SH)
    nlat_NH = len(lat_NH)
     
    nplev_in = nplev-2
    
    ### Fill the missing (nan) if necessary ###
    if np.isnan(u0).any():       
        u0=fill_mask(u0, plev0, lat,lon)
        v0=fill_mask(v0, plev0, lat,lon)
        T0=fill_mask(T0, plev0, lat,lon)
    else:
        u0=u0
        v0=v0
        T0=T0
    
                                
    ### Now we do the vertical interpolation (log method) from pressuure coordinate to pseudoheight coordinate ###
    plev0_3d = plev0[:,np.newaxis, np.newaxis]*np.ones((len(plev0), nlat, nlon))           
    u = log_interpolate_1d(plev, plev0_3d, u0, axis=0)
    v = log_interpolate_1d(plev, plev0_3d, v0, axis=0)
    T = log_interpolate_1d(plev, plev0_3d, T0, axis=0)
    
    # Zonal-mean zonal wind
    ubar = u.mean(axis=2) 

    # Term1: density (e^{-(z/H)})
    Term1 = np.array([exp(-zlev[i]/H) for i in np.arange(nplev)])
    Term1 = Term1[:,np.newaxis, np.newaxis] * np.ones([nplev,nlat,nlon])
    
    # Term2: e^{k(z/H)}
    Term2 = np.array([exp(rkappa*zlev[i]/H) for i in np.arange(nplev)])
    Term2 = Term2[:,np.newaxis, np.newaxis] * np.ones([nplev,nlat,nlon])
    
    # Potential Temperature (PT = T*(1000/P)**rkappa in the QG framework)
    PT = T * Term2  
    
    # Zonal mean potential temperature
    tbar = PT.mean(axis=2)
    
    # Global mean potential temperature PT_z at each pseudoheight level. Area weighting is required.
    # Note the global mean is within the boundary we define. e.g. 5N-90 for NH and 5S-90S for SH
    # NH and SH should be separated
    PT_z = np.zeros((nplev,nlat,nlon))
    PT_z_NH = np.array([np.mean(PT[k,lat_mid+jb:,:]*clat_2d[lat_mid+jb:,:])/np.mean(clat_2d[lat_mid+jb:,:]) for k in np.arange(nplev)]) 
    PT_z_SH = np.array([np.mean(PT[k,0:lat_mid+1-jb,:]*clat_2d[0:lat_mid+1-jb,:])/np.mean(clat_2d[0:lat_mid+1-jb,:]) for k in np.arange(nplev)]) 
    PT_z[:,0:lat_mid,:] = PT_z_SH[:, np.newaxis, np.newaxis] * np.ones((nplev,nlat_SH,nlon))
    PT_z[:,lat_mid:,:]  = PT_z_NH[:, np.newaxis, np.newaxis] * np.ones((nplev,nlat_NH,nlon))
    
    # Static stability (dPT_z/dz) #
    stat_NH = np.zeros((nplev))
    stat_NH[1:-1] = (PT_z_NH[2:]-PT_z_NH[0:-2])/(zlev[2:]-zlev[0:-2])
    stat_NH[0] = (PT_z_NH[1] - PT_z_NH[0])/(zlev[1]-zlev[0])
    stat_NH[-1] = (PT_z_NH[-1] - PT_z_NH[-2])/(zlev[-1]-zlev[-2])
    
    stat_SH = np.zeros((nplev))
    stat_SH[1:-1] = (PT_z_SH[2:] - PT_z_SH[0:-2])/(zlev[2:]-zlev[0:-2])
    stat_SH[0] = (PT_z_SH[1] - PT_z_SH[0])/(zlev[1]-zlev[0])
    stat_SH[-1] = (PT_z_SH[-1] - PT_z_SH[-2])/(zlev[-1]-zlev[-2])
    
    
    # The difference between PT and PT_z: PT_d(nplev, nlat,nlon)
    PT_d = PT - PT_z
    
    # Term3: the stetching part of QGPV, note, this only applys to inner levels (1km-47km)
    Term3 = np.zeros((nplev, nlat,nlon))
    Term3[2:nplev_in,:,:] = Term1[3:nplev_in+1]*PT_d[3:nplev_in+1]/(PT_z[4:nplev_in+2]-PT_z[2:nplev_in]) -  Term1[1:nplev_in-1]*PT_d[1:nplev_in-1]/(PT_z[2:nplev_in]- PT_z[0:nplev_in-2])
    Term3[1,:,:]    = Term1[2]*PT_d[2]/(PT_z[3]-PT_z[1])             -  Term1[0]*PT_d[0]/(2*(PT_z[1]- PT_z[0]))         
    Term3[nplev_in,:,:]   = Term1[nplev_in+1]*PT_d[nplev_in+1]/(2*(PT_z[nplev_in+1]- PT_z[nplev_in]))    -  Term1[nplev_in-1]*PT_d[nplev_in-1]/(PT_z[nplev_in] - PT_z[nplev_in-2])
    
    # Coriolis parameter
    f = 2*omega*slat_3d
    
    # u*cos(fi). Important: the u in the relative vorticity calculation need weight by cos(fi) due to the sepherical coordinate
    uc = u * clat_3d
    
    #Relative Vorticity
    dvdx = np.ones([nplev,nlat,nlon])
    dvdx[:,:,1:nlon-1] = (v[:,:,2:nlon]-v[:,:,0:nlon-2]) / (2*dlon)
    dvdx[:,:,0] = (v[:,:,1]-v[:,:,nlon-1]) / (2*dlon) 
    dvdx[:,:,nlon-1] = (v[:,:,0]-v[:,:,nlon-2]) / (2*dlon) 
    
    dudy = np.ones([nplev,nlat,nlon])
    dudy[:,1:nlat-1,:] = (uc[:,2:nlat,:]-uc[:,0:nlat-2,:]) / (2*dlat) 
    dudy[:,0,:] = (uc[:,1,:]-uc[:,0,:]) / dlat 
    dudy[:,nlat-1,:] = (uc[:,nlat-1,:]-uc[:,nlat-2,:]) / dlat 
    
    rvort = (dvdx - dudy) / (a * clat_3d)
    rvort[:,0,:] = (dvdx[:,0,:] - dudy[:,0,:]) / (a * clat_3d[:,1,:])
    rvort[:,nlat-1,:] =  (dvdx[:,nlat-1,:] - dudy[:,nlat-1,:]) / (a * clat_3d[:,nlat-2,:])             
    
    # Absolute vorticity
    avort = f + rvort
    
    # qgpv
    qgpv =avort + (f/Term1)*Term3
    
    # Note that, although we return the full level qgpv (0-48km) for index convinence, but only inner level (1km-47km) qgpv are valid for later calculation
    return Term1, Term2, PT_z, qgpv, avort, tbar, ubar, stat_NH, stat_SH, PT_z_NH, PT_z_SH, u, v, PT, T
    
    
def dqdt_diabatic(omega, dTdt0_diabatic, plev0, plev, Term1, Term2, PT_z, nlon, nlat, slat_3d, nplev):
    
    import numpy as np
    from metpy.interpolate import log_interpolate_1d
    
    ## The number of inner levels ##
    nplev_in = nplev-2
    
    ## Fill the missing diabatic heating data with 0 ##
    ## Important: This is different than UVT that dTdt should not be extrapolated below the ground ##
    dTdt0_diabatic[np.isnan(dTdt0_diabatic)]  = 0.0
    
    ## Do the interp
    plev0_3d = plev0[:,np.newaxis, np.newaxis]*np.ones((len(plev0), nlat, nlon))           
    dTdt_diabatic = log_interpolate_1d(plev, plev0_3d, dTdt0_diabatic, axis=0)

    #KeyTerm
    KeyTerm = np.zeros((nplev, nlat,nlon))
    KeyTerm[2:nplev_in,:,:]  = Term1[3:nplev_in+1]*Term2[3:nplev_in+1]*dTdt_diabatic[3:nplev_in+1]/(PT_z[4:nplev_in+2] - PT_z[2:nplev_in]) - Term1[1:nplev_in-1]*Term2[1:nplev_in-1]*dTdt_diabatic[1:nplev_in-1]/(PT_z[2:nplev_in] - PT_z[0:nplev_in-2]) 
    KeyTerm[1,:,:]           = Term1[2]*Term2[2]*dTdt_diabatic[2]/(PT_z[3] - PT_z[1])  - Term1[0]*Term2[0]*dTdt_diabatic[0]/(2*(PT_z[1] - PT_z[0]))                    
    KeyTerm[nplev_in,:,:]    = Term1[nplev_in+1]*Term2[nplev_in+1]*dTdt_diabatic[nplev_in+1]/(2*(PT_z[nplev_in+1] -PT_z[nplev_in]))    - Term1[nplev_in-1]*Term2[nplev_in-1]*dTdt_diabatic[nplev_in-1]/(PT_z[nplev_in] - PT_z[nplev_in-2])         

    #Coriolis parameter
    f = 2*omega*slat_3d
           
    #dqdt_diabatic
    dqdt_diabatic = (f/Term1)*KeyTerm
    
    # Still, although we return the full level, only inner level (1km-47km) dqdt_diabatic are valid for later calculation
    return dTdt_diabatic, dqdt_diabatic
    

def lwa_qgpv_cal(a, qgpv,avort, nplev, lon, lat, dphi, ds):

    import numpy as np
    
    nlat = len(lat)
    nlon=len(lon)
    lat_mid = int(nlat/2)   
    nlat = len(lat)
    loo,laa = np.meshgrid(lon,lat)
      
    LWA = np.zeros((nplev, nlat,nlon))
    LWA_A = np.zeros((nplev, nlat,nlon))
    LWA_C = np.zeros((nplev, nlat,nlon)) 
    FAWA = np.zeros((nplev,nlat))
    qref = np.zeros((nplev, nlat))
    ckref = np.zeros((nplev, nlat))
    ck_avort = np.zeros((nplev, nlat))
    
    for z in np.arange(nplev):
        qref[z,lat_mid:] = eqlat(a,qgpv[z,:,:], ds, lat)
        qref[z,lat_mid::-1] = -eqlat(a, -qgpv[z,::-1,:], ds, lat)
        
        ckref[z,lat_mid:] = eqlat(a, avort[z,:,:], ds, lat)
        ckref[z,lat_mid::-1] = eqlat(a, avort[z,::-1,:], ds, lat)
        
        LWA[z,:,:], LWA_A[z,:,:], LWA_C[z,:,:], FAWA[z,:], ck_avort[z,:]= lwa(a, qgpv[z],avort[z], qref[z,:], ckref[z,:],nlat, nlon, laa, lat, dphi, ds)
                      
    return LWA, LWA_A, LWA_C, qref, ck_avort, FAWA, ckref

# def lwa_qgpv_cal(a, qgpv,avort, nplev, lon, lat, dphi, ds):

#     import numpy as np
    
#     nlat = len(lat)
#     nlon=len(lon)
#     lat_mid = int(nlat/2)   
#     nlat = len(lat)
#     loo,laa = np.meshgrid(lon,lat)
      
#     LWA = np.zeros((nplev, nlat,nlon))
#     LWA_A = np.zeros((nplev, nlat,nlon))
#     LWA_C = np.zeros((nplev, nlat,nlon)) 
#     FAWA = np.zeros((nplev,nlat))
#     qref = np.zeros((nplev, nlat))
#     ckref = np.zeros((nplev, nlat))
#     ck_avort = np.zeros((nplev, nlat))
    
#     for z in np.arange(nplev):
#         qref[z,lat_mid:] =  eqlat(a,qgpv[z,lat_mid:,:], ds[lat_mid:,:], lat[lat_mid:],1)
#         qref[z,0:lat_mid] = eqlat(a, qgpv[z,0:lat_mid,:], ds[0:lat_mid,:], lat[0:lat_mid],2)
        
#         ckref[z,lat_mid:] = eqlat(a, avort[z,lat_mid:,:], ds[lat_mid:,:], lat[lat_mid:],1)
#         ckref[z,0:lat_mid]= eqlat(a, avort[z,0:lat_mid,:], ds[0:lat_mid,:], lat[0:lat_mid],2)
        
#         LWA[z,:,:], LWA_A[z,:,:], LWA_C[z,:,:], FAWA[z,:], ck_avort[z,:]= lwa(a, qgpv[z],avort[z], qref[z,:], ckref[z,:],nlat, nlon, laa, lat, dphi, ds)
                      
#     return LWA, LWA_A, LWA_C, qref, ck_avort, FAWA, ckref


def dAdt_diabatic_cal(qgpv, qref, dqdt_diabatic, nplev, lon, lat, dphi, ds):

    import numpy as np
    
    nlat = len(lat)
    nlon=len(lon)
    nlat = len(lat)
    loo,laa = np.meshgrid(lon,lat)
      
    dAdt_moist = np.zeros((nplev, nlat,nlon))
    dAdt_moist_A = np.zeros((nplev, nlat,nlon))
    dAdt_moist_C = np.zeros((nplev, nlat,nlon))
    
    for z in np.arange(nplev):
        dAdt_moist[z,:,:], dAdt_moist_A[z,:,:], dAdt_moist_C[z,:,:] = dAdt_diabatic(dqdt_diabatic[z], qgpv[z], qref[z,:], nlat, nlon, laa, lat, dphi)
                      
    return dAdt_moist, dAdt_moist_A, dAdt_moist_C



### This function is to calculate the qref or cref based on area analysis ###
def eqlat(a, QGPV, ds, lat):
    
    import numpy as np
    from math import pi
    
    nlat = len(lat)          
    lat_mid = int(nlat/2) 
      
    npart = nlat
    
    fi_t = np.zeros(npart)   # fi_t is an array storing latitudes which correspond to different even-spaced qgpv levels, the so-called equivlent latitudes
    
    ## create the qgpv levels evenly. npart levels in total
    maxlevel = QGPV[:,:].max()
    minlevel = QGPV[:,:].min()
    levs = np.linspace(minlevel, maxlevel, npart)   
    
    # calculate the equivalent latitude for q_part (evenly spaced q levels)
  
    for j in np.arange(npart):
        A = np.sum(ds[QGPV[:,:] >= levs[j]])                #Note, for QGPV, the bounded area is where QGPV > contour, becasue QGPV always increases with latitude
        fi = np.arcsin(round(1 - A/(2*pi*(a**2)),14))       #This is the formula to calculate the equivlant latitude which corresponds to the kth qgpv level
        fi = fi * (180/pi)            
        fi_t[j] = fi   
    q_part = np.interp(lat, fi_t[:], levs)                  #A simple linear interploration that gives qref values for each latitude from our data.

    return q_part[lat_mid:]

# def eqlat(a, QGPV, ds, lat, hemisphere):
    
#     import numpy as np
#     from math import pi
    
#     nlat = len(lat)          # note, here we only calculate half hemisphere
#     fi_t = np.zeros(nlat)    # fi_t is an array storing latitudes which correspond to different even-spaced qgpv levels, the so-called equivlent latitudes
    
#     ## create the qgpv levels evenly. nlat levels in total
#     maxlevel = QGPV[:,:].max()
#     minlevel = QGPV[:,:].min()
#     levs = np.linspace(minlevel, maxlevel, nlat)   
    
#     # calculate the equivalent latitude for q_part (evenly spaced q levels)
#     if hemisphere==1:            
#         for k in np.arange(nlat):
#             A = sum(ds[QGPV[:,:] >= levs[k]])       #Note, for QGPV, the bounded area is where QGPV > contour, becasue QGPV always increases with latitude
#             fi = np.arcsin(1 - A/(2*pi*(a**2)))       #This is the formula to calculate the equivlant latitude which corresponds to the kth qgpv level
#             fi = fi * (180/pi)            
#             fi_t[k] = fi   
#         q_part = np.interp(lat, fi_t[:], levs)        #A simple interploration that give equivalent qgpv values to each latitude from our data.
#     elif hemisphere==2:
#         for k in np.arange(nlat):
#             A = sum(ds[QGPV[:,:] <= levs[k]])       #In SH, the bounded area is where QGPV < contour
#             fi = np.arcsin(A/(2*pi*(a**2)) - 1)
#             fi = fi * (180/pi)            
#             fi_t[k] = fi 
#         q_part = np.interp(lat[:], fi_t[:], levs[:]) 
    
        
#     return q_part


### This function is to do the integration and output the final LWA, FAWA ###
def lwa(a, QGPV, avort, q_part, c_part, nlat, nlon, laa, lat, dphi, ds):
    import numpy as np
    
    LWA = np.zeros((nlat,nlon))
    LWA_A = np.zeros((nlat,nlon))
    LWA_C = np.zeros((nlat,nlon))
    FAWA = np.zeros((nlat))
    CK_avort = np.zeros((nlat))
    
    for j in np.arange(nlat):
        QB = np.zeros((nlat,nlon))
        QB_A = np.zeros((nlat,nlon))
        QB_C = np.zeros((nlat,nlon))
        
        q = QGPV[:,:] - q_part[j]                    # The perturbation qe, difference between qgpv and qref for the kth latitude
        
        QB[(laa<=lat[j]) & (q>=0)] = 1               # QGPV increases with latitude, so we need areas where q>=0 but latitude <= lat[k]
        QB[(laa>=lat[j]) & (q<=0)] = -1              # And q<=0 but latitude >= lat[k]
        LWA[j,:] = np.sum(QB * q * dphi, axis=0)     # LWA is the line integral
        FAWA[j] = np.sum(QB * q * ds)/(2*np.pi*a)    # FAWA is the area intergral

        QB_A[(laa>=lat[j]) & (q<=0)] = -1            # q<=0 and latitude >= lat[k] for anticyclonic
        LWA_A[j,:] = np.sum(QB_A * q * dphi, axis=0)    
        
        QB_C[(laa<=lat[j]) & (q>=0)] = 1             # q>=0 and latitude <= lat[k] for cyclonic 
        LWA_C[j,:] = np.sum(QB_C * q * dphi, axis=0)    
        
        ### The below part is to calculate Kelvin circulation based on absolute vorticity integral, only needed for boundary condition of Uref ###
        QB2 = np.zeros((nlat,nlon))
        q2 = avort[:,:] - c_part[j]                 
        QB2[q2>=0] = 1             
        CK_avort[j] = np.sum(QB2 * avort * ds)      #Note here is the area integral is for avort rather than its perturbation


    return LWA, LWA_A, LWA_C, FAWA, CK_avort


def column_average(rho, var):
    import numpy as np
    
    var_rho = var  * rho[:, np.newaxis, np.newaxis]             ## column average is only for inner levels from 1km to 47km ##
    var_column = var_rho[:,:,:].sum(axis = 0) / rho.sum(axis=0)    
    
    return var_column


def dAdt_diabatic(dqdt_moist, QGPV, q_part, nlat, nlon, laa, lat, dphi):
    import numpy as np
        
    dAdt_moist = np.zeros((nlat,nlon))
    dAdt_moist_A = np.zeros((nlat,nlon))
    dAdt_moist_C = np.zeros((nlat,nlon))
    
    for j in np.arange(nlat):
        QB = np.zeros((nlat,nlon))
        QB_A = np.zeros((nlat,nlon))
        QB_C = np.zeros((nlat,nlon))
        
        
        q = QGPV[:,:] - q_part[j]                 # The perturbation qe, difference between qgpv and qref for the kth latitude
        
        QB[(laa<=lat[j]) & (q>=0)] = 1            #QGPV increases with latitude, so we need areas where q>=0 but latitude <= lat[k]
        QB[(laa>=lat[j]) & (q<=0)] = -1           #we need areas where q<=0 but latitude >= lat[k] for anticyclonic
        dAdt_moist[j,:] = np.sum(QB * dqdt_moist * dphi, axis=0) 

        QB_A[(laa>=lat[j]) & (q<=0)] = -1         #we need areas where q<=0 but latitude >= lat[k] for anticyclonic
        dAdt_moist_A[j,:] = np.sum(QB_A * dqdt_moist * dphi, axis=0) 
        
        QB_C[(laa<=lat[j]) & (q>=0)] = 1          #QGPV increases with latitude, so we need areas where q>=0 but latitude <= lat[k]
        dAdt_moist_C[j,:] = np.sum(QB_C * dqdt_moist * dphi, axis=0)       
              
    return dAdt_moist, dAdt_moist_A, dAdt_moist_C