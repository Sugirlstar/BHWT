###### This moduel includes functions to calculate three dry budget terms of LWA ######
###### (1) Zonal wave activity flux, including F1, F2, F3, and its convergence, for both 3D version (nplev-2, nlat,nlon) and column-averaged version
###### (2) Meridional eddy momentum flux, and its divergence, for both 3D version and column-averaged version
###### (3) Vertical eddy heat flux, and its convergence, for both 3D version and column-averaged version

###### The 3D EP flux is  [ F3*e(-z/H),  Fm*e(-z/H),  Fh ], with dimension (nplev-2, nlat, nlon)
###### The 3D LWA flux is [ F*e(-z/H),   Fm*e(-z/H),  Fh ], with dimension (nplev-2, nlat, nlon)

def horizontal_flux(a, r, H, lwa, uref, tref, qref, qgpv, u, v, PT, stat_NH, stat_SH, clat_3d, clat_2d, Term2, lat,lon, rho, dphi, nplev):
    
    from math import pi
    import numpy as np
    import lwa_qgpv_budget_cal
    
    
    #####  dlat, dlon, dx = a*cos(phi)*dlon ######
    nlat=len(lat)
    nlon=len(lon)
    lat_mid = int(nlat/2)
    loo,laa = np.meshgrid(lon,lat)
    dlat = (lat[1] - lat[0]) * pi /180
    dlon = (lon[1] - lon[0]) * pi /180
    dx = a * np.cos(lat*pi/180) * dlon    
    nplev_in = nplev-2                        ## inner level    
        
    ############ Zonal wave activity flux, F1, F2 and F3 ############
    ##### F1 (47, nlat,nlon) ######
    F1 = lwa * uref[:,:,np.newaxis]
    
    ##### F2 (47, nlat,nlon): this term is the nonlinear eddy suppression term, only significant when LWA is large ######
    F2 = np.zeros((nplev_in,nlat,nlon))
    for k in np.arange(nplev_in):
        for j in np.arange(nlat):
            QB = np.zeros((nlat,nlon))
            qe = qgpv[k,:,:] - qref[k,j]                              
            ue = u[k,:,:]*np.cos(lat[j]*pi/180) - uref[k,j]*clat_2d   ### This part needs further understanding ??? ###
            QB[(laa<=lat[j]) & (qe>=0)] = 1                       
            QB[(laa>=lat[j]) & (qe<=0)] = -1
            F2[k,j,:] = np.sum(QB * ue * qe * a * dlat, axis=0) 
    
    
    ##### F3 (47, nlat,nlon) ######
    F3 = np.zeros((nplev_in, nlat, nlon))
    ve = v
    ue = u-uref[:,:, np.newaxis]
    PT_e = PT - tref[:,:,np.newaxis]
    F3[:,0:lat_mid,:] = (clat_3d[:,0:lat_mid,:]/2) * (ve[:,0:lat_mid,:]**2 - ue[:,0:lat_mid,:]**2 - r*PT_e[:,0:lat_mid,:]**2/(H*stat_SH[:,np.newaxis,np.newaxis]*Term2[:,0:lat_mid,:]))
    F3[:,lat_mid:,:] = (clat_3d[:,lat_mid:,:]/2) * (ve[:,lat_mid:,:]**2 - ue[:,lat_mid:,:]**2 - r*PT_e[:,lat_mid:,:]**2/(H*stat_NH[:,np.newaxis,np.newaxis]*Term2[:,lat_mid:,:]))
     
    ##### Total zonal flux F = F1+F2+F3 (47, nlat, nlon) #####
    F = F1+F2+F3
        
    ##### Column average of F (nlat,nlon) ######
    F1_column = lwa_qgpv_budget_cal.column_average(rho, F1)
    F2_column = lwa_qgpv_budget_cal.column_average(rho, F2)
    F3_column = lwa_qgpv_budget_cal.column_average(rho, F3)
            
    F_column = F1_column + F2_column + F3_column
        
    ##### Convergence of the F_column (the firt budget term) ######
    # 3D version #
    F_div = np.zeros((nplev_in, nlat,nlon))
    F_div[:,:,1:-1] = (F[:,:,2:]- F[:,:,:-2]) / (2*dx[np.newaxis, :,np.newaxis])
    F_div[:,:,0]    = (F[:,:,1]-F[:,:,-1])    / (2*dx[np.newaxis,:]) 
    F_div[:,:,-1]   = (F[:,:,0]-F[:,:,-2])    / (2*dx[np.newaxis,:]) 
    F_div = -1 * F_div   ### takes the oppoiste sign for convergence  ###
    
    # column-averaged version #
    F_div_column = np.zeros((nlat,nlon))
    F_div_column[:,1:-1] = (F_column[:,2:]- F_column[:,:-2]) / (2*dx[:,np.newaxis])
    F_div_column[:,0] = (F_column[:,1]-F_column[:,-1])       / (2*dx[:]) 
    F_div_column[:,-1] = (F_column[:,0]-F_column[:,-2])      / (2*dx[:]) 
    F_div_column = -1 * F_div_column   ### takes the oppoiste sign for convergence  ###
 
 
 
    ############ Meridional eddy momentum flux Fm ############
    Fm        = ue*ve*clat_3d*clat_3d
    Fm_column = lwa_qgpv_budget_cal.column_average(rho, Fm)
    
    ##### Divergence of Fm, 3D version #####
    Fm_div = np.zeros((nplev_in, nlat, nlon))
    Fm_div[:,1:-1,:]         = (Fm[:,2:,:] - Fm[:,0:-2,:]) / (2*dphi[np.newaxis,1:-1,:])
    Fm_div[:,0,:]            = (Fm[:,1,:] - Fm[:,0,:])     / (dphi[np.newaxis,0,:])
    Fm_div[:,-1,:]           = (Fm[:,-1,:] - Fm[:,-2,:])   / (dphi[np.newaxis,-1,:])
          
    ##### Divergence of Fm, column average version #####
    Fm_div_column = np.zeros((nlat,nlon))
    Fm_div_column[1:-1,:]    = (Fm_column[2:,:] - Fm_column[0:-2,:]) / (2*dphi[1:-1,:])
    Fm_div_column[0,:]       = (Fm_column[1,:] - Fm_column[0,:])     / (dphi[0,:])
    Fm_div_column[-1,:]      = (Fm_column[-1,:] - Fm_column[-2,:])   / (dphi[-1,:])

           
    return F1, F2, F3, F, F1_column, F2_column, F3_column, F_column, F_div, F_div_column, Fm, Fm_column, Fm_div, Fm_div_column
        

def eddy_heat_flux(omega , tref, v, PT, PT_z, clat_2d, slat_2d, Term1,lat,lon, rho, dz, nplev):

    import numpy as np
    
    ##### lat,z ######
    nlat=len(lat)
    nlon = len(lon)
    nplev_in = nplev-2  
            
    ve = v
    PT_e = PT - tref[:,:,np.newaxis]

    H2 = np.sum(rho[1:-1]) * dz  ### This is the truncated scale height due to discretization, usually around 6500m with 1000m spacing and 6750m with 500m spacing

    ##### Eddy heat flux, 3D version (nplev, nlat,nlon) ########
    ##### Different than other fluxes, eddy heat fluxes are calculated for all levels ######
    Fh = np.zeros((nplev, nlat, nlon))
    Fh[1:nplev-1,:,:] =  (2*omega*slat_2d[np.newaxis,:,:]*clat_2d[np.newaxis,:,:]) * ( Term1[1:nplev-1,:,:]*ve[1:nplev-1,:,:]*PT_e[1:nplev-1,:,:]/((PT_z[2:]-PT_z[0:nplev-2])/(2*dz)))
    Fh[0,:,:] =          (2*omega*slat_2d[:,:]*clat_2d[:,:]) * ( Term1[0,:,:]*ve[0,:,:]*PT_e[0,:,:]/((PT_z[1]-PT_z[0])/(dz)))
    Fh[-1,:,:] =         (2*omega*slat_2d[:,:]*clat_2d[:,:]) * ( Term1[-1,:,:]*ve[-1,:,:]*PT_e[-1,:,:]/((PT_z[-1]-PT_z[-2])/(dz)))
    
    ### Vertical convergence of eddy heat flux (nplev_in, nlat,nlon) ###
    Fh_div = np.zeros((nplev_in, nlat, nlon))
    Fh_div[:,:,:] = -((Fh[2:,:,:] - Fh[0:nplev-2,:,:])/(2*dz))/Term1[1:nplev-1] 
    
    ##### Column averaged eddy heat flux convergence (after column averaged, it is equaivlanet to surface eddy heat flux at z=0, see the approximation eqaution in Huang's paper) ########
    Fh_div_column = np.zeros((nlat, nlon))
    Fh_div_column[:,:] = (2*omega*slat_2d[:,:]*clat_2d[:,:]/H2) * ( Term1[1,:,:]*ve[1,:,:]*PT_e[1,:,:]/(PT_z[2]-PT_z[0]) + ve[0,:,:]*PT_e[0,:,:]/(2*(PT_z[1]-PT_z[0])) )*dz
    
    return Fh, Fh_div, Fh_div_column
    

def eddy_kinetic_energy(H, ua,va,lat,lon, zmax, dz, nplev):
    import numpy as np
    from math import exp
        
    nlat=len(lat)
    nlon = len(lon)
    eke = np.zeros((nplev, nlat,nlon))
    u_bar = np.mean(ua,axis=2); v_bar = np.mean(va,axis=2)
    eke = ((ua-u_bar[:,:,np.newaxis])**2 + (va-v_bar[:,:,np.newaxis])**2)/2
    
    nplev_in = nplev-2                        ## inner level

    z = np.arange(0,zmax+1,dz) 
    z = z[1:nplev-1] 
    
    rho = np.array([exp(-z[i]/H) for i in np.arange(nplev_in)])         ## Density in pseudoheight coordinate
    eke_rho = eke[1:nplev-1,:,:] * rho[:,np.newaxis,np.newaxis]      
    eke_column = eke_rho[:,:,:].sum(axis = 0) / rho.sum(axis=0) 
    
    return eke, eke_column
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    