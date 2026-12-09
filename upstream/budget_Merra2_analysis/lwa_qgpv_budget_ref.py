###### This moduel is to calculate the zonally symmteric eddy free reference state: Uref(nplev, nlat_half) and Tref(nplev, nlat_half) ######
###### This moduel includes both the direct solver (matric inversion) and the SOR solver
###### This moduel return the Uref and Tref for one hemisphere (0-90N) or (-90S-0)

def direct_solver(a, r, rkappa, H, omega, bc, jb, jd, fawa, ubar, tbar, tb, qref, stat, ck_avort, z, dz, kmax, lat, hemipshere):
    
    from math import exp
    from math import pi
    import numpy as np
    

    ###### Define NH and SH, make sure SH and NH have the same structure (0-90N and 0-90S) ######
    nlat=len(lat)
    lat_mid = int(nlat/2)
    lat_SH = lat[0:lat_mid+1]   
    lat_NH = lat[lat_mid:]
    
    
    ###### IMPORTANT: for SH, the latitude SHOULD be filpped to (0-90S)  ######
    if hemipshere==1:
        lat_cal = lat_NH
    else:
        lat_cal = lat_SH[::-1]                  ### flip the latitude, lat starts from 0 to -90
        qref = qref[:,::-1]      
        tbar = tbar[:,::-1]
        ck_avort = ck_avort[:,::-1]
        
    nlat = len(lat_cal)    
    dlat = (lat_cal[1] - lat_cal[0]) * pi /180  ### Note for SH, dlat should be negative
    

    ###### Normalize qref by sin ######
    qref_over_cor = np.zeros((kmax, nlat))
    cor = np.sin(lat_cal[1:]*pi/180)
    qref_over_cor[:,1:] = qref[:,1:]/cor[np.newaxis, :]
    qref_over_cor[:,0] = 2*qref_over_cor[:,1] - qref_over_cor[:,2]    
    
    
    ###### The direct solver (matrix inversion) ###### 
    ###### This method is to find the relationship of Uref between the consectutive two layer, Pk+1 = SkPk + Tk, where Pk is the kth layer Uref vector ######
    ###### The iterative parameter Sk and Tk can be calculated from top to bottom, since the value of Sk and Tk at top is well defined ######
    ###### Finally Pk is calcualted from bottom to top with Uref at the surface defined to be 0 ######
    
    ### define variables ###    
    sjk = np.zeros((kmax-1, jd-2,jd-2))
    tjk = np.zeros((kmax-1, jd-2))
    
    ### Define uref, tref
    uref =    np.zeros((kmax, jd))        ### Now Uref and Tref starts from jb, so jd (86) latitudes in total, 5N-90N, 5S-90S
    tref =    np.zeros((kmax, jd)) 

    ### The inversion calculation is only for inner latitudes from 6N to 89N, 5N and 90N is regarded as boundary condition
    ### We first define the SK, Tk at the top level (e.g. k=kmax=48km) based on the boundary condition ###
    for jj in np.arange(jb+1,nlat-1):
        j = jj-jb  
        phi0 = lat_cal[jj]*pi/180
        cos0 = np.cos(phi0)
        sin0 = np.sin(phi0)
        tjk[kmax-2, j-1] = -dz * r * cos0 * exp(-z[kmax-2]*rkappa/H)
        tjk[kmax-2, j-1] = tjk[kmax-2, j-1] * (tbar[kmax-1, j+1]-tbar[kmax-1, j-1])
        tjk[kmax-2, j-1] = tjk[kmax-2, j-1] / (4.*omega*sin0*dlat*H*a)
        
        sjk[kmax-2, j-1,j-1] = 1.
    
    
    ### Then we sweep down for Sk and Tk within inner levels from kmax-1 to the second level, e.g. from 47km to 1km
    for k in np.arange(kmax-2, 0, -1):     ## k from 47 to 1
        ### define variables ###    
        sjj = sjk[k,:,:] 
        qjj = np.zeros((jd-2,jd-2))
        djj = np.zeros((jd-2,jd-2))
        cjj = np.zeros((jd-2,jd-2))
        rj = np.zeros((jd-2))
        for jj in np.arange(jb+1,nlat-1):  ## jj from 6 to 89
            j = jj-jb                      ## j  from 1 to 84           
            phi0 = lat_cal[jj]*pi/180
            phip = lat_cal[jj]*pi/180 + 0.5*dlat
            phim = lat_cal[jj]*pi/180 - 0.5*dlat
            cos0 = np.cos(phi0)
            cosp = np.cos(phip)
            cosm = np.cos(phim)
            sin0 = np.sin(phi0)
            sinp = np.sin(phip)
            sinm = np.sin(phim)
        
 
            zp = 0.5*(z[k+1]+z[k])
            zm = 0.5*(z[k-1]+z[k])
            statp = 0.5*(stat[k+1]+stat[k])  ### stat is the static stability ###
            statm = 0.5*(stat[k-1]+stat[k])
            fact = 4*omega*omega*H*a*a*sin0*dlat*dlat/(dz*dz*r*cos0)
            amp = exp(-zp/H)*exp(rkappa*zp/H)/statp
            amp = amp*fact*exp(z[k]/H)
            amm = exp(-zm/H)*exp(rkappa*zm/H)/statm
            amm = amm*fact*exp(z[k]/H)
            
            ajk = 1./(sinp*cosp)
            bjk = 1./(sinm*cosm)
            cjk = amp
            djk = amm
            ejk = ajk+bjk+cjk+djk
            fjk = -0.5*a*dlat*(qref_over_cor[k, jj+1]-qref_over_cor[k, jj-1])  
            
            ### North-South boundary conditions ###
            uref[k,jd-1] = 0  ### Pole is 0
            if bc == 1:
                uref[k,0] = ck_avort[k,jb]/(2*np.pi*a) - omega*a* (np.cos(lat_cal[jb]*pi/180))**2  ### The equatorward boundary is defined by Kelvin circulation
            elif bc == 2:
                uref[k,0] = ubar[k,jb] + fawa[k,jb]                                                ### The equatorward boundary is defined by ubar + fawa

            
            ### Specify rk ###
            rj[j-1] = fjk
            if j==1:
                rj[j-1] = fjk-bjk*uref[k,0]
            if j==jd-2:
                rj[j-1] = fjk-ajk*uref[k,jd-1]

            
            
            ### Specify Ck and Dk ###
            cjj[j-1,j-1] = cjk
            djj[j-1,j-1] = djk
            
            ### Specify Qk ###
            qjj[j-1,j-1] = -ejk
            if j-1>=0 and j-1< jd-3:
                qjj[j-1,j] = ajk
            if j-1 > 0 and j-1 <= jd-3:
                qjj[j-1,j-2] = bjk
        
        
        
        ### Compute Qk + Ck*Sk ###
        ### Note this is matric multiplication ###
        qjj = qjj + np.matmul(cjj,sjj) 
        
        
        ######### Then do the matric inersion #########
        ### This is (Q+C*S)-1
        qjj = np.linalg.inv(qjj)
        
        
        ######### After inversion #########
        tj = tjk[k,:]
        sjk[k-1,:,:] =  -np.matmul(qjj,djj)
        
        ### evaluate rk - CkTk ###
        yj = rj - np.matmul(cjj,tj)  ###yj is column vector with length jd-2
        
        
        ### evaluate Tk-1 ###
        tjk[k-1,:] = np.matmul(qjj,yj)
        
        
    ######### upward_sweep #########
    pjk = np.zeros((kmax, jd-2))
    pjk[0,:] = 0.  ### the surface uref is defined to be 0 
    
    for k in np.arange(0,kmax-1):   ### k from 0km to 47km
        pj = pjk[k,:]
        sjj = sjk[k,:,:]
        tj = tjk[k,:]
        
        pjk[k+1,:] = np.matmul(sjj,pj)+tj
        
    ### Recover uref ####
    uref[:,1:jd-1] = pjk[:,:]   ### The two north/south boundary values are previouly defined, here only for inner latitudes
    
    ### Corner boundary conditions ###
    uref[0,0] = 0.      # surface, lat = jb (e.g. 5N)
    uref[0,jd-1] = 0.   # surface, lat = 90N/S
    
    # top level, lat = jb #
    if bc == 1:
        uref[kmax-1, 0] = ck_avort[kmax-1, jb]/(2*np.pi*a) - omega * a * (np.cos(lat_cal[jb]*pi/180))**2
    elif bc == 2:
        uref[kmax-1,0] = ubar[kmax-1,jb] + fawa[kmax-1,jb]
    
    # top level, lat = 90N/S #  
    uref[kmax-1, jd-1] = 0
    
    ### Divide by cos phi to recover Uref
    for jj in np.arange(jb,nlat-1):    ### lat from 5N to 89N
        j = jj-jb  
        phi0 = lat_cal[jj]*pi/180
        uref[:,j] = uref[:,j]/np.cos(phi0)
    
    uref[:,jd-1] = 2.*uref[:,jd-2]-uref[:,jd-3]
    
    
    ######### Compute Tref #########
    tg = np.zeros((kmax))
    ### This calculation is for innter points, e.g. 1km-47km and 6N-89N ###
    for k in np.arange(1,kmax-1):
        t00 = 0.
        zz = z[k]
        tref[k,0] = t00
        tref[k,1] = t00
        
        ### calculate tref based on thermal wind balance with uref ###
        for j in np.arange(1, jd-1):
            cor = 2.*omega*np.sin(lat_cal[j+jb]*pi/180)
            uz = ( uref[k+1,j] - uref[k-1,j] )/ (2.*dz)
            ty = -cor*uz*a*H*exp(rkappa*zz/H)
            ty = ty/r
            tref[k,j+1] = tref[k,j-1] + 2.*ty*dlat
        
            
        ### Global average tref ###
        tg[k]=0.
        wt =0.
        for jj in np.arange(jb,nlat):
            j = jj-jb
            tg[k] = tg[k]+np.cos(lat_cal[jj]*pi/180)*tref[k,j]
            wt = wt + np.cos(lat_cal[jj]*pi/180)
            
        tg[k] = tg[k]/wt
        
        
        tres = tb[k]-tg[k]
        tref[k,:] = tref[k,:] + tres
    
    tref[0,:] = tref[1,:]-tb[1]+tb[0]
    tref[kmax-1, :] = tref[kmax-2, :]-tb[kmax-2]+tb[kmax-1]
    
    ###### Flip the SH back to normal: -90-0 ######
    if hemipshere==1:
        uref = uref
        tref = tref
    else:
        uref = uref[:,::-1]
        tref = tref[:,::-1]   
    return uref, tref




def SOR(a,r, rkappa, H, omega, rjac, eps, bc, fawa, ubar, tbar,  tb, qref, stat, ck_avort, maxits, jb, jd, nplev, lat, dz, z, hemipshere):
    
    from math import exp
    from math import pi
    import numpy as np
    
    half = 0.5
    qtr = 0.25
    one = 1.

    ##### lat, z, dlat, dz ######
    nlat = len(lat)
    lat_mid = int(nlat/2)
    lat_SH = lat[0:lat_mid+1]
    lat_NH = lat[lat_mid:]
    
    ###### IMPORTANT: for SH, the latitude SHOULD be filpped to (0-90S)  ######
    if hemipshere==1:
        lat_cal = lat_NH
    else:
        lat_cal = lat_SH[::-1]                  ### flip the latitude, lat starts from 0 to -90
        qref = qref[:,::-1]      
        tbar = tbar[:,::-1]
        ubar = ubar[:,::-1]
        fawa = fawa[:,::-1]
        ck_avort = ck_avort[:,::-1]
    
    nlat = len(lat_cal)    
    dlat = (lat_cal[1] - lat_cal[0]) * pi /180  ### Note for SH, dlat should be negative
    
    ##### Normalize qref by the Coriolis parameter #####
    qref_over_cor = np.zeros((nplev, nlat))
    cor = 2*omega*np.sin(lat_cal[1:]*pi/180)
    qref_over_cor[:, 1:] = qref[:,1:]/cor[np.newaxis,:]
    qref_over_cor[:,0] = 2*qref_over_cor[:,1] - qref_over_cor[:,2]
    
    
    ##### SOR (elliptic solver a la Numerical Recipes) #####
    ajk = np.zeros((nplev, jd))
    bjk = np.zeros((nplev, jd))
    cjk = np.zeros((nplev, jd))
    djk = np.zeros((nplev, jd))
    ejk = np.zeros((nplev, jd))
    fjk = np.zeros((nplev, jd))
    uref = np.zeros((nplev,jd))
    
    for jj in np.arange(jb+1,nlat-1):  ## jj from 6 to 89
        j = jj-jb                      ## j  from 1 to 84           
        phi0 = lat_cal[jj]*pi/180
        phip = lat_cal[jj]*pi/180 + 0.5*dlat
        phim = lat_cal[jj]*pi/180 - 0.5*dlat
        cos0 = np.cos(phi0)
        cosp = np.cos(phip)
        cosm = np.cos(phim)
        sin0 = np.sin(phi0)
        sinp = np.sin(phip)
        sinm = np.sin(phim)
        
        for k in np.arange(1,nplev-1):
            zp = 0.5*(z[k+1]+z[k])
            zm = 0.5*(z[k-1]+z[k])
            statp = 0.5*(stat[k+1]+stat[k])  ### stat is the static stability ###
            statm = 0.5*(stat[k-1]+stat[k])
            fact = 4*omega*omega*H*a*a*sin0*dlat*dlat/(dz*dz*r*cos0)
            amp = exp(-zp/H)*exp(rkappa*zp/H)/statp
            amp = amp*fact*exp(z[k]/H)
            amm = exp(-zm/H)*exp(rkappa*zm/H)/statm
            amm = amm*fact*exp(z[k]/H)
            ajk[k,j] = 1./(sinp*cosp)
            bjk[k,j] = 1./(sinm*cosm)
            cjk[k,j] = amp
            djk[k,j] = amm
            ejk[k,j] = -ajk[k,j]-bjk[k,j]-cjk[k,j]-djk[k,j]
            fjk[k,j] = -omega*a*dlat*(qref_over_cor[k,jj+1]-qref_over_cor[k,jj-1])

            
    anormf = np.sum(abs(fjk[1:-1,1:-1])) ### This variable is to stop the iteration
    
    w =1 ### This is the parameter for SOR ###
    
    niter = 0
    for nnn in np.arange(maxits):
        niter+=1
        anorm = 0
        for jj in np.arange(jb+1,nlat-1):  ## jj from 6 to 89
            j = jj-jb                      ## j  from 1 to 84
            for k in np.arange(1,nplev-1):
                if (j+k)%2 == (nnn+1)%2:
                    resid = ajk[k,j]*uref[k,j+1] + bjk[k,j]*uref[k,j-1] +cjk[k,j]*uref[k+1,j] +djk[k,j]*uref[k-1,j] +ejk[k,j]*uref[k,j] -fjk[k,j]
                
                    anorm +=abs(resid)
                    
                    if ejk[k,j]!=0:
                        uref[k,j] = uref[k,j] - w*resid/ejk[k,j]
                        
                    if ejk[k,j] == 0:
                        uref[k,j] = 0.
            
            ## Surface boundary condition ##
            uref[0,j] = 0 
            
            ## Use thermal wind balance to give the upper boundary condition ##
            phi0 = np.deg2rad(lat_cal[jj])
            uz = dz*r*np.cos(phi0) * exp(-z[-2]*rkappa/H)
            uz = uz*(tbar[-2,jj+1]-tbar[-2,jj-1])/(2*omega*np.sin(phi0)*dlat*H*a)
            uref[-1,j] = uref[-3,j]-uz
            
        ## Polar boundary condition
        uref[:,-1] = 0

        ## Equatorward boundary condition 
        if bc == 1:
            uref[:,0] = ck_avort[:,jb]/(2*np.pi*a) - omega*a* (np.cos(lat_cal[jb]*pi/180))**2  ### The equatorward boundary is defined by Kelvin circulation
        elif bc == 2:
            uref[:,0] = ubar[:,jb] + fawa[:,jb]
            
        uref[0,0] = 0
        
        ## w changes with iteration ##
        if nnn==0:
            w = one/(one-half*rjac**2)
        else:
            w = one/(one-qtr*rjac**2*w)
        
        ## accuracy and torlence (when to stop the itration?) ##
        if (nnn>0) & (anorm<eps*anormf):
            break
    
    ## converge and not converge ##
    if niter==maxits:
        print('Maxits exceeded')
        uref[:,:] = 0
    else:
        print(anorm)
        print(eps*anormf)
        print('converged at:')
        print(nnn)  
        
        ### Divide by cos phi to recover Uref
        for jj in np.arange(jb,nlat-1):    ### lat from 5N to 89N
            j = jj-jb  
            phi0 = lat_cal[jj]*pi/180
            uref[:,j] = uref[:,j]/np.cos(phi0)
        
        uref[:,jd-1] = 2.*uref[:,jd-2]-uref[:,jd-3]
           
        
        
    tref = np.zeros((nplev, jd))
    tg = np.zeros((nplev))
    ## compute tref based on thermal wind balance ##
    for k in np.arange(1,nplev-1):
        t00 = 0.
        zz = z[k]
        tref[k,0] = t00  
        tref[k,1] = t00
        
        ### calculate tref based on thermal wind balance with uref ###
        for j in np.arange(1, jd-1):
            cor = 2.*omega*np.sin(lat_cal[j+jb]*pi/180)
            uz = ( uref[k+1,j] - uref[k-1,j] )/ (2.*dz)
            ty = -cor*uz*a*H*exp(rkappa*zz/H)
            ty = ty/r
            tref[k,j+1] = tref[k,j-1] + 2.*ty*dlat
        
        ### Global average tref ###
        tg[k]=0.
        wt =0.
        for jj in np.arange(jb,nlat):
            j = jj-jb
            tg[k] = tg[k]+np.cos(lat_cal[jj]*pi/180)*tref[k,j]
            wt = wt + np.cos(lat_cal[jj]*pi/180)
            
        tg[k] = tg[k]/wt
        
        
        tres = tb[k]-tg[k]
        tref[k,:] = tref[k,:] + tres
    
    tref[0,:] = tref[1,:]-tb[1]+tb[0]
    tref[nplev-1, :] = tref[nplev-2, :]-tb[nplev-2]+tb[nplev-1]
            
    ###### Flip the SH back to normal: -90-0 ######
    if hemipshere==1:
        uref = uref
        tref = tref
    else:
        uref = uref[:,::-1]
        tref = tref[:,::-1]  
    
    return uref, tref