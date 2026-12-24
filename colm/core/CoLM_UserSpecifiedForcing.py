import numpy as np 
from . import CoLM_Qsadv
from ..utils import global_cache

class UserSpecifiedForcing:
    def __init__(self, DEF_USE_CBL_HEIGHT):        
        self.DEF_USE_CBL_HEIGHT = DEF_USE_CBL_HEIGHT
        self.dir_forcing = global_cache.nl_colm_forcing['DEF_dir_forcing']
        self.regbnd = global_cache.nl_colm_forcing['DEF_forcing']['regbnd']

        self.dataset = global_cache.nl_colm_forcing['DEF_forcing']['dataset']
        self.has_missing_value = global_cache.nl_colm_forcing['DEF_forcing']['has_missing_value']
        self.NVAR = global_cache.nl_colm_forcing['DEF_forcing']['NVAR']
        NVAR_default = self.NVAR
        if self.DEF_USE_CBL_HEIGHT:
            self.NVAR += 1

        self.regional = global_cache.nl_colm_forcing['DEF_forcing']['regional']

        self.fprefix = ["" for _ in range(self.NVAR)]
        self.vname = ["" for _ in range(self.NVAR)]
        self.tintalgo = ["" for _ in range(self.NVAR)]

        self.solarin_all_band = global_cache.nl_colm_forcing['DEF_forcing']['solarin_all_band']
        self.HEIGHT_V = global_cache.nl_colm_forcing['DEF_forcing']['HEIGHT_V']
        self.HEIGHT_T = global_cache.nl_colm_forcing['DEF_forcing']['HEIGHT_T']
        self.HEIGHT_Q = global_cache.nl_colm_forcing['DEF_forcing']['HEIGHT_Q']

        self.startyr = global_cache.nl_colm_forcing['DEF_forcing']['startyr']
        self.startmo = global_cache.nl_colm_forcing['DEF_forcing']['startmo']
        self.endyr = global_cache.nl_colm_forcing['DEF_forcing']['endyr']
        self.endmo = global_cache.nl_colm_forcing['DEF_forcing']['endmo']

        self.dtime = global_cache.nl_colm_forcing['DEF_forcing']['dtime']
        self.offset = global_cache.nl_colm_forcing['DEF_forcing']['offset']

        self.leapyear = global_cache.nl_colm_forcing['DEF_forcing']['leapyear']
        self.data2d = global_cache.nl_colm_forcing['DEF_forcing']['data2d']
        self.hightdim = global_cache.nl_colm_forcing['DEF_forcing']['hightdim']
        self.dim2d = global_cache.nl_colm_forcing['DEF_forcing']['dim2d']

        self.latname = global_cache.nl_colm_forcing['DEF_forcing']['latname']
        self.lonname = global_cache.nl_colm_forcing['DEF_forcing']['lonname']
        self.groupby = global_cache.nl_colm_forcing['DEF_forcing']['groupby']

        for ivar in range(NVAR_default):
            self.fprefix[ivar] = global_cache.nl_colm_forcing['DEF_forcing']['fprefix'][ivar]
            self.vname[ivar] = global_cache.nl_colm_forcing['DEF_forcing']['vname'][ivar]
            self.tintalgo[ivar] = global_cache.nl_colm_forcing['DEF_forcing']['tintalgo'][ivar]

        if self.DEF_USE_CBL_HEIGHT:
            self.fprefix[self.NVAR-1] = global_cache.nl_colm_forcing['DEF_forcing']['CBL_fprefix']
            self.vname[self.NVAR-1] = global_cache.nl_colm_forcing['DEF_forcing']['CBL_vname']
            self.tintalgo[self.NVAR-1] = global_cache.nl_colm_forcing['DEF_forcing']['CBL_tintalgo']
            self.dtime[self.NVAR-1] = global_cache.nl_colm_forcing['DEF_forcing']['CBL_dtime']
            self.offset[self.NVAR-1] = global_cache.nl_colm_forcing['DEF_forcing']['CBL_offset']

    def metfilename(self, year, month, day, var_i):
        yearstr = year
        monthstr = month
        case = self.dataset
        metfilename = ""

        if month <10:
            monthstr = '0' + str(month)

        if case == 'PRINCETON':
            metfilename = '/'+ self.fprefix[var_i]+ str(yearstr) + '-' + str(yearstr) + '.nc'
        elif case == 'GSWP3':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + '-' + str(monthstr) + '.nc'
        elif case == 'QIAN':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + '-' + str(monthstr) + '.nc'
        elif case == 'CRUNCEPV4':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + '-' + str(monthstr) + '.nc'
        elif case == 'CRUNCEPV7':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + '-' + str(monthstr) + '.nc'
        elif case == 'ERA5LAND':
            metfilename = '/' + self.fprefix[var_i] + '_' + str(yearstr) + '_' + str(monthstr)

            if var_i==1:
                metfilename = metfilename + '_2m_temperature.nc'
            elif var_i==2:
                metfilename = metfilename + '_specific_humidity.nc'
            elif var_i == 3:
                metfilename = metfilename + '_surface_pressure.nc'
            elif var_i == 4:
                metfilename = metfilename + '_total_precipitation_m_hr.nc'
            elif var_i==5:
                metfilename = metfilename + '_10m_u_component_of_wind.nc'
            elif var_i==6:
                metfilename = metfilename + '_10m_v_component_of_wind.nc'
            elif var_i==7:
                metfilename = metfilename + '_surface_solar_radiation_downwards_w_m2.nc'
            elif var_i==8:
                metfilename = metfilename + '_surface_thermal_radiation_downwards_w_m2.nc'
        elif case == 'ERA5':
            metfilename = '/' + self.fprefix[var_i] + '_' + str(yearstr) + '_' + str(monthstr)
            if var_i==1:
                metfilename = metfilename + '_2m_temperature.nc4'
            elif var_i==2:
                metfilename = metfilename + '_q.nc4'
            elif var_i == 3:
                metfilename = metfilename + '_surface_pressure.nc4'
            elif var_i == 4:
                metfilename = metfilename + '_mean_total_precipitation_rate.nc4'
            elif var_i==5:
                metfilename = metfilename + '_10m_u_component_of_wind.nc4'
            elif var_i==6:
                metfilename = metfilename + '_10m_v_component_of_wind.nc4'
            elif var_i==7:
                metfilename = metfilename + '_mean_surface_downward_short_wave_radiation_flux.nc4'
            elif var_i==8:
                metfilename = metfilename + '_mean_surface_downward_long_wave_radiation_flux.nc4'
        elif case == 'MSWX':
            metfilename = '/' + self.fprefix[var_i] + '_' + str(yearstr) + '_' + str(monthstr) + '.nc'
        elif case == 'WFDE5':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + str(monthstr) + '_v2.0.nc'
        elif case == 'CRUJRA':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + '.365d.noc.nc'
        elif case == 'WFDEI':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + '-' + str(monthstr) + '.nc'
        elif case == 'JRA3Q':
            metfilename = '/' + self.fprefix[var_i] + '_' + str(yearstr) + '_' + str(monthstr) + '.nc'
        elif case == 'JRA55':
            metfilename = '/' + self.fprefix[var_i] + '_' + str(yearstr) + '.nc'
        elif case == 'GDAS':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + str(monthstr) + '.nc4'
        elif case == 'CLDAS':
            metfilename = '/' + self.fprefix[var_i] + '-' + str(yearstr) + str(monthstr) + '.nc'
        elif case == 'CMFD':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + str(monthstr) + '.nc4'
        elif case == 'CMIP6':
            metfilename = '/' + self.fprefix[var_i] + '_' + str(yearstr) + '.nc'
        elif case == 'CMIP6':
            metfilename = '/' + self.fprefix[var_i] + str(yearstr) + str(monthstr) + '.nc'
        elif case == 'POINT':
            metfilename = '/' + self.fprefix[1]

        if self.DEF_USE_CBL_HEIGHT:
            if var_i == 9:
                metfilename = '/' + self.fprefix[9] + '_' + str(yearstr) + '_' + str(monthstr) + '_boundary_layer_height.nc4'
        return metfilename

    def metpreprocess(self, grid, forcn):
        for iblkme in range(global_cache.gblock.nblkme):
            ib = global_cache.gblock.xblkme[iblkme]
            jb = global_cache.gblock.yblkme[iblkme]

            for j in range(grid.ycnt[jb]):
                for i in range(grid.xcnt[ib]):
                    if self.dataset == 'PRINCETON':
                        # Implement PRINCETON logic
                        _, _, qsat_tmp, _ = CoLM_Qsadv.qsadv(forcn[0].val[i, j], forcn[2].val[i, j])
                        if qsat_tmp < forcn[1].val[i, j]:
                            forcn[1].val[i, j] = qsat_tmp
                    elif self.dataset == 'GSWP2':
                        # Implement GSWP2 logic
                        _, _, qsat_tmp, _ = CoLM_Qsadv.qsadv(forcn[0].val[i, j], forcn[2].val[i, j])
                        if qsat_tmp < forcn[1].val[i, j]:
                            forcn[1].val[i, j] = qsat_tmp
                    elif self.dataset == 'GSWP3':
                        # Implement GSWP3 logic
                        if forcn[0].blk[ib,jb].val[i,j] < 212.0:
                            forcn[0].blk[ib,jb].val[i,j] = 212.0
                        if forcn[3].blk[ib,jb].val[i,j] < 0.0:
                            forcn[3].blk[ib,jb].val[i,j] = 0.0
                        _, _, qsat_tmp, _ = CoLM_Qsadv.qsadv(forcn[0].blk[ib,jb].val[i,j], forcn[2].blk[ib,jb].val[i,j])
                        if qsat_tmp < forcn[1].blk[ib,jb].val[i,j]:
                            forcn[1].blk[ib,jb].val[i,j] = qsat_tmp
                    elif self.dataset == 'QIAN':
                        # Implement QIAN logic
                        _, _, qsat_tmp, _ = CoLM_Qsadv.qsadv(forcn[0].val[i, j], forcn[2].val[i, j])
                        if qsat_tmp < forcn[1].val[i, j]:
                            forcn[1].val[i, j] = qsat_tmp
                        e = forcn[2].val[i, j] * forcn[1].val[i, j] / (0.622 + 0.378 * forcn[1].val[i, j])
                        ea = 0.70 + 5.95e-05 * 0.01 * e * np.exp(1500.0 / forcn[0].val[i, j])
                        forcn[7].val[i, j] = ea * 5.670373e-8 * forcn[0].val[i, j]**4
                    # Continue implementing other cases...
