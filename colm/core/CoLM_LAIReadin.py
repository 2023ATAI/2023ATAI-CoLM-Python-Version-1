#-----------------------------------------------------------------------
   # DESCRIPTION:
   #Read in the LAI, the LAI dataset was created by Yuan et al. (2011)
   # ! http://globalchange.bnu.edu.cn
   # !
   # ! Created by Yongjiu Dai, March, 2014
#-----------------------------------------------------------------------
import numpy as np
from ..utils import global_cache

def LAI_readin (year, time, dir_landdata, srfdata):
    if global_cache.nl_colm_default['LULC_USGS']:
        # Maximum fractional cover of vegetation [-]
        vegc = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0,
                1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    # ! READ in Leaf area index and stem area index
    landdir = dir_landdata.strip() + '/LAI'

    if global_cache.nl_colm_default['SinglePoint']:
        if not global_cache.nl_colm_default['URBAN_MODEL']:
            iyear = np.where(srfdata.SITE_LAI_year == year)[0]
            if not global_cache.nl_colm_default['DEF_LAI_MONTHLY']:
                itime = (time - 1) // 8 + 1

    if global_cache.nl_colm_default['LULC_USGS'] or global_cache.nl_colm_default['LULC_IGBP']:
        #!TODO-done: need to consider single point for urban model
        if global_cache.nl_colm_default['SinglePoint']:
            if not global_cache.nl_colm_default['URBAN_MODEL']:
                if  global_cache.nl_colm_default['DEF_LAI_MONTHLY']:
                    global_cache.VTV.tlai = srfdata.SITE_LAI_monthly(time, iyear)
                    global_cache.VTV.tsai = srfdata.SITE_SAI_monthly(time, iyear)
                else:
                    global_cache.VTV.tlai = srfdata.SITE_LAI_8day(itime, iyear)
        else:
            pass

        if global_cache.mpi.p_is_worker:
            if global_cache.landpatch.numpatch > 0:
                for npatch in range (global_cache.landpatch.numpatch):
                    m = global_cache.VTI.patchclass[npatch] - 1
                    if global_cache.nl_colm_default['URBAN_MODEL']:
                        pass
                    if m == 0:
                        global_cache.VTV.fveg[npatch] = 0.
                        global_cache.VTV.tlai[npatch] = 0.
                        global_cache.VTV.tsai[npatch] = 0.
                        global_cache.VTV.green[npatch] = 0.
                    else:
                        global_cache.VTV.fveg[npatch] = global_cache.const_lc.fveg0[m]  #!fraction of veg. cover
                        if global_cache.const_lc.fveg0[m] > 0:
                            global_cache.VTV.tlai[npatch] = global_cache.VTV.tlai[npatch]/global_cache.const_lc.fveg0[m]  #!leaf area index
                            if global_cache.nl_colm_default['DEF_LAI_MONTHLY']:
                                global_cache.VTV.tsai[npatch] = global_cache.VTV.tsai[npatch] / global_cache.const_lc.fveg0[m] #!stem are index
                            else:
                                global_cache.VTV.tsai[npatch] = global_cache.const_lc.sai0[m]
                            global_cache.VTV.green[npatch] = 1.
                        else:
                            global_cache.VTV.tlai[npatch] = 0.
                            global_cache.VTV.tsai[npatch] = 0.
                            global_cache.VTV.green[npatch] = 0.

        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            pass




