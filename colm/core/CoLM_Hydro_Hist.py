import numpy as np
from ..utils import global_cache

class CoLM_Hydro_Hist(object):
    def __init__(self) -> None:
        self.a_wdsrf_hru = None
        self.a_veloc_hru = None
        self.a_xsubs_bsn = None
        self.a_xsubs_hru = None
        self.a_height_riv = None
        self.a_veloct_riv = None
        self.a_discharge = None

    def hist_basin_init(self):
        if global_cache.numhru > 0:
            self.a_wdsrf_hru = np.zeros(global_cache.numhru, dtype=np.float64)
            self.a_veloc_hru = np.zeros(global_cache.numhru, dtype=np.float64)
            self.a_xsubs_hru = np.zeros(global_cache.numhru, dtype=np.float64)

        if global_cache.numelm > 0:
            self.a_height_riv = np.zeros(global_cache.numelm, dtype=np.float64)
            self.a_veloct_riv = np.zeros(global_cache.numelm, dtype=np.float64)
            self.a_discharge = np.zeros(global_cache.numelm, dtype=np.float64)
            self.a_xsubs_bsn = np.zeros(global_cache.numelm, dtype=np.float64)

        self.flush_acc_fluxes_basin()

    def flush_acc_fluxes_basin(self):
        nac_basin = 0

        if global_cache.numelm > 0:
            self.a_height_riv[:] = global_cache.var_global.spval
            self.a_veloct_riv[:] = global_cache.var_global.spval
            self.a_discharge[:] = global_cache.var_global.spval
            self.a_xsubs_bsn[:] = global_cache.var_global.spval

        if global_cache.numhru > 0:
            self.a_wdsrf_hru[:] = global_cache.var_global.spval
            self.a_veloc_hru[:] = global_cache.var_global.spval
            self.a_xsubs_hru[:] = global_cache.var_global.spval