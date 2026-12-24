# 读取nc文件
# import xarray as xr
from netCDF4 import Dataset
import numpy as np

def ncio_write_out(array_ai, array_ph, array_obs, name_file ="output_"):
    len_array = len(array_ai)
    with Dataset('./output/'+name_file+'ai.nc', 'w',format='NETCDF4') as ncfile:
        ncfile.createDimension("dim",len_array)
        nc_var = ncfile.createVariable('data',np.float64,('dim',))
        nc_var[:] = array_ai

    with Dataset('./output/'+name_file+'ph.nc', 'w',format='NETCDF4') as ncfile:
        ncfile.createDimension("dim",len_array)
        nc_var = ncfile.createVariable('data',np.float64,('dim',))
        nc_var[:] = array_ph

    with Dataset('./output/'+name_file+'obs.nc', 'w',format='NETCDF4') as ncfile:
        ncfile.createDimension("dim",len_array)
        nc_var = ncfile.createVariable('data',np.float64,('dim',))
        nc_var[:] = array_obs

