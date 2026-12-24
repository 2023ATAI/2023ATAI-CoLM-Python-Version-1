import numpy as np
import os
from .CoLM_Grid import Grid_type, GridConcatType
from .CoLM_Mapping_Pset2Grid import MappingPset2Grid
from .CoLM_DataType import DataType
from .CoLM_NetCDFSerial import NetCDFFile
from ..utils import global_cache

class CoLM_HistGridded:
    def __init__(self):
        self.ghist = Grid_type()
        self.mp2g_hist = MappingPset2Grid()
        self.mp2g_hist_urb = MappingPset2Grid()
        self.hist_concat = GridConcatType()
        self.hist_data_id = 0
        self.netcdffile = NetCDFFile()
        self.datatype = DataType()

    def hist_gridded_init(self, gforc):
        if global_cache.nl_colm_default['DEF_hist_grid_as_forcing']:
            self.ghist.define_by_copy(gforc)
        else:
            self.ghist.define_by_res(global_cache.nl_colm_default['DEF_hist_lon_res'], global_cache.nl_colm_default['DEF_hist_lat_res'])

        self.mp2g_hist.build(global_cache.landpatch.landpatch, self.ghist)

        self.hist_concat.set(self.ghist)

        if global_cache.nl_colm_default['DEF_HIST_mode'] == 'one':
            self.hist_data_id = 1

    def flux_map_and_write_2d(self, acc_vec, file_hist, varname, itime_in_file, sumarea, filter, longname, units, nac):
        acc_vec = np.where(acc_vec != global_cache.var_global.spval, acc_vec / nac, acc_vec)
        flux_xy_2d = self.datatype.allocate_block_data(self.ghist)  # Assuming some allocation function
        self.mp2g_hist.map(acc_vec, flux_xy_2d, spv=global_cache.var_global.spval, msk=filter)

        # result = []
        for iblkme in range(global_cache.gblock.nblkme):
            xblk = global_cache.gblock.xblkme[iblkme]
            yblk = global_cache.gblock.yblkme[iblkme]

            for yloc in range(self.ghist.ycnt[yblk]):
                for xloc in range(self.ghist.xcnt[xblk]):

                    if sumarea.blk[xblk, yblk].val[xloc, yloc] > 0.00001:
                        if flux_xy_2d.blk[xblk, yblk].val[xloc, yloc] != global_cache.var_global.spval:
                            flux_xy_2d.blk[xblk, yblk].val[xloc, yloc] /= sumarea.blk[xblk, yblk].val[xloc, yloc]
                            # temp = flux_xy_2d.blk[xblk, yblk].val[xloc, yloc].flatten()
                            # result.append(temp)
                    else:
                        flux_xy_2d.blk[xblk, yblk].val[xloc, yloc] = global_cache.var_global.spval
                        # temp = flux_xy_2d.blk[xblk, yblk].val[xloc, yloc].flatten()
                        # result.append(temp)

        # Write the results to the history file
        compress = global_cache.nl_colm_default['DEF_HIST_CompressLevel']
        result = self.hist_write_var_real8_2d(file_hist, varname, self.ghist, itime_in_file, flux_xy_2d, compress, longname, units)
        return result

    def hist_write_var_real8_2d(self, filename, dataname, grid, itime, wdata, compress, longname, units):
        if global_cache.nl_colm_default['DEF_HIST_mode'] == 'one':
            vdata = np.full((self.hist_concat.ginfo.nlon, self.hist_concat.ginfo.nlat), global_cache.var_global.spval)

            for iyseg in range(self.hist_concat.nyseg):
                for ixseg in range(self.hist_concat.nxseg):
                    iblk = self.hist_concat.xsegs[ixseg].blk
                    jblk = self.hist_concat.ysegs[iyseg].blk
                    if global_cache.gblock.pio[iblk, jblk] == global_cache.mpi.p_iam_glb:
                        xbdsp = self.hist_concat.xsegs[ixseg].bdsp
                        ybdsp = self.hist_concat.ysegs[iyseg].bdsp
                        xgdsp = self.hist_concat.xsegs[ixseg].gdsp
                        ygdsp = self.hist_concat.ysegs[iyseg].gdsp
                        xcnt = self.hist_concat.xsegs[ixseg].cnt
                        ycnt = self.hist_concat.ysegs[iyseg].cnt

                        vdata[xgdsp:xgdsp + xcnt, ygdsp:ygdsp + ycnt] = wdata.blk[iblk, jblk].val[xbdsp:xbdsp + xcnt, ybdsp:ybdsp + ycnt]

            self.netcdffile.ncio_write_serial_time(filename, dataname, itime, vdata, 'lon', 'lat', 'time', compress)

            if itime == 1:
                self.netcdffile.ncio_put_attr_str(filename, dataname, 'long_name', longname)
                self.netcdffile.ncio_put_attr_str(filename, dataname, 'units', units)
                self.netcdffile.ncio_put_attr(filename, dataname, 'missing_value', global_cache.var_global.spval)

            # del vdata
            self.hist_data_id += 1
            return vdata

        elif global_cache.nl_colm_default['DEF_HIST_mode'] == 'block':
            for iblkme in range(global_cache.gblock.nblkme):
                iblk = global_cache.gblock.xblkme[iblkme]
                jblk = global_cache.gblock.yblkme[iblkme]

                if grid.xcnt[iblk] == 0 or grid.ycnt[jblk] == 0:
                    continue

                fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)

                self.netcdffile.ncio_write_serial_time(fileblock, dataname, itime, wdata.blk[iblk, jblk].val, 'lon', 'lat', 'time', compress)
            return None

    def flux_map_and_write_3d(self, acc_vec, file_hist, varname, itime_in_file, dim1name, lb1, ndim1, sumarea, filter,
                              longname, units, nac):
        # Local variables
        
        flux_xy_3d = None
        # If worker process
        if global_cache.mpi.p_is_worker:
            acc_vec[acc_vec != global_cache.var_global.spval] /= nac

        # If IO process
        if global_cache.mpi.p_is_io:
            flux_xy_3d = self.datatype.allocate_block_data3(self.ghist, ndim1, lb1)
            # Map the data
        self.mp2g_hist.map3d(acc_vec, flux_xy_3d, spv=global_cache.var_global.spval, msk=filter)

        if global_cache.mpi.p_is_io:
            # Loop through blocks and perform operations
            for iblkme in range(global_cache.gblock.nblkme):
                xblk = global_cache.gblock.xblkme[iblkme]
                yblk = global_cache.gblock.yblkme[iblkme]

                for yloc in range(self.ghist.ycnt[yblk]):
                    for xloc in range(self.ghist.xcnt[xblk]):
                        if sumarea.blk[xblk, yblk].val[xloc, yloc] > 0.00001:
                            for i1 in range(flux_xy_3d.lb1 -1, flux_xy_3d.ub1):
                                if flux_xy_3d.blk[xblk, yblk].val[i1, xloc, yloc] != global_cache.var_global.spval:
                                    flux_xy_3d.blk[xblk, yblk].val[i1, xloc, yloc] /= sumarea.blk[xblk, yblk].val[
                                        xloc, yloc]
                        else:
                            flux_xy_3d.blk[xblk, yblk].val[:, xloc, yloc] = global_cache.var_global.spval

            # Write the variable
            compress = global_cache.nl_colm_default['DEF_HIST_CompressLevel']
            self.hist_write_var3(file_hist, varname, dim1name, self.ghist, itime_in_file, flux_xy_3d, compress,
                                         longname, units)

    def hist_write_var3(self, filename, dataname, dim1name, grid, itime, wdata, compress, longname, units):
        # Determine mode
        if global_cache.nl_colm_default['DEF_HIST_mode'] == 'one':
            if global_cache.mpi.p_is_master:
                ndim1 = wdata.ub1 - wdata.lb1 + 1
                vdata = np.full((ndim1, self.hist_concat.ginfo.nlon, self.hist_concat.ginfo.nlat), global_cache.var_global.spval)

                for iyseg in range(self.hist_concat.nyseg):
                    for ixseg in range(self.hist_concat.nxseg):
                        iblk = self.hist_concat.xsegs[ixseg].blk
                        jblk = self.hist_concat.ysegs[iyseg].blk
                        if global_cache.gblock.pio[iblk, jblk] == global_cache.mpi.p_iam_glb:
                            xbdsp = self.hist_concat.xsegs[ixseg].bdsp
                            ybdsp = self.hist_concat.ysegs[iyseg].bdsp
                            xgdsp = self.hist_concat.xsegs[ixseg].gdsp
                            ygdsp = self.hist_concat.ysegs[iyseg].gdsp
                            xcnt = self.hist_concat.xsegs[ixseg].cnt
                            ycnt = self.hist_concat.ysegs[iyseg].cnt

                            vdata[:, xgdsp+1:xgdsp + xcnt+1, ygdsp+1:ygdsp + ycnt+1] = \
                                wdata.blk[iblk, jblk].val[:, xbdsp+1:xbdsp + xcnt+1, ybdsp+1:ybdsp + ycnt+1]

                self.netcdffile.ncio_define_dimension(filename, dim1name, ndim1)
                self.netcdffile.ncio_write_serial_time(filename, dataname, itime, vdata, dim1name, 'lon', 'lat', 'time',
                                                       compress)

                if itime == 1:
                    self.netcdffile.ncio_put_attr(filename, dataname, 'long_name', longname)
                    self.netcdffile.ncio_put_attr(filename, dataname, 'units', units)
                    self.netcdffile.ncio_put_attr(filename, dataname, 'missing_value', global_cache.var_global.spval)

                del vdata

            self.hist_data_id += 1

        elif global_cache.nl_colm_default['DEF_HIST_mode'] == 'block':
            if global_cache.mpi.p_is_io:
                for iblkme in range(global_cache.gblock.nblkme):
                    iblk = global_cache.gblock.xblkme[iblkme]
                    jblk = global_cache.gblock.yblkme[iblkme]

                    if grid.xcnt[iblk] == 0 or grid.ycnt[jblk] == 0:
                        continue

                    fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)
                    self.netcdffile.ncio_define_dimension(fileblock, dim1name, wdata.ub1 - wdata.lb1 + 1)
                    self.netcdffile.ncio_write_serial_time(fileblock, dataname, itime, wdata.blk[iblk, jblk].val,
                                                           dim1name, 'lon', 'lat', 'time', compress)

    def hist_write_var4(self, filename, dataname, dim1name, dim2name, grid, itime, wdata, compress, longname, units):
        # Determine mode
        if global_cache.nl_colm_default['DEF_HIST_mode'] == 'one':
            if global_cache.mpi.p_is_master:
                ndim1 = wdata.ub1 - wdata.lb1 + 1
                ndim2 = wdata.ub2 - wdata.lb2 + 1
                vdata = np.full((ndim1, ndim2, self.hist_concat.ginfo.nlon, self.hist_concat.ginfo.nlat), global_cache.var_global.spval)
                for iyseg in range(self.hist_concat.nyseg):
                    for ixseg in range(self.hist_concat.nxseg):
                        iblk = self.hist_concat.xsegs[ixseg].blk
                        jblk = self.hist_concat.ysegs[iyseg].blk
                        if global_cache.gblock.pio[iblk, jblk] == global_cache.mpi.p_iam_glb:
                            xbdsp = self.hist_concat.xsegs[ixseg].bdsp
                            ybdsp = self.hist_concat.ysegs[iyseg].bdsp
                            xgdsp = self.hist_concat.xsegs[ixseg].gdsp
                            ygdsp = self.hist_concat.ysegs[iyseg].gdsp
                            xcnt = self.hist_concat.xsegs[ixseg].cnt
                            ycnt = self.hist_concat.ysegs[iyseg].cnt

                            vdata[:, :, xgdsp:xgdsp + xcnt, ygdsp:ygdsp + ycnt] = \
                                wdata.blk[iblk, jblk].val[:, :, xbdsp:xbdsp + xcnt, ybdsp:ybdsp + ycnt]

                self.netcdffile.ncio_define_dimension(filename, dim1name, ndim1)
                self.netcdffile.ncio_define_dimension(filename, dim2name, ndim2)

                self.netcdffile.ncio_write_serial_time(filename, dataname, itime, vdata,
                                                       dim1name, dim2name, 'lon', 'lat', 'time', compress)

                if itime == 1:
                    self.netcdffile.ncio_put_attr(filename, dataname, 'long_name', longname)
                    self.netcdffile.ncio_put_attr(filename, dataname, 'units', units)
                    self.netcdffile.ncio_put_attr(filename, dataname, 'missing_value', global_cache.var_global.spval)

                del vdata

            self.hist_data_id += 1

        elif global_cache.nl_colm_default['DEF_HIST_mode'] == 'block':
            if global_cache.mpi.p_is_io:
                for iblkme in range(global_cache.gblock.nblkme):
                    iblk = global_cache.gblock.xblkme[iblkme]
                    jblk = global_cache.gblock.yblkme[iblkme]

                    if grid.xcnt[iblk] == 0 or grid.ycnt[jblk] == 0:
                        continue

                    fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)

                    self.netcdffile.ncio_define_dimension(fileblock, dim1name, wdata.ub1 - wdata.lb1 + 1)
                    self.netcdffile.ncio_define_dimension(fileblock, dim2name, wdata.ub2 - wdata.lb2 + 1)

                    self.netcdffile.ncio_write_serial_time(fileblock, dataname, itime,
                                                           wdata.blk[iblk, jblk].val, dim1name, dim2name, 'lon', 'lat',
                                                           'time', compress)

    def flux_map_and_write_4d(self, acc_vec, file_hist, varname, itime_in_file, dim1name, lb1, ndim1, dim2name, lb2,
                              ndim2, sumarea, filter, longname, units, nac):
        # Constants and placeholders
        flux_xy_4d = None
        # Assume acc_vec is a NumPy array
        if global_cache.mpi.p_is_worker:
            acc_vec = np.where(acc_vec != global_cache.var_global.spval, acc_vec / nac, acc_vec)
        if global_cache.mpi.p_is_io:
            
            flux_xy_4d = self.datatype.allocate_block_data4(self.ghist, ndim1, ndim2, lb1 = lb1, lb2 = lb2)

        self.mp2g_hist.map4d(acc_vec, flux_xy_4d, spv=global_cache.var_global.spval, msk=filter)

        if global_cache.mpi.p_is_io:
            for iblkme in range(global_cache.gblock.nblkme):
                xblk = global_cache.gblock.xblkme[iblkme]
                yblk = global_cache.gblock.yblkme[iblkme]

                for yloc in range(self.ghist.ycnt[yblk]):
                    for xloc in range(self.ghist.xcnt[xblk]):

                        if sumarea.blk[xblk, yblk].val[xloc, yloc] > 0.00001:
                            for i1 in range(flux_xy_4d.lb1 -1, flux_xy_4d.ub1):
                                for i2 in range(flux_xy_4d.lb2-1, flux_xy_4d.ub2):
                                    if flux_xy_4d.blk[xblk, yblk].val[i1, i2, xloc, yloc] != global_cache.var_global.spval:
                                        flux_xy_4d.blk[xblk, yblk].val[i1, i2, xloc, yloc] /= \
                                        sumarea.blk[xblk, yblk].val[xloc, yloc]
                        else:
                            flux_xy_4d.blk[xblk, yblk].val[:, :, xloc, yloc] = np.full((flux_xy_4d.blk[xblk, yblk].val[:, :, xloc, yloc].shape[0],flux_xy_4d.blk[xblk, yblk].val[:, :, xloc, yloc].shape[1]),global_cache.var_global.spval)

        compress = global_cache.nl_colm_default['DEF_HIST_CompressLevel']
        self.hist_write_var4(file_hist, varname, dim1name, dim2name, self.ghist, itime_in_file, flux_xy_4d, compress,
                             longname, units)

    def flux_map_and_write_ln(self, acc_vec, file_hist, varname, itime_in_file, sumarea, filter,
                              longname, units, nac_ln):
        # Assuming p_is_worker and p_is_io are predefined
        if global_cache.mpi.p_is_worker:
            for i in range(acc_vec.shape[0]):
                if acc_vec[i] != global_cache.var_global.spval and nac_ln[i] > 0:
                    acc_vec[i] /= nac_ln[i]

        if global_cache.mpi.p_is_io:
            
            flux_xy_2d = self.datatype.allocate_block_data(self.ghist)

        # Assuming self.mp2g_hist.map is a function that maps acc_vec to flux_xy_2d
        self.mp2g_hist.map(acc_vec, flux_xy_2d, spv=global_cache.var_global.spval, msk=filter)

        if global_cache.mpi.p_is_io:
            for iblkme in range(global_cache.gblock.nblkme):
                xblk = global_cache.gblock.xblkme[iblkme]
                yblk = global_cache.gblock.yblkme[iblkme]

                for yloc in range(self.ghist.ycnt[yblk]):
                    for xloc in range(self.ghist.xcnt[xblk]):
                        if (sumarea.blk[xblk, yblk].val[xloc, yloc] > 0.00001 and
                                flux_xy_2d.blk[xblk, yblk].val[xloc, yloc] != global_cache.var_global.spval):
                            flux_xy_2d.blk[xblk, yblk].val[xloc, yloc] /= sumarea.blk[xblk, yblk].val[xloc, yloc]
                        else:
                            flux_xy_2d.blk[xblk, yblk].val[xloc, yloc] = global_cache.var_global.spval

        compress = global_cache.nl_colm_default['DEF_HIST_CompressLevel']
        self.hist_write_var_real8_2d(file_hist, varname, self.ghist, itime_in_file, flux_xy_2d,
                                     compress, longname, units)

    def hist_gridded_write_time(self, filename, dataname, time):
        itime = 1
        if global_cache.nl_colm_default['DEF_HIST_mode'] == 'one':
            netcdffile_temp = NetCDFFile()
            if not os.path.exists(filename):
                netcdffile_temp.ncio_create_file(filename)
                netcdffile_temp.ncio_define_dimension(filename, 'time', 0)
                netcdffile_temp.ncio_define_dimension(filename, 'lat', self.hist_concat.ginfo.nlat)
                netcdffile_temp.ncio_define_dimension(filename, 'lon', self.hist_concat.ginfo.nlon)

                netcdffile_temp.ncio_write_serial4(filename, 'lat', self.hist_concat.ginfo.lat_c, 'lat')
                netcdffile_temp.ncio_put_attr_str(filename, 'lat', 'long_name', 'latitude')
                netcdffile_temp.ncio_put_attr_str(filename, 'lat', 'units', 'degrees_north')

                netcdffile_temp.ncio_write_serial4(filename, 'lon', self.hist_concat.ginfo.lon_c, 'lon')
                netcdffile_temp.ncio_put_attr_str(filename, 'lon', 'long_name', 'longitude')
                netcdffile_temp.ncio_put_attr_str(filename, 'lon', 'units', 'degrees_east')

                netcdffile_temp.ncio_write_serial4(filename, 'lat_s', self.hist_concat.ginfo.lat_s, 'lat')
                netcdffile_temp.ncio_write_serial4(filename, 'lat_n', self.hist_concat.ginfo.lat_n, 'lat')
                netcdffile_temp.ncio_write_serial4(filename, 'lon_w', self.hist_concat.ginfo.lon_w, 'lon')
                netcdffile_temp.ncio_write_serial4(filename, 'lon_e', self.hist_concat.ginfo.lon_e, 'lon')

            itime = netcdffile_temp.ncio_write_time(filename, dataname, time, global_cache.nl_colm_default['DEF_HIST_FREQ'])

        elif global_cache.nl_colm_default['DEF_HIST_mode'] == 'block':
            if global_cache.mpi.p_is_io:
                netcdffile_temp = NetCDFFile()
                for iblkme in range(global_cache.gblock.nblkme):
                    iblk = global_cache.gblock.xblkme[iblkme]
                    jblk = global_cache.gblock.yblkme[iblkme]

                    if self.ghist.ycnt[jblk] <= 0 or self.ghist.xcnt[iblk] <= 0:
                        continue

                    fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)

                    if not os.path.exists(fileblock):
                        netcdffile_tmep = NetCDFFile()
                        netcdffile_tmep.ncio_create_file(fileblock)
                        netcdffile_tmep.ncio_define_dimension(fileblock, 'time', 0)
                        self.hist_write_grid_info(fileblock, self.ghist, iblk, jblk)

                    itime = netcdffile_temp.ncio_write_time(fileblock, dataname, time, itime, global_cache.nl_colm_default['DEF_HIST_FREQ'])
        return itime

    def hist_write_grid_info(self, fileblock, grid, iblk, jblk):
        """
        Python equivalent of the Fortran subroutine hist_write_grid_info.

        Parameters:
        fileblock (str): Path to the NetCDF file block.
        grid (dict): Grid data structure containing latitude and longitude information.
        iblk (int): Block index in x direction.
        jblk (int): Block index in y direction.
        """

        # Allocate arrays
        lon_w = np.zeros(grid.xcnt[iblk])
        lon_e = np.zeros(grid.xcnt[iblk])
        lat_s = np.zeros(grid.ycnt[jblk])
        lat_n = np.zeros(grid.ycnt[jblk])

        yl = grid.ydsp[jblk] + 1
        yu = grid.ydsp[jblk] + grid.ycnt[jblk]

        lat_s[:] = grid.lat_s[yl - 1:yu]  # Adjusted for Python 0-indexing
        lat_n[:] = grid.lat_n[yl - 1:yu]

        if grid.xdsp[iblk] + grid.xcnt[iblk] > grid.nlon:
            xl = grid.xdsp[iblk] + 1
            xu = grid.nlon
            nx = grid.nlon - grid.xdsp[iblk]
            lon_w[:nx] = grid.lon_w[xl - 1:xu]  # Adjusted for Python 0-indexing
            lon_e[:nx] = grid.lon_e[xl - 1:xu]

            xl = 0  # Adjusted for Python 0-indexing
            xu = grid.xcnt[iblk] - nx
            lon_w[nx:] = grid.lon_w[xl:xu]
            lon_e[nx:] = grid.lon_e[xl:xu]
        else:
            xl = grid.xdsp[iblk] + 1
            xu = grid.xdsp[iblk] + grid.xcnt[iblk]
            lon_w[:] = grid.lon_w[xl - 1:xu]  # Adjusted for Python 0-indexing
            lon_e[:] = grid.lon_e[xl - 1:xu]

        netcdffile_tmep = NetCDFFile()
        netcdffile_tmep.ncio_create_file(fileblock)

        # Define dimensions and write data to NetCDF file
        grid.ycnt[jblk] = netcdffile_tmep.ncio_define_dimension(fileblock, 'lat', grid.ycnt[jblk])
        grid.xcnt[iblk] = netcdffile_tmep.ncio_define_dimension(fileblock, 'lon', grid.xcnt[iblk])

        netcdffile_tmep.ncio_write_serial(fileblock, 'lat_s', lat_s, 'lat')
        netcdffile_tmep.ncio_write_serial(fileblock, 'lat_n', lat_n, 'lat')
        netcdffile_tmep.ncio_write_serial(fileblock, 'lon_w', lon_w, 'lon')
        netcdffile_tmep.ncio_write_serial(fileblock, 'lon_e', lon_e, 'lon')
