import numpy as np
from .CoLM_5x5DataReadin import CoLM_5x5DataReadin
from .CoLM_DataType import DataType
from . import CoLM_NetCDFBlock
from . import CoLM_PixelsetShared
from ..utils import global_cache

class CoLM_LandCrop(object):
    def __init__(self, srfdata) -> None:
        self.srfdata = srfdata
        self.readin = CoLM_5x5DataReadin()
        self.pctshrpch = None
        self.cropclass = None

    def landcrop_build(self, lc_year, landelm, landhru, gpatch, gcrop):
        cyear = str(lc_year)
        pctshared_xy = None
        classshared = None
        pctshared = None
        cropdata = None

        if global_cache.mpi.p_is_master:
            print("Making patches (crop shared) :")

        if global_cache.nl_colm_default['SinglePoint'] and global_cache.nl_colm_default['CROP']:
            if self.srfdata.SITE_landtype == global_cache.var_global.CROPLAND and global_cache.nl_colm_default['USE_SITE_pctcrop']:
                numpatch = sum(self.srfdata.SITE_pctcrop > 0.)
                self.pctshrpch = self.srfdata.SITE_pctcrop[self.srfdata.SITE_pctcrop > 0.] / sum(
                    self.srfdata.SITE_pctcrop > 0.)
                self.cropclass = self.srfdata.SITE_croptyp[self.srfdata.SITE_pctcrop > 0.]

                global_cache.landpatch.eindex = np.ones(numpatch)
                global_cache.landpatch.ipxstt = np.ones(numpatch)
                global_cache.landpatch.ipxend = np.ones(numpatch)
                global_cache.landpatch.settyp = np.ones(numpatch) * global_cache.var_global.CROPLAND
                global_cache.landpatch.ielm = np.ones(numpatch)

                global_cache.landpatch.nset = numpatch
                global_cache.landpatch.set_vecgs()
                return

        if global_cache.nl_colm_default['USEMPI']:
            pass
            # CALL mpi_barrier (p_comm_glb, p_err)

        if global_cache.mpi.p_is_io:
            dir_5x5 = global_cache.nl_colm_default['DEF_dir_rawdata'] + '/plant_15s'
            suffix = 'MOD' + cyear
            dt = DataType()
            pctcrop_xy = dt.allocate_block_data(gpatch)
            pctcrop_xy = self.readin.read_5x5_data(dir_5x5, suffix, gpatch, 'PCT_CROP', pctcrop_xy)
            dtt = DataType()
            pctshared_xy = dtt.allocate_block_data2d(gpatch, 2)
            for iblkme in range(global_cache.gblock.nblkme):
                ib = global_cache.gblock.xblkme[iblkme]
                jb = global_cache.gblock.yblkme[iblkme]
                pctshared_xy.blk[ib - 1, jb - 1].val[0][:][:] = 1. - pctcrop_xy.blk[ib - 1][jb - 1].val / 100.
                pctshared_xy.blk[ib - 1, jb - 1].val[1][:][:] = pctcrop_xy.blk[ib - 1][jb - 1].val / 100.

        sharedfilter = [1]

        pctshared = CoLM_PixelsetShared.pixelsetshared_build(global_cache.landpatch, gpatch, pctshared_xy, 2, sharedfilter,
                                                             classshared)

        if global_cache.mpi.p_is_worker:
            if global_cache.landpatch.nset > 0:
                global_cache.landpatch.settyp[classshared == 2] = global_cache.var_global.CROPLAND

        if global_cache.mpi.p_is_io:
            file_patch = global_cache.nl_colm_default['DEF_dir_rawdata'] + '/global_CFT_surface_data.nc'
            dttt = DataType(global_cache.gblock)
            cropdata = dttt.allocate_block_data2d(gcrop, global_cache.var_global.N_CFT)
            CoLM_NetCDFBlock.ncio_read_block(file_patch, 'PCT_CFT', global_cache.mpi, gcrop, global_cache.var_global.N_CFT, cropdata)

        cropfilter = [global_cache.var_global.CROPLAND]

        self.pctshrpch = CoLM_PixelsetShared.pixelsetshared_build(global_cache.landpatch, gcrop, cropdata,
                                                                  global_cache.var_global.N_CFT, cropfilter,
                                                                  self.cropclass, fracin=pctshared)

        numpatch = global_cache.landpatch.nset

        if pctshared is not None:
            del pctshared
        if classshared is not None:
            del classshared

        if global_cache.nl_colm_default['USEMPI']:
            pass
            # if global_cache.mpi.p_is_worker:
            #     npatch_glb = mpi_reduce(numpatch, MPI_INTEGER, MPI_SUM, p_root, p_comm_worker, p_err)
            #     if p_iam_worker == 0:
            #         print('Total: ', npatch_glb, ' patches (with crop).')

            # mpi_barrier(p_comm_glb, p_err)
        else:
            print('Total: ', numpatch, ' patches.')

        global_cache.landpatch.elm_patch.build(landelm, global_cache.landpatch, use_frac=True, sharedfrac=self.pctshrpch)

        if global_cache.nl_colm_default['CATCHMENT']:
            global_cache.landpatch.hru_patch.build(landhru, global_cache.landpatch, use_frac=True, sharedfrac=self.pctshrpch)

        global_cache.landpatch.write_patchfrac(global_cache.nl_colm_default['DEF_dir_landdata'], lc_year)
