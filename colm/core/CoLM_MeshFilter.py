# ------------------------------------------------------------------------------------
# DESCRIPTION:
#
#    Mesh filter. 
#    Mesh filter can be used to mask part of region or globe as needed.
#
# Created by Shupeng Zhang, May 2023
# ------------------------------------------------------------------------------------
import os

import numpy as np

from CoLM_Grid import Grid_type
from CoLM_DataType import DataType
from CoLM_AggregationRequestData import AggregationRequestData
import CoLM_LandElm
import CoLM_NetCDFBlock
from ..utils import global_cache

class MeshFilter(object):
    def __init__(self, nl_colm) -> None:
        self.has_mesh_filter = False
        self.grid_filter = Grid_type()

    def inquire_mesh_filter(self):
        f_exists = False
        if global_cache.mpi.p_is_master:
            if os.path.exists(global_cache.nl_colm_default['DEF_file_mesh_filter']):
                f_exists = True

            if not f_exists:
                print('Mesh Filter not used: file ' + global_cache.nl_colm_default['DEF_file_mesh_filter'])
            else:
                print('Mesh Filter from file ' + global_cache.nl_colm_default['DEF_file_mesh_filter'])
        if global_cache.nl_colm_default['USEMPI']:
            pass
            # call mpi_bcast (f_exists, 1, MPI_LOGICAL, p_root, p_comm_glb, p_err)

        self.has_mesh_filter = f_exists
        return f_exists

    def mesh_filter(self, landelm, mesh, gridf, ffilter, fvname, pixel):
        if global_cache.nl_colm_default['USEMPI']:
            pass
            # CALL mpi_barrier(p_comm_glb, p_err)

        if global_cache.mpi.p_is_master:
            print('Filtering pixels ...')
        datafilter = None
        if global_cache.mpi.p_is_io:
            data_type = DataType()
            datafilter = data_type.allocate_block_data(gridf)
            # v = datafilter.blk[311,77].val

            CoLM_NetCDFBlock.ncio_read_block(ffilter, fvname, gridf, datafilter)
            # v = datafilter.blk[311, 77].val
            if global_cache.nl_colm_default['USEMPI']:
                pass
                # CALL aggregation_data_daemon(gridf, data_i4_2d_in1=datafilter)


        ar = AggregationRequestData()

        if global_cache.mpi.p_is_worker:
            jelm = 0
            for ielm in range(mesh.numelm):
                _, _, _, _, _, _, _, _, _, ifilter, _ = ar.aggregation_request_data(pixelset=landelm, iset=ielm, grid_in=gridf, zip=False,
                                                      data_i4_2d_in1=datafilter, filledvalue_i4=-1)

                filter = [ifilter > 0][0]


                if np.any(filter):
                    if not np.all(filter):
                        dims = filter.ndim
                        npxl = 0
                        if dims==2:
                            npxl = sum(1 for row in ifilter for elem in row if elem>0)
                        elif dims==1:
                            npxl = sum(1 for elem in ifilter if elem > 0)
                        xtemp = np.compress(filter,mesh.mesh[ielm].ilon)
                        ytemp = np.compress(filter,mesh.mesh[ielm].ilat)
                        del mesh.mesh[ielm].ilon
                        del mesh.mesh[ielm].ilat

                        mesh.mesh[ielm].npxl = npxl

                        mesh.mesh[ielm].ilon = xtemp
                        mesh.mesh[ielm].ilat = ytemp

                    if jelm != ielm:
                        mesh.mesh[jelm] = mesh.copy_elm(mesh.mesh[ielm])
                    jelm += 1
                del filter
            mesh.numelm = jelm

            if global_cache.nl_colm_default['USEMPI']:
                pass
                # CALL aggregation_worker_done()

        if global_cache.mpi.p_is_worker:
            if landelm.eindex is not None:
                del landelm.eindex
            if landelm.ipxstt is not None:
                del landelm.ipxstt
            if landelm.ipxend is not None:
                del landelm.ipxend
            if landelm.settyp is not None:
                del landelm.settyp
            if landelm.ielm is not None:
                del landelm.ielm

        landelm = CoLM_LandElm.get_land_elm()

        if global_cache.nl_colm_default['USEMPI']:
            pass
        else:
            print('Total:', mesh.numelm, 'elements after mesh filtering.')
        mesh.nelm_blk[:, :] = 0
        if global_cache.mpi.p_is_worker:
            for ielm in range(mesh.numelm):
                mesh.nelm_blk[mesh.mesh[ielm].xblk, mesh.mesh[ielm].yblk] += 1

        if global_cache.nl_colm_default['USEMPI']:
            pass

        return landelm, mesh
