import os
from .CoLM_Grid import Grid_type
import numpy as np
from . import CoLM_Utils
from .CoLM_DataType import DataType, Pointer
from . import CoLM_NetCDFBlock
from ..utils import global_cache
"""
   ! DESCRIPTION:
   !
   !    MESH refers to the set of largest elements in CoLM.
   ! 
   !    In CoLM, the global/regional area is divided into a hierarchical structure:
   !    1. If GRIDBASED or UNSTRUCTURED is defined, it is
   !       ELEMENT >>> PATCH
   !    2. If CATCHMENT is defined, it is
   !       ELEMENT >>> HRU >>> PATCH
   !    If Plant Function Type classification is used, PATCH is further divided into PFT.
   !    If Plant Community classification is used,     PATCH is further divided into PC.
   !
   !    To represent ELEMENT in CoLM, the land surface is first divided into pixels, 
   !    which are rasterized points defined by fine-resolution data.
   ! 
   !    ELEMENT in MESH is set of pixels:
   !    1. If GRIDBASED,    ELEMENT is set of pixels in a longitude-latitude rectangle. 
   !    2. If UNSTRUCTURED, ELEMENT is set of pixels in an irregular area (usually polygon). 
   !    3. If CATCHMENT,    ELEMENT is set of pixels in a catchment whose area is less than
   !       a predefined value. 
   !
   !    If GRIDBASED is defined, MESH is built by using input files containing mask of 
   !    land area or by defining the resolution of longitude-latitude grid.
   !    If CATCHMENT or UNSTRUCTURED is defined, MESH is built by using input files 
   !    containing index of elements.
"""


class Mesh(object):
    def __init__(self) -> None:
        self.read_mesh_from_file = True        
        self.numelm = 1
        self.mesh = None
        self.nelm_blk = None


    def init_gridbased_mesh_grid(self):
        if global_cache.mpi.p_is_master:
            if os.path.isfile(global_cache.nl_colm_default['DEF_file_mesh']):
                self.read_mesh_from_file = True
            else:
                self.read_mesh_from_file = False

        gridmesh = Grid_type()

        if self.read_mesh_from_file:
            gridmesh.define_from_file(global_cache.nl_colm_default['DEF_file_mesh'])
        else:
            gridmesh.define_by_res(global_cache.nl_colm_default['DEF_GRIDBASED_lon_res'], global_cache.nl_colm_default['DEF_GRIDBASED_lat_res'])
        return gridmesh

    def mesh_build(self, srfdata, pixel, gridmesh):
        elmid = 0
        if global_cache.nl_colm_default['SinglePoint']:
            self.numelm = 1
            self.mesh = [IrregularElement() for _ in range(1)]
            self.mesh[0].indx = 0
            self.mesh[0].npxl = 0

            self.mesh[0].ilat = np.zeros(1, dtype=int)
            self.mesh[0].ilat[0] = CoLM_Utils.find_nearest_south(srfdata.SITE_lat_location, pixel.nlat, pixel.lat_s)
            srfdata.SITE_lon_location = CoLM_Utils.normalize_longitude(srfdata.SITE_lon_location)

            self.mesh[0].ilon = np.zeros(1, dtype=int)
            self.mesh[0].ilon[0] = CoLM_Utils.find_nearest_west(srfdata.SITE_lon_location, pixel.nlon, pixel.lon_w)
            self.mesh[0].xblk = CoLM_Utils.find_nearest_west(pixel.lon_w[self.mesh[0].ilon[0]], global_cache.gblock.nxblk,
                                                             global_cache.gblock.lon_w)
            self.mesh[0].yblk = CoLM_Utils.find_nearest_south(pixel.lat_s[self.mesh[0].ilat[0]], global_cache.gblock.nyblk,
                                                              global_cache.gblock.lat_s)

            self.nelm_blk = np.zeros((global_cache.gblock.nxblk, global_cache.gblock.nyblk))
            self.nelm_blk[self.mesh[0].xblk, self.mesh[0].yblk] = 1
            return

        datamesh = None
        blkdsp = None
        meshtmp = None
        iaddr = None
        elist = None
        self.mesh = None
        blkcnt = None

        if global_cache.mpi.p_is_io:
            datamesh = DataType.allocate_block_data(gridmesh)

        if global_cache.nl_colm_default['GRIDBASED']:
            if self.read_mesh_from_file:
                CoLM_NetCDFBlock.ncio_read_block(global_cache.nl_colm_default['DEF_file_mesh'], 'landmask', gridmesh, datamesh)
            else:
                DataType.flush_block_data(datamesh, 1)

        if global_cache.nl_colm_default['CATCHMENT']:
            pass
            # CALL catchment_data_read (DEF_CatchmentMesh_data, 'icatchment2d', gridmesh, datamesh, spv = -1)
        # endif

        if global_cache.nl_colm_default['UNSTRUCTURED']:
            pass
            # CALL ncio_read_block (DEF_file_mesh, 'elmindex', gridmesh, datamesh)

        #   Step 1: How many elms in each block?
        nelm = 0
        if global_cache.mpi.p_is_io:

            nelm_worker = np.zeros(global_cache.mpi.p_np_worker,dtype=int)
            elist_worker = [Pointer()] * global_cache.mpi.p_np_worker

            for iworker in range(global_cache.mpi.p_np_worker):
                elist_worker[iworker].val = np.zeros(1000)

            for iblkme in range(global_cache.gblock.nblkme):
                iblk = global_cache.gblock.xblkme[iblkme]
                jblk = global_cache.gblock.yblkme[iblkme]

                for yloc in range(gridmesh.ycnt[jblk]):
                    for xloc in range(gridmesh.xcnt[iblk]):
                        if global_cache.nl_colm_default['GRIDBASED']:
                            if datamesh.blk[iblk, jblk].val is not None:
                                # print(xloc, yloc, '-------------')
                                if datamesh.blk[iblk, jblk].val[xloc, yloc] > 0 :
                                    xg = (gridmesh.xdsp[iblk] + 1) + (xloc + 1)
                                    if xg > gridmesh.nlon:
                                        xg -= gridmesh.nlon
                                    yg = (gridmesh.ydsp[jblk] + 1) + (yloc + 1)
                                    # print(gridmesh.ydsp[jblk], yloc)
                                    elmid = gridmesh.nlon * (yg - 1) + xg
                                    # if yloc==8 and yloc == 8:
                                    # print(gridmesh.nlon, yg, xg ,elmid,'++++++++++++++')
                                else:
                                    elmid = 0

                        if global_cache.nl_colm_default['CATCHMENT']:
                            pass

                        if global_cache.nl_colm_default['UNSTRUCTURED']:
                            pass

                        if elmid > 0:
                            iworker = elmid % global_cache.mpi.p_np_worker
                            iloc, _, nelm_worker[iworker], elist_worker[iworker].val = CoLM_Utils.insert_into_sorted_list(elmid, nelm_worker[iworker],
                                                                                  elist_worker[iworker].val)

                            if nelm_worker[iworker] == len(elist_worker[iworker].val):
                                elist_worker = CoLM_Utils.expand_list(elist_worker[iworker].val, 0.2)

                nelm = nelm + sum(nelm_worker)
                nelm_worker = np.zeros_like(nelm_worker)

            del nelm_worker
            for iworker in range(global_cache.mpi.p_np_worker):
                del elist_worker[iworker].val
            del elist_worker

        # Step 2: Build pixel list for each elm.

        if nelm > 0:
            meshtmp = [IrregularElement() for _ in range(nelm)]
            elist = np.zeros(nelm)
            iaddr = np.zeros(nelm,dtype=int)
        nelm = 0

        ysp = 0
        ynp = 0
        for iblkme in range(global_cache.gblock.nblkme):
            iblk = global_cache.gblock.xblkme[iblkme]
            jblk = global_cache.gblock.yblkme[iblkme]

            if gridmesh.xcnt[iblk] <= 0 or gridmesh.ycnt[jblk] <= 0:
                continue
            #
            ylg = gridmesh.ydsp[jblk] + 1
            yug = gridmesh.ydsp[jblk] + gridmesh.ycnt[jblk]

            if gridmesh.yinc == 1:
                ysp = CoLM_Utils.find_nearest_south(gridmesh.lat_s[ylg], pixel.nlat, pixel.lat_s)
                ynp = CoLM_Utils.find_nearest_north(gridmesh.lat_n[yug], pixel.nlat, pixel.lat_n)
            else:
                ysp = CoLM_Utils.find_nearest_south(gridmesh.lat_s[yug], pixel.nlat, pixel.lat_s)
                ynp = CoLM_Utils.find_nearest_north(gridmesh.lat_n[ylg], pixel.nlat, pixel.lat_n)

            nyp = ynp - ysp + 1

            xlg = gridmesh.xdsp[iblk] + 1
            xug = gridmesh.xdsp[iblk] + gridmesh.xcnt[iblk]
            if xug > gridmesh.nlon:
                xug -= gridmesh.nlon

            xwp = CoLM_Utils.find_nearest_west(gridmesh.lon_w[xlg], pixel.nlon, pixel.lon_w)
            if not CoLM_Utils.lon_between_floor(pixel.lon_w[xwp], gridmesh.lon_w[xlg],
                                                gridmesh.lon_e[xlg]):
                xwp = (xwp % pixel.nlon) + 1

            xep = CoLM_Utils.find_nearest_east(gridmesh.lon_e[xug], pixel.nlon, pixel.lon_e)
            if not CoLM_Utils.lon_between_ceil(pixel.lon_e[xep], gridmesh.lon_w[xug],
                                               gridmesh.lon_e[xug]):
                xep -= 1
                if xep == 0:
                    xep = pixel.nlon
            #
            nxp = xep - xwp + 1
            if nxp <= 0:
                nxp += pixel.nlon

            elist2 = np.zeros((nxp, nyp), dtype=int)
            xlist2 = np.zeros((nxp, nyp), dtype=int)
            ylist2 = np.zeros((nxp, nyp), dtype=int)
            msk2 = np.zeros((nxp, nyp))

            for iy in range(ysp, ynp + 1):
                yg = gridmesh.ygrd[iy]
                yloc = gridmesh.yloc[int(yg)]
                iyloc = iy - ysp
                # iyloc = iy - ysp + 1
                dlatp = pixel.lat_n[iy] - pixel.lat_s[iy]

                if dlatp < 1.0e-6:
                    elist2[:, iyloc] = 0
                    continue

                ix = xwp
                ixloc = 0

                while True:
                    dlonp = pixel.lon_e[ix] - pixel.lon_w[ix]
                    if dlonp < 0:
                        dlonp += 360.0
                    xg = gridmesh.xgrd[ix]
                    xloc = gridmesh.xloc[int(xg)]
                    if global_cache.nl_colm_default['GRIDBASED']:
                        if datamesh.blk[iblk, jblk].val is not None:
                            # print(xloc, yloc, '-------------')
                            if datamesh.blk[iblk, jblk].val[xloc, yloc] > 0:
                                elmid = int(gridmesh.nlon) * (yg + 1 - 1) + xg + 1
                                # print(gridmesh.nlon, xg, yg, elmid, '+++++++++++++++')
                            else:
                                elmid = 0

                    if global_cache.nl_colm_default['CATCHMENT']:
                        elmid = datamesh.blk[iblk,jblk].val[xloc,yloc]
                    if global_cache.nl_colm_default['UNSTRUCTURED']:
                        elmid = datamesh.blk[iblk,jblk].val[xloc,yloc]

                    xlist2[ixloc, iyloc] = ix
                    ylist2[ixloc, iyloc] = iy
                    elist2[ixloc, iyloc] = elmid

                    if dlonp < 1.0e-6:
                        elist2[ixloc, iyloc] = 0
                    if ix == xep:
                        break
                    ix = (ix % pixel.nlon) + 1
                    ixloc += 1
            # if iblkme==0:
            #     for i in range(nyp):
            #         print(ylist2[0,i],'//////////////////')
            for iy in range(nyp):
                for ix in range(nxp):
                    elmid = elist2[ix][iy]
                    if elmid > 0:
                        # print(elmid, nelm, iloc, '+-*-/-*-')
                        iloc, is_new, nelm, elist = CoLM_Utils.insert_into_sorted_list(elmid, nelm, elist)

                        # npxl = len(np.where(elist2 == elmid))
                        npxl = (elist2 == elmid).sum()

                        if is_new:
                            if iloc < nelm:
                                iaddr[iloc + 1:nelm] = iaddr[iloc:nelm - 1]

                            iaddr[iloc] = nelm - 1
                            # print(iloc,nelm,'--------------')

                            meshtmp[iaddr[iloc]].indx = elmid
                            meshtmp[iaddr[iloc]].npxl = npxl
                            # print(npxl, elmid, ix, iy, iloc, iaddr[iloc], '*********new***********')
                        else:
                            meshtmp[iaddr[iloc]].npxl += npxl
                            # print(npxl, elmid, ix, iy, iloc, iaddr[iloc], '********************')
                        # if iy==0 and ix==0:
                        #     for i in range(nyp):
                        #         print(xlist2[0,i], '//////////////////')
                        xlist = xlist2.transpose()[elist2.transpose()==elmid]
                        # if iy == 0 and ix == 0:
                        #     for i in range(len(xlist)):
                        #             print(xlist[i], '//////////////////')
                        ylist = ylist2.transpose()[elist2.transpose()==elmid]

                        # if iy == 0 and ix == 0:
                        #     for i in range(0, len(ylist),10):
                        #             print(ylist[i], '//////////////////')

                        # xlist = [xlist2[i][j] for i in range(nxp) for j in range(nyp) if msk2[i][j]]
                        # ylist = [ylist2[i][j] for i in range(nxp) for j in range(nyp) if msk2[i][j]]
                        # CoLM_Utils.append_to_list()
                        meshtmp[iaddr[iloc]].ilon.extend(xlist)
                        meshtmp[iaddr[iloc]].ilat.extend(ylist)
                        # if ix==0 and iy==0:
                        #     pass

                        elist2[elist2==elmid] = -1

                        # for i in range(nxp):
                        #     for j in range(nyp):
                        #         if msk2[i][j]:
                        #             elist2[i][j] = -1

                        del xlist
                        del ylist

            del elist2
            del xlist2
            del ylist2
            del msk2

        # 如果变量已分配，则释放内存
        if 'elist' in locals() and elist is not None:
            del elist
        if 'iaddr' in locals() and iaddr is not None:
            del iaddr

        # Step 3: Which block each elm locates at.
        npxl_blk = np.zeros((global_cache.gblock.nxblk, global_cache.gblock.nyblk))  # 假设您需要一个全零数组
        self.nelm_blk = np.zeros((global_cache.gblock.nxblk, global_cache.gblock.nyblk))  # 同样，这里也是全零数组

        for ie in range(nelm):
            npxl_blk[:] = 0
            for ipxl in range(meshtmp[ie].npxl):
                xp = meshtmp[ie].ilon[ipxl]
                yp = meshtmp[ie].ilat[ipxl]

                xg = gridmesh.xgrd[xp]
                yg = gridmesh.ygrd[yp]

                xblk = gridmesh.xblk[xg]
                yblk = gridmesh.yblk[yg]

                npxl_blk[xblk, yblk] += 1

            # iloc_max = np.unravel_index(np.argmax(npxl_blk), np.shape(npxl_blk))
            m = np.argmax(npxl_blk)
            iloc_max = np.zeros(2, dtype=int)
            iloc_max[0], iloc_max[1] = divmod(m, npxl_blk.shape[1])
            # print(ie, '-------')
            meshtmp[ie].xblk = iloc_max[0]
            meshtmp[ie].yblk = iloc_max[1]

            self.nelm_blk[iloc_max[0], iloc_max[1]] += 1

        del npxl_blk

        # Step 4: IF MPI is used, sending elms from worker to their IO processes.

        blkdsp = np.zeros((global_cache.gblock.nxblk, global_cache.gblock.nyblk), dtype=int)
        for jblk in range(global_cache.gblock.nyblk):
            for iblk in range(global_cache.gblock.nxblk):
                if (iblk != 0) or (jblk != 0):
                    if iblk == 0:
                        iblk_p = global_cache.gblock.nxblk-1
                        jblk_p = jblk - 1
                    else:
                        iblk_p = iblk - 1
                        jblk_p = jblk

                    if global_cache.gblock.pio[iblk_p, jblk_p] == global_cache.mpi.p_iam_glb:
                        blkdsp[iblk, jblk] = blkdsp[iblk_p, jblk_p] + self.nelm_blk[iblk_p, jblk_p]
                    else:
                        blkdsp[iblk, jblk] = blkdsp[iblk_p, jblk_p]

        self.numelm = nelm
        if self.numelm > 0:
            self.mesh = [IrregularElement() for _ in range(self.numelm)]
            blkcnt = np.zeros((global_cache.gblock.nxblk, global_cache.gblock.nyblk), dtype=int)
            for ie in range(self.numelm):
                xblk = meshtmp[ie].xblk
                yblk = meshtmp[ie].yblk

                je = blkdsp[xblk, yblk] + blkcnt[xblk, yblk]
                # print(xblk, yblk, blkdsp[xblk, yblk], blkcnt[xblk, yblk]+1, je+1, '------------')
                # print(ie,je,len(self.mesh),len(meshtmp),'++++++++')
                self.mesh[je] = self.copy_elm(meshtmp[ie])
                blkcnt[xblk, yblk] += 1

        # Step 4-2: sort elms.
        if meshtmp is not None:
            for ie in range(len(meshtmp)):
                if meshtmp[ie].ilon is not None:
                    del meshtmp[ie].ilon
                if meshtmp[ie].ilat is not None:
                    del meshtmp[ie].ilat
            del meshtmp

        if self.numelm > 0:
            meshtmp = [self.copy_elm(self.mesh[ie]) for ie in range(self.numelm)]

            for iblkme in range(global_cache.gblock.nblkme):
                iblk = global_cache.gblock.xblkme[iblkme]
                jblk = global_cache.gblock.yblkme[iblkme]
                if blkcnt[iblk, jblk] > 0:
                    elmindx = np.zeros(blkcnt[iblk, jblk],dtype=int)
                    order = [i for i in range(blkcnt[iblk, jblk])]
                    # print(order,'-------------------1')
                    for ie in range(blkdsp[iblk, jblk], blkdsp[iblk, jblk] + blkcnt[iblk, jblk]):
                        # print(ie,blkdsp[iblk, jblk],ie - blkdsp[iblk, jblk], len(elmindx),len(self.mesh),'++++++++++++')
                        elmindx[ie - blkdsp[iblk, jblk]] = self.mesh[ie].indx
                    # if iblkme==0:
                    #     for i in range(len(elmindx)):
                    #         print(elmindx[i],'-------++++------')
                    keys = np.lexsort((order,elmindx))
                    order = [order[i] for i in keys]
                    elmindx = [elmindx[i] for i in keys]
                    # if iblkme==0:
                    #     for i in range(len(order)):
                    #         print(order[i],'----------------')

                    # order,_ = CoLM_Utils.quicksort(blkcnt[iblk, jblk], elmindx, order)
                    # print(order,'---------------2')

                    for ie in range(blkcnt[iblk, jblk]):
                        # print(blkdsp[iblk, jblk] + ie, blkdsp[iblk, jblk] + order[ie], ie, order[ie],'-----------------------')
                        self.mesh[blkdsp[iblk, jblk] + ie] = self.copy_elm(
                            meshtmp[blkdsp[iblk, jblk] + order[ie]])

                    del elmindx
                    del order

        if blkdsp is not None:
            del blkdsp
        if blkcnt is not None:
            del blkcnt

        if meshtmp is not None:
            for ie in range(len(meshtmp)):
                if meshtmp[ie].ilon is not None:
                    del meshtmp[ie].ilon
                if meshtmp[ie].ilat is not None:
                    del meshtmp[ie].ilat
            del meshtmp

        # Step 5: IF MPI is used, scatter elms from IO to workers.
        print('Making mesh elements :')
        print('Total: ', self.numelm, ' elements.')

    def copy_elm(self, elm_from):
        elm_to = IrregularElement()
        elm_to.indx = elm_from.indx
        elm_to.npxl = elm_from.npxl
        elm_to.xblk = elm_from.xblk
        elm_to.yblk = elm_from.yblk

        if elm_to.ilat is not None:
            del elm_to.ilat
        if elm_to.ilon is not None:
            del elm_to.ilon

        elm_to.ilon = elm_from.ilon.copy()
        elm_to.ilat = elm_from.ilat.copy()
        return elm_to

    def mesh_free_mem(self):
        if self.mesh is not None:
            for ie in range(self.numelm):
                if self.mesh[ie].ilon is not None:
                    del self.mesh[ie].ilon
                if self.mesh[ie].ilat is not None:
                    del self.mesh[ie].ilat
            del self.mesh


class IrregularElement:
    def __init__(self):
        self.indx = 0
        self.xblk = 0
        self.yblk = 0
        self.npxl = 0
        self.ilon = []
        self.ilat = []
