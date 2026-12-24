# ------------------------------------------------------------------------------------
# DESCRIPTION:
#
#    This module includes subroutines to read/write data of global_cache.mesh and pixelsets.
# 
# ------------------------------------------------------------------------------------
import os
import sys
import numpy as np
from .CoLM_NetCDFSerial import NetCDFFile
from .CoLM_NetCDFVectorOneS import CoLM_NetCDFVector
from . import CoLM_Utils
from .CoLM_Mesh import IrregularElement
from .CoLM_NetCDFVectorOneP import CoLM_NetCDFVectorP
from . import CoLM_NetCDFVectorBlk
from ..utils import global_cache

def release(o):
    if o is not None:
        del o


def pixelset_save_to_file(dir_landdata, psetname, pixelset, lc_year):
    cyear = lc_year
    ndsp_worker = None
    nelm_worker = None
    elmindx = None
    npxlall = None
    elmpixels = None

    vectorones = CoLM_NetCDFVector(global_cache.nl_colm_default, global_cache.mpi, global_cache.gblock)

    if global_cache.nl_colm_default['USEMPI']:
        pass
        # CALL mpi_barrier (p_comm_glb, p_err)
    # endif
    if global_cache.mpi.p_is_master:
        print('Saving Pixel Sets ' + psetname + ' ...')

    if global_cache.nl_colm_default['USEMPI']:
        pass
        # CALL mpi_barrier (p_comm_glb, p_err)
    plat_system = sys.platform
    path_folder = os.path.join(dir_landdata, psetname, str(cyear))

    filename = os.path.join(str(path_folder), psetname + '.nc')
    if 'win' in plat_system:
        path_folder = dir_landdata + '\\' + psetname + '\\' + str(cyear)
        filename = path_folder + '\\' + psetname + '.nc'
    if not os.path.exists(path_folder):
        os.makedirs(path_folder)

    vectorones.ncio_create_file_vector(filename, pixelset)
    vectorones.ncio_define_dimension_vector(filename, pixelset, psetname)

    vectorones.ncio_write_vector(filename, 'eindex', psetname, pixelset, pixelset.eindex,
                                 global_cache.nl_colm_default['DEF_Srfdata_CompressLevel'])
    vectorones.ncio_write_vector(filename, 'ipxstt', psetname, pixelset, pixelset.ipxstt,
                                 global_cache.nl_colm_default['DEF_Srfdata_CompressLevel'])
    vectorones.ncio_write_vector(filename, 'ipxend', psetname, pixelset, pixelset.ipxend,
                                 global_cache.nl_colm_default['DEF_Srfdata_CompressLevel'])
    vectorones.ncio_write_vector(filename, 'settyp', psetname, pixelset, pixelset.settyp,
                                 global_cache.nl_colm_default['DEF_Srfdata_CompressLevel'])

    print('SAVE Pixel Sets ' + psetname + ' done.')


def mesh_save_to_file(dir_landdata, lc_year):
    # add parameter input for time year
    cyear = lc_year
    net_file = NetCDFFile()
    nelm_worker = None
    ndsp_worker = None
    elmindx = None
    npxlall = None
    elmpixels = None

    print('Saving land elements ...')
    path_mk = os.path.join(dir_landdata, 'mesh', str(cyear))
    if not os.path.exists(path_mk):
        os.makedirs(path_mk, exist_ok=True)

    filename = os.path.join(path_mk, 'mesh.nc')

    for jblk in range(global_cache.gblock.nyblk):
        for iblk in range(global_cache.gblock.nxblk):
            nelm = 0
            totlen = 0
            for ie in range(global_cache.mesh.numelm):
                if (global_cache.mesh.mesh[ie].xblk == iblk) and (global_cache.mesh.mesh[ie].yblk == jblk):
                    nelm = nelm + 1
                    totlen = totlen + global_cache.mesh.mesh[ie].npxl

            if nelm > 0:
                elmindx = np.zeros(nelm, dtype='int')
                npxlall = np.zeros(nelm, dtype='int')
                elmpixels = np.zeros((2, totlen))

                je = 0
                ndsp = 0
                for ie in range(global_cache.mesh.numelm):
                    if (global_cache.mesh.mesh[ie].xblk == iblk) and (global_cache.mesh.mesh[ie].yblk == jblk):
                        elmindx[je] = global_cache.mesh.mesh[ie].indx
                        npxlall[je] = global_cache.mesh.mesh[ie].npxl

                        elmpixels[0, ndsp:ndsp + npxlall[je]] = global_cache.mesh.mesh[ie].ilon
                        elmpixels[1, ndsp:ndsp + npxlall[je]] = global_cache.mesh.mesh[ie].ilat
                        ndsp = ndsp + npxlall[je]
                        je = je + 1

            if global_cache.gblock.pio[iblk, jblk] == global_cache.mpi.p_iam_glb:
                if nelm > 0:
                    fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)
                    net_file.ncio_create_file(fileblock)

                    net_file.ncio_define_dimension(fileblock, 'element', nelm)
                    net_file.ncio_define_dimension(fileblock, 'ncoor', 2)
                    net_file.ncio_define_dimension(fileblock, 'pixel', totlen)

                    net_file.ncio_write_serial4(fileblock, 'elmindex', elmindx, 'element')
                    net_file.ncio_write_serial4(fileblock, 'elmnpxl', npxlall, 'element')
                    net_file.ncio_write_serial6(fileblock, 'elmpixels', elmpixels,
                                                'ncoor', 'pixel', compress=1)

            release(elmindx)
            release(npxlall)
            release(elmpixels)

            release(nelm_worker)
            release(ndsp_worker)

    net_file.ncio_create_file(filename)

    net_file.ncio_define_dimension(filename, 'xblk', global_cache.gblock.nxblk)
    net_file.ncio_define_dimension(filename, 'yblk', global_cache.gblock.nyblk)
    net_file.ncio_write_serial5(filename, 'nelm_blk', global_cache.mesh.nelm_blk, 'xblk', 'yblk')

    net_file.ncio_define_dimension(filename, 'longitude', global_cache.mesh.gridmesh.nlon)
    net_file.ncio_define_dimension(filename, 'latitude', global_cache.mesh.gridmesh.nlat)

    lon = np.zeros(global_cache.mesh.gridmesh.nlon)
    lat = np.zeros(global_cache.mesh.gridmesh.nlat)

    for i in range(global_cache.mesh.gridmesh.nlon):
        lon[i] = (global_cache.mesh.gridmesh.lon_w[i] + global_cache.mesh.gridmesh.lon_e[i]) * 0.5
        if global_cache.mesh.gridmesh.lon_w[i] > global_cache.mesh.gridmesh.lon_e[i]:
            lon[i] = lon[i] + 180.0
            CoLM_Utils.normalize_longitude(lon[i])
    net_file.ncio_write_serial4(filename, 'longitude', lon, 'longitude')

    for i in range(global_cache.mesh.gridmesh.nlat):
        lat[i] = (global_cache.mesh.gridmesh.lat_s[i] + global_cache.mesh.gridmesh.lat_n[i]) * 0.5
    net_file.ncio_write_serial4(filename, 'latitude', lat, 'latitude')

    del lon
    del lat

    print('SAVE land elements done.')


def mesh_load_from_file(dir_landdata, lc_year):
    elmindx = None
    npxl = None
    datasize = None
    mesh = []
    print('Loading land elements ...')

    # numelm = 0
    pixels2d = None
    pixels = None
    cyear = lc_year
    filename = f"{dir_landdata}/mesh/{cyear}/mesh.nc"
    net_file = NetCDFFile()
    global_cache.mesh.nelm_blk = net_file.ncio_read_bcast_serial(filename, 'nelm_blk').transpose(1,0)

    global_cache.mesh.numelm = sum(global_cache.mesh.nelm_blk[global_cache.gblock.pio == global_cache.mpi.p_iam_glb])

    if global_cache.mesh.numelm > 0:
        for _ in range(global_cache.mesh.numelm):
            mesh.append(IrregularElement())

        ndsp = 0
        for iblkme in range(global_cache.gblock.nblkme):
            iblk = global_cache.gblock.xblkme[iblkme]
            jblk = global_cache.gblock.yblkme[iblkme]

            nelm = global_cache.mesh.nelm_blk[iblk, jblk]

            if nelm > 0:
                fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)
                #jblk, iblk互换，查以下gblock.xblkmen和gblock.yblkme
                elmindx = net_file.ncio_read_serial(fileblock, 'elmindex')
                npxl = net_file.ncio_read_serial(fileblock, 'elmnpxl')

                datasize = net_file.ncio_inquire_varsize(fileblock, 'elmpixels')
                if datasize is not None and len(datasize) == 3:
                    pixels2d = net_file.ncio_read_serial(fileblock, 'elmpixels')
                else:
                    pixels = net_file.ncio_read_serial(fileblock, 'elmpixels')

                pdsp = 0
                for ie in range(nelm):
                    mesh[ie + ndsp].indx = elmindx[ie]
                    mesh[ie + ndsp].npxl = npxl[ie]
                    mesh[ie + ndsp].xblk = iblk
                    mesh[ie + ndsp].yblk = jblk

                    mesh[ie + ndsp].ilon = np.zeros(npxl[ie], dtype=int)
                    mesh[ie + ndsp].ilat = np.zeros(npxl[ie], dtype=int)

                    if len(datasize) == 3:
                        mesh[ie + ndsp].ilon = pixels2d[0, 0:npxl[ie], ie]
                        mesh[ie + ndsp].ilat = pixels2d[1, 0:npxl[ie], ie]
                    else:
                        #横纵坐标互换
                        mesh[ie + ndsp].ilon = pixels[pdsp:(pdsp + npxl[ie]), 0]
                        mesh[ie + ndsp].ilat = pixels[pdsp:(pdsp + npxl[ie]), 1]
                        pdsp += npxl[ie]

                ndsp += nelm
        net_file.realease()
    if elmindx is not None:
        del elmindx
    if npxl is not None:
        del npxl
    if datasize is not None:
        del datasize
    if pixels is not None:
        del pixels
    if pixels2d is not None:
        del pixels2d

    if global_cache.nl_colm_default['CoLMDEBUG']:
        print(global_cache.mesh.numelm, ' elements on group ', global_cache.mpi.p_iam_io)

    print("Loading land elements done.")

    global_cache.mesh.mesh = mesh

def pixelset_load_from_file(dir_landdata, psetname, pixelset, lc_year):
    cyear = lc_year
    net_file = NetCDFFile()

    vp = CoLM_NetCDFVectorP(global_cache.nl_colm_default, global_cache.mpi, global_cache.gblock)

    print(f"Loading Pixel Sets {psetname} ...")
    filename = os.path.join(dir_landdata, psetname, str(cyear), psetname + '.nc')

    pixelset.nset = 0
    fexists_any = False

    for iblkme in range(global_cache.gblock.nblkme):
        iblk = global_cache.gblock.xblkme[iblkme]
        jblk = global_cache.gblock.yblkme[iblkme]

        if global_cache.nl_colm_default['VectorInOneFileS'] or global_cache.nl_colm_default['VectorInOneFileP']:
            blockname = global_cache.gblock.get_blockname(iblk, jblk)

            nset = vp.ncio_inquire_length_grp(filename, f"{psetname}_{blockname}", 'eindex')
            pixelset.nset += nset
        else:
            fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)
            fexists = os.path.exists(fileblock)
            if fexists:
                nset = net_file.ncio_inquire_length(fileblock, 'eindex')
                pixelset.nset += nset
            fexists_any = fexists_any or fexists

    if global_cache.nl_colm_default['VectorInOneFileS'] or global_cache.nl_colm_default['VectorInOneFileP']:
        fexists_any = pixelset.nset > 0

    if not fexists_any:
        print(f"Warning: restart file {filename} not found.")
        # CALL CoLM_stop ()

    if pixelset.nset > 0:
        pixelset.eindex = np.zeros(pixelset.nset, dtype=int)

        ndsp = 0
        for iblkme in range(global_cache.gblock.nblkme):
            iblk = global_cache.gblock.xblkme[iblkme]
            jblk = global_cache.gblock.yblkme[iblkme]

            if global_cache.nl_colm_default['VectorInOneFileS'] or global_cache.nl_colm_default['VectorInOneFileP']:
                blockname = global_cache.gblock.get_blockname(iblk, jblk)
                nset = vp.ncio_inquire_length_grp(filename, f"{psetname}_{blockname}", 'eindex')
                if nset > 0:
                    rbuff = vp.ncio_read_serial_grp_int64_1d(filename, f"{psetname}_{blockname}", 'eindex')
                    pixelset.eindex[ndsp:ndsp + nset] = rbuff
                    ndsp += nset
            else:
                fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)
                fexists = os.path.exists(fileblock)
                if fexists:
                    rbuff = net_file.ncio_read_serial(fileblock, 'eindex')
                    nset = rbuff.size
                    pixelset.eindex[ndsp:ndsp + nset] = rbuff
                    ndsp += nset

    net_file.realease()

    pixelset.set_vecgs()

    if pixelset.ipxstt is None:
        pixelset.ipxstt = CoLM_NetCDFVectorBlk.ncio_read_vector(filename, 'ipxstt', pixelset, pixelset.ipxstt, None)
    else:
        CoLM_NetCDFVectorBlk.ncio_read_vector(filename, 'ipxstt', pixelset, pixelset.ipxstt, None)

    if pixelset.ipxend is None:
        pixelset.ipxend = CoLM_NetCDFVectorBlk.ncio_read_vector(filename, 'ipxend', pixelset, pixelset.ipxend, None)
    else:
        CoLM_NetCDFVectorBlk.ncio_read_vector(filename, 'ipxend', pixelset, pixelset.ipxend, None)

    if pixelset.settyp is None:
        pixelset.settyp = CoLM_NetCDFVectorBlk.ncio_read_vector(filename, 'settyp', pixelset, pixelset.settyp, None)
    else:
        CoLM_NetCDFVectorBlk.ncio_read_vector(filename, 'settyp', pixelset, pixelset.settyp, None)

    if pixelset.nset > 0:
        pixelset.ielm = np.zeros(pixelset.nset, dtype=int)
        ie = 0
        for iset in range(pixelset.nset):
            while pixelset.eindex[iset] != global_cache.mesh.mesh[ie].indx:
                ie += 1
            pixelset.ielm[iset] = ie
    else:
        print(f"Warning: 0 {psetname} on worker: {global_cache.mpi.p_iam_glb}")

    numset = pixelset.nset

    if global_cache.nl_colm_default['CoLMDEBUG']:
        print(f"{numset} {psetname} on group {global_cache.mpi.p_iam_io}")

    return pixelset, numset