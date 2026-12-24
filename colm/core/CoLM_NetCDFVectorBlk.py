# ----------------------------------------------------------------------------------
# DESCRIPTION:
#
#    High-level Subroutines to read and write variables in files with netCDF format.
#
#    CoLM read and write netCDF files mainly in three ways:
#    1. Serial: read and write data by a single process;
#    2. Vector: 1) read vector data by IO and scatter from IO to workers
#               2) gather from workers to IO and write vectors by IO
#    3. Block : read blocked data by IO
#               Notice: input file is a single file.
#    
#    This MODULE CONTAINS subroutines of "2. Vector".
#    
#    Two implementations can be used,
#    1) "MOD_NetCDFVectorBlk.F90": 
#       A vector is saved in separated files, each associated with a block. 
#       READ/WRITE are fast in this way and compression can be used.
#       However, there may be too many files, especially when blocks are small. 
#       CHOOSE this implementation by "#undef VectorInOneFile" in include/define.h
#    2) "MOD_NetCDFVectorOne.F90": 
#       A vector is saved in one file. 
#       READ/WRITE may be slow in this way.
#       CHOOSE this implementation by "#define VectorInOneFileS" in include/define.h
#
# ----------------------------------------------------------------------------------
import os.path
import numpy as np

# 兼容两种运行方式:
# 1) 作为 colm.core 包内模块被导入 (train.py 等) -> 使用相对导入;
# 2) 直接以脚本方式运行本文件 (python colm/core/CoLM_NetCDFVectorBlk.py)
#    -> 无父包, 相对导入失败, 退回平级导入, 并将 colm 目录加入 sys.path
#       以便加载 colm/utils 中的 global_cache。
try:
    from .CoLM_Utils import overload_decorator
    from .CoLM_NetCDFSerial import NetCDFFile
    from ..utils import global_cache
except ImportError:
    import sys
    from CoLM_Utils import overload_decorator
    from CoLM_NetCDFSerial import NetCDFFile
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from utils import global_cache

def ncio_read_vector5(filename, dataname, pixelset, rdata, defval=None):
    # Initialize rdata if not already allocated
    is_return = False
    if global_cache.mpi.p_is_worker:
        if pixelset.nset > 0 and rdata is None:
            rdata = np.zeros(pixelset.nset, dtype=int)
            is_return = True

    any_file_exists = False

    if global_cache.mpi.p_is_io:
        # Open the NetCDF file
        net_cdf = NetCDFFile()
        sbuff = None

        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]

            fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)
            this_file_exists = os.path.exists(fileblock)
            any_file_exists = any_file_exists or this_file_exists

            if net_cdf.ncio_var_exist(fileblock, dataname):
                if rdata is not None and rdata.dtype==np.float64:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname, type_read="float64")
                elif rdata is not None and rdata.dtype==np.integer:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname, type_read="int")
                else:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname)

            elif defval is not None:
                sbuff = np.full(pixelset.vecgs.vlen[iblk, jblk], defval)

            istt = pixelset.vecgs.vstt[iblk, jblk]
            iend = pixelset.vecgs.vend[iblk, jblk]

            rdata[istt:iend + 1] = sbuff
            del sbuff
        net_cdf.realease()
    if is_return:
        return rdata


def ncio_read_vector6(filename, dataname, ndim1, pixelset, rdata, defval=None):
    is_return = False
    if global_cache.mpi.p_is_worker:
        if pixelset.nset > 0 and rdata is None:
            rdata = np.zeros((ndim1, pixelset.nset))
            is_return = True

    any_file_exists = False
    net_cdf = NetCDFFile()

    if global_cache.mpi.p_is_io:
        sbuff = None
        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]

            fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)

            this_file_exists = os.path.exists(fileblock)
            any_file_exists = any_file_exists or this_file_exists

            if net_cdf.ncio_var_exist(fileblock, dataname):
                if rdata is not None and rdata.dtype==np.float64:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname, type_read="float64")
                elif rdata is not None and rdata.dtype==np.int:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname, type_read="int")
                else:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname)
            elif defval is not None:
                sbuff = np.full((ndim1, pixelset.vecgs.vlen[iblk, jblk]), defval)
        
            istt = pixelset.vecgs.vstt[iblk, jblk]
            iend = pixelset.vecgs.vend[iblk, jblk]
            if sbuff.shape[0] != ndim1:
                sbuff = sbuff.transpose(1, 0)
            rdata[:, istt:iend + 1] = sbuff

            del sbuff

        if not any_file_exists:
            print(f'Warning: restart file {filename} not found.')
    net_cdf.realease()

    # if usermpi:
        # if mpi.p_is_worker:
        #     for iblkgrp in range(pixelset['nblkgrp']):
        #         iblk = pixelset['xblkgrp'][iblkgrp]
        #         jblk = pixelset['yblkgrp'][iblkgrp]

        #         if pixelset['vecgs']['vlen'][iblk, jblk] > 0:
        #             rbuff = np.empty((ndim1, pixelset['vecgs']['vlen'][iblk, jblk]))
        #         else:
        #             rbuff = np.empty((1, 1))

        #         rbuff = MPI.COMM_WORLD.scatterv([None, None, None, MPI.DOUBLE], root=0)

        #         if pixelset['vecgs']['vlen'][iblk, jblk] > 0:
        #             istt = pixelset['vecgs']['vstt'][iblk, jblk]
        #             iend = pixelset['vecgs']['vend'][iblk, jblk]
        #             rdata[:, istt:iend] = rbuff

    if is_return:
        return rdata


def ncio_read_vector7(filename, dataname, ndim1, ndim2, pixelset, rdata, defval=None):
    is_return = False
    if global_cache.mpi.p_is_worker:
        if pixelset.nset > 0 and rdata is None:
            rdata = np.zeros((ndim1, ndim2, pixelset.nset))
            is_return = True

    any_file_exists = False
    net_cdf = NetCDFFile()

    if global_cache.mpi.p_is_io:
        sbuff = None

        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]

            fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)

            this_file_exists = os.path.exists(fileblock)
            any_file_exists = any_file_exists or this_file_exists

            if net_cdf.ncio_var_exist(fileblock, dataname):
                if rdata is not None and rdata.dtype==np.float64:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname, type_read="float64")
                elif rdata is not None and rdata.dtype==np.int:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname, type_read="int")
                else:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname)
            elif defval is not None:
                sbuff = np.full((ndim1, ndim2, pixelset.vecgs.vlen[iblk, jblk]), defval)

            istt = pixelset.vecgs.vstt[iblk, jblk]
            iend = pixelset.vecgs.vend[iblk, jblk]
            rdata[:, :, istt:iend + 1] = sbuff.transpose(1,2,0)
            del sbuff

        if not any_file_exists:
            print(f'Warning: restart file {filename} not found.')
    net_cdf.realease()

    # if usermpi:
        # if mpi.p_is_worker:
        #     for iblkgrp in range(pixelset['nblkgrp']):
        #         iblk = pixelset['xblkgrp'][iblkgrp]
        #         jblk = pixelset['yblkgrp'][iblkgrp]

        #         if pixelset['vecgs']['vlen'][iblk, jblk] > 0:
        #             rbuff = np.empty((ndim1, pixelset['vecgs']['vlen'][iblk, jblk]))
        #         else:
        #             rbuff = np.empty((1, 1))

        #         rbuff = MPI.COMM_WORLD.scatterv([None, None, None, MPI.DOUBLE], root=0)

        #         if pixelset['vecgs']['vlen'][iblk, jblk] > 0:
        #             istt = pixelset['vecgs']['vstt'][iblk, jblk]
        #             iend = pixelset['vecgs']['vend'][iblk, jblk]
        #             rdata[:, istt:iend] = rbuff

    if is_return:
        return rdata

def ncio_read_vector8(filename, dataname, ndim1, ndim2, ndim3, pixelset, rdata, defval=None):
    is_return = False
    if global_cache.mpi.p_is_worker:
        if pixelset.nset > 0 and rdata is None:
            rdata = np.zeros((ndim1, ndim2, ndim3, pixelset.nset))
            is_return = True

    any_file_exists = False
    net_cdf = NetCDFFile()

    if global_cache.mpi.p_is_io:
        sbuff = None

        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]

            fileblock = global_cache.gblock.get_filename_block(filename, iblk, jblk)

            this_file_exists = os.path.exists(fileblock)
            any_file_exists = any_file_exists or this_file_exists

            if net_cdf.ncio_var_exist(fileblock, dataname):
                if rdata is not None and rdata.dtype==np.float64:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname, type_read="float64")
                elif rdata is not None and rdata.dtype==np.int:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname, type_read="int")
                else:
                    sbuff = net_cdf.ncio_read_serial(fileblock, dataname)
            elif defval is not None:
                sbuff = np.full((ndim1, ndim2, ndim3, pixelset.vecgs.vlen[iblk, jblk]), defval)

            istt = pixelset.vecgs.vstt[iblk, jblk]
            iend = pixelset.vecgs.vend[iblk, jblk]
            rdata[:, :, :, istt:iend + 1] = sbuff.transpose(2, 3, 1, 0)
            del sbuff

        if not any_file_exists:
            print(f'Warning: restart file {filename} not found.')
    net_cdf.realease()
            

    # if usermpi:
        # if mpi.p_is_worker:
        #     for iblkgrp in range(pixelset['nblkgrp']):
        #         iblk = pixelset['xblkgrp'][iblkgrp]
        #         jblk = pixelset['yblkgrp'][iblkgrp]

        #         if pixelset['vecgs']['vlen'][iblk, jblk] > 0:
        #             rbuff = np.empty((ndim1, pixelset['vecgs']['vlen'][iblk, jblk]))
        #         else:
        #             rbuff = np.empty((1, 1))

        #         rbuff = MPI.COMM_WORLD.scatterv([None, None, None, MPI.DOUBLE], root=0)

        #         if pixelset['vecgs']['vlen'][iblk, jblk] > 0:
        #             istt = pixelset['vecgs']['vstt'][iblk, jblk]
        #             iend = pixelset['vecgs']['vend'][iblk, jblk]
        #             rdata[:, istt:iend] = rbuff

    if is_return:
        return rdata


@overload_decorator((ncio_read_vector5, 5),
                    (ncio_read_vector6, 6),
                    (ncio_read_vector7, 7),
                    (ncio_read_vector8, 8))
def ncio_read_vector(result):
    return result

def ncio_write_vector12(filename, dataname, dim1name, ndim1, dim2name, ndim2,
                        dim3name, pixelset, wdata, compress_level=None):
    if global_cache.mpi.p_is_io:
        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]
            istt = pixelset.vecgs.vstt[iblk, jblk]
            iend = pixelset.vecgs.vend[iblk, jblk]
            rbuff = wdata[:, :, istt:iend + 1]
            fileblock = global_cache.gblock.get_filename_block(filename, jblk, iblk)
            netfile = NetCDFFile()
            try:
                if compress_level is not None:
                    netfile.ncio_write_serial6(fileblock, dataname, rbuff, dim1name, dim2name, dim3name,
                                               compress=compress_level)
                else:
                    netfile.ncio_write_serial6(fileblock, dataname, rbuff, dim1name, dim2name, dim3name)
                del rbuff
                netfile.realease()
            except  Exception as e:
                print(e)

def ncio_write_vector14(filename, dataname, dim1name, ndim1, dim2name, ndim2,
                        dim3name, ndim3, dim4name, pixelset, wdata, compress_level=None):
    if global_cache.mpi.p_is_io:
        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]
            istt = pixelset.vecgs.vstt[iblk, jblk]
            iend = pixelset.vecgs.vend[iblk, jblk]
            rbuff = wdata[:, :, :, istt:iend + 1]
            fileblock = global_cache.gblock.get_filename_block(filename, jblk, iblk)
            netfile = NetCDFFile()
            try:
                if compress_level is not None:
                    netfile.ncio_write_serial8(fileblock, dataname, rbuff, dim1name, dim2name, dim3name, dim4name,
                                               compress=compress_level)
                else:
                    netfile.ncio_write_serial8(fileblock, dataname, rbuff, dim1name, dim2name, dim3name, dim4name)
                del rbuff
                netfile.realease()
            except  Exception as e:
                print(e)


def ncio_write_vector(filename, dataname, dimname, pixelset, wdata, compress_level=None):
    if global_cache.mpi.p_is_io:
        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]
            istt = pixelset.vecgs.vstt[iblk, jblk]
            iend = pixelset.vecgs.vend[iblk, jblk]
            rbuff = wdata[istt:iend + 1]
            fileblock = global_cache.gblock.get_filename_block(filename, jblk, iblk)
            netfile = NetCDFFile()
            try:
                netfile.ncio_write_serial4(fileblock, dataname, rbuff, dimname, compress=compress_level)
                del rbuff
                netfile.realease()

            except  Exception as e:
                print(e)


def ncio_write_vector10(filename, dataname, dim1name, ndim1, dim2name, pixelset, wdata, compress_level=None):
    if global_cache.mpi.p_is_io:
        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]
            istt = pixelset.vecgs.vstt[iblk, jblk]
            iend = pixelset.vecgs.vend[iblk, jblk]
            rbuff = wdata[:, istt:iend + 1]
            fileblock = global_cache.gblock.get_filename_block(filename, jblk, iblk)
            netfile = NetCDFFile()
            try:
                if compress_level is not None:
                    netfile.ncio_write_serial5(fileblock, dataname, rbuff, dim1name, dim2name,
                                               compress=compress_level)
                else:
                    netfile.ncio_write_serial5(fileblock, dataname, rbuff, dim1name, dim2name)
                del rbuff
                netfile.realease()
            except  Exception as e:
                print (e)


def ncio_create_file_vector(filename, pixelset):
    if global_cache.mpi.p_is_io:
        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]
            filename_temp = global_cache.gblock.get_filename_block(filename, jblk, iblk)
            netfile = NetCDFFile()

            netfile.ncio_create_file(filename_temp)
            netfile.realease()


def ncio_define_dimension_vector(filename, pixelset, dimname, dimlen=0):
    if global_cache.mpi.p_is_io:
        for iblkgrp in range(pixelset.nblkgrp):
            iblk = pixelset.xblkgrp[iblkgrp]
            jblk = pixelset.yblkgrp[iblkgrp]
            fileblock = global_cache.gblock.get_filename_block(filename, jblk, iblk)

            netfile = NetCDFFile()

            if os.path.exists(fileblock):

                if dimlen != 0:
                    netfile.ncio_define_dimension(fileblock, dimname, dimlen)
                else:
                    netfile.ncio_define_dimension(fileblock, dimname,
                                                  pixelset.vecgs.vlen[iblk, jblk])
            netfile.realease()
