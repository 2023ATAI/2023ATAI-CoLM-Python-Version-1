# ------------------------------------------------------------------------------------
# DESCRIPTION:
#
#    Build global_cache.pixelset "landpatch".
#
#    In CoLM, the global/regional area is divided into a hierarchical structure:
#    1. If GRIDBASED or UNSTRUCTURED is defined, it is
#       ELEMENT >>> PATCH
#    2. If CATCHMENT is defined, it is
#       ELEMENT >>> HRU >>> PATCH
#    If Plant Function Type classification is used, PATCH is further divided into PFT.
#    If Plant Community classification is used,     PATCH is further divided into PC.
#
#    "landpatch" refers to global_cache.pixelset PATCH.
#
# Created by Shupeng Zhang, May 2023
#    porting codes from Hua Yuan's OpenMP version to MPI parallel version.
# ------------------------------------------------------------------------------------
from .CoLM_Pixelset import Pixelset_type, SubsetType
from .CoLM_DataType import DataType
from . import CoLM_NetCDFBlock
from .CoLM_AggregationRequestData import AggregationRequestData
from .CoLM_NetCDFVectorOneS import CoLM_NetCDFVector
import numpy as np
import os
from ..utils import global_cache


class CoLM_LandPatch(object):
    def __init__(self) -> None:
        self.landpatch = Pixelset_type()
        self.vectorOnes = CoLM_NetCDFVector()
        self.numpatch = -1
        self.N_land_classification = 24  # GLCC USGS number of land cover category
        self.elm_patch = SubsetType()

    def landpatch_build(self, lc_year, SITE_landtype, landelm, landhru, gpatch):
        # Local Variables
        file_patch = ""
        cyear = str(lc_year)
        patchdata = None
        iloc, npxl, ipxl, numset = 0, 0, 0, 0
        ie, iset, ipxstt, ipxend = 0, 0, 0, 0
        types, order, ibuff = None, None, None
        eindex_tmp, settyp_tmp, ipxstt_tmp, ipxend_tmp, ielm_tmp = None, None, None, None, None
        msk = None
        npatch_glb = 0
        dominant_type = 0
        npxl_types = None

        cyear = str(lc_year)
        if global_cache.mpi.p_is_master:
            print('Making land patches:')

        # Define SinglePoint
        if global_cache.nl_colm_default['SinglePoint']:
            if global_cache.nl_colm_default['CROP']:
                if (SITE_landtype == global_cache.var_global.CROPLAND) and global_cache.nl_colm_default['USE_SITE_pctcrop']:
                    return

            self.numpatch = 1

            self.landpatch.eindex = np.zeros(self.numpatch, dtype='int')
            self.landpatch.ipxstt = np.zeros(self.numpatch, dtype='int')
            self.landpatch.ipxend = np.zeros(self.numpatch, dtype='int')
            self.landpatch.settyp = np.zeros(self.numpatch)
            self.landpatch.ielm = np.zeros(self.numpatch, dtype='int')

            self.landpatch.settyp[:] = SITE_landtype

            self.landpatch.nset = self.numpatch
            self.landpatch.set_vecgs()

            return

        # Define SinglePoint
        if not global_cache.nl_colm_default['SinglePoint']:
            if global_cache.mpi.p_is_io:
                dt = DataType(global_cache.gblock)
                patchdata = dt.allocate_block_data(gpatch)

                if not global_cache.nl_colm_default['LULC_USGS']:
                    # add parameter input for time year
                    file_patch = global_cache.nl_colm_default['DEF_dir_rawdata'] + 'landtypes/landtype-igbp-modis-' + cyear + '.nc'
                else:
                    # TODO: need usgs land cover type data
                    file_patch = global_cache.nl_colm_default['DEF_dir_rawdata'] + 'landtypes/landtype-usgs-update.nc'

                CoLM_NetCDFBlock.ncio_read_block(file_patch, 'landtype', gpatch, patchdata)

        if global_cache.mpi.p_is_worker:
            numset = landhru.numhru if global_cache.nl_colm_default['CATCHMENT'] else global_cache.mesh.numelm

            if numset > 0:
                if global_cache.nl_colm_default['LULC_IGBP']:
                    self.N_land_classification = 17  # MODIS IGBP number of land cover category
                eindex_tmp = np.zeros(numset * self.N_land_classification,dtype=int)
                settyp_tmp = np.zeros(numset * self.N_land_classification,dtype=int)
                ipxstt_tmp = np.zeros(numset * self.N_land_classification,dtype=int)
                ipxend_tmp = np.zeros(numset * self.N_land_classification,dtype=int)
                ielm_tmp = np.zeros(numset * self.N_land_classification,dtype=int)

            self.numpatch = -1

            for iset in range(numset):
                if global_cache.nl_colm_default['CATCHMENT']:
                    ie = landhru.ielm[iset]
                    ipxstt = landhru.ipxstt[iset]
                    ipxend = landhru.ipxend[iset]
                else:
                    ie = landelm.ielm[iset]
                    ipxstt = landelm.ipxstt[iset]
                    ipxend = landelm.ipxend[iset]

                npxl = ipxend - ipxstt + 1
                types = np.zeros(ipxend - ipxstt,dtype=int)
                ard = AggregationRequestData()

                if not global_cache.nl_colm_default['SinglePoint']:
                    if global_cache.nl_colm_default['CATCHMENT']:
                        _, _, _, _, _, _, _, _, _, ibuff, _ = ard.aggregation_request_data(landhru, iset, gpatch, zip=False, data_i4_2d_in1=patchdata)
                        types = ibuff
                        del ibuff
                    else:
                        _, _, _, _, _, _, _, _, _, ibuff, _  = ard.aggregation_request_data(landelm, iset, gpatch, zip=False, data_i4_2d_in1=patchdata)
                        types = ibuff
                        del ibuff
                else:
                    types = SITE_landtype

                if global_cache.nl_colm_default['CATCHMENT']:
                    if landhru.settyp[iset] <= 0:
                        types[ipxstt:ipxend] = global_cache.var_global.WATERBODY

                    types = [global_cache.var_global.WATERBODY if x == 0 else x for x in types]
                    types = [10 if x == 11 else x for x in types]

                if (global_cache.nl_colm_default['DEF_USE_PFT'] and (not global_cache.nl_colm_default['DEF_SOLO_PFT'])) or global_cache.nl_colm_default['DEF_FAST_PC']:
                    for ipxl in range(ipxstt, ipxend):
                        if types[ipxl] > 0:
                            if global_cache.const_lc.patchtypes[types[ipxl]] == 0:
                                types[ipxl] = 0

                order = list(range(ipxstt, ipxend ))
                keys = np.lexsort((order, types))
                order = [order[i] for i in keys]
                types = [types[i] for i in keys]

                index = 0
                for i in order:
                    global_cache.mesh.mesh[ie].ilon[ipxstt + index] = global_cache.mesh.mesh[ie].ilon[i]
                    global_cache.mesh.mesh[ie].ilat[ipxstt + index] = global_cache.mesh.mesh[ie].ilat[i]
                    index += 1

                if global_cache.nl_colm_default['DEF_USE_DOMINANT_PATCHTYPE']:
                    npxl_types = np.zeros(max(types) + 1, dtype=int)
                    for ipxl in range(ipxstt, ipxend):
                        npxl_types[types[ipxl]] += 1

                    if any(t > 0 for t in types):
                        iloc = next(i for i, x in enumerate(types) if x > 0) + ipxstt - 1
                        dominant_type = np.argmax(npxl_types)
                        types[iloc:ipxend] = [dominant_type] * (ipxend - iloc)

                    del npxl_types

                for ipxl in range(ipxstt, ipxend):
                    if ipxl == ipxstt:
                        self.numpatch += 1
                        eindex_tmp[self.numpatch] = global_cache.mesh.mesh[ie].indx
                        settyp_tmp[self.numpatch] = types[ipxl]
                        ipxstt_tmp[self.numpatch] = ipxl
                        ielm_tmp[self.numpatch] = ie

                    elif types[ipxl] != types[ipxl-1]:
                        ipxend_tmp[self.numpatch] = ipxl
                        self.numpatch += 1
                        eindex_tmp[self.numpatch] = global_cache.mesh.mesh[ie].indx
                        settyp_tmp[self.numpatch] = types[ipxl]
                        ipxstt_tmp[self.numpatch] = ipxl
                        ielm_tmp[self.numpatch] = ie

                ipxend_tmp[self.numpatch] = ipxend
                del types
                del order

            if self.numpatch > 0:
                self.landpatch.eindex = eindex_tmp[0:self.numpatch]
                self.landpatch.ipxstt = ipxstt_tmp[0:self.numpatch]
                self.landpatch.ipxend = ipxend_tmp[0:self.numpatch]
                self.landpatch.settyp = settyp_tmp[0:self.numpatch]
                self.landpatch.ielm = ielm_tmp[0:self.numpatch]

            if numset > 0:
                del eindex_tmp
                del ipxstt_tmp
                del ipxend_tmp
                del settyp_tmp
                del ielm_tmp

        self.landpatch.nset = self.numpatch
        self.landpatch.set_vecgs()

        if global_cache.nl_colm_default['DEF_LANDONLY']:
            if global_cache.mpi.p_is_worker and self.numpatch > 0:
                msk = [self.landpatch.settyp != 0][0]
                self.numpatch = self.landpatch.pset_pack(msk)
            if msk is not None:
                del msk

        if not global_cache.nl_colm_default['URBAN_MODEL'] and global_cache.nl_colm_default['CROP']:
            print('Total:', self.numpatch, 'patches.')

            self.elm_patch.build(landelm, self.landpatch, use_frac=True)
            if global_cache.nl_colm_default['CATCHMENT']:
                self.hru_patch = SubsetType()
                self.hru_patch.build(landhru, self.landpatch, use_frac=True)

            self.write_patchfrac(global_cache.nl_colm_default['DEF_dir_landdata'], lc_year)

    def write_patchfrac(self, dir_landdata, lc_year):
        cyear = lc_year
        os.system('mkdir -p ' + dir_landdata + '/self.landpatch/' + cyear)

        lndname = dir_landdata + '/self.landpatch/' + cyear + '/patchfrac_elm.nc'
        self.vectorOnes.ncio_create_file_vector(lndname, self.landpatch)
        self.vectorOnes.ncio_define_dimension_vector(lndname, self.landpatch, 'patch')
        self.vectorOnes.ncio_write_vector(lndname, 'patchfrac_elm', 'patch', self.landpatch, self.elm_patch.subfrc,
                                          global_cache.nl_colm_default['DEF_Srfdata_CompressLevel'])

        if global_cache.nl_colm_default['CATCHMENT']:
            lndname = dir_landdata + '/self.landpatch/' + cyear + '/patchfrac_hru.nc'
            self.vectorOnes.ncio_create_file_vector(lndname, self.landpatch)
            self.vectorOnes.ncio_define_dimension_vector(lndname, self.landpatch, 'patch')
            self.vectorOnes.ncio_write_vector(lndname, 'patchfrac_hru', 'patch', self.landpatch, self.hru_patch.subfrc,
                                              global_cache.nl_colm_default['DEF_Srfdata_CompressLevel'])
